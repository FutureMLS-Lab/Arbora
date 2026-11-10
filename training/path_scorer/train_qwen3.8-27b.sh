#!/usr/bin/env bash
# Qwen3.8-27B path scorer through the patched speculators trainer: only candidate_selector.* trains (the drafter is
# frozen, so the 16 candidates per position do not change), objective = tree loss (16 nodes, T = 1, per-prefix
# threshold) + 0.1 x the selector CE. LR 1e-4, 0.5% warm-up, cosine to 0 within 18,400 steps, seed 42, block 16, 512 anchors, decay gamma 7. 8 GPUs: a vLLM verifier with data parallelism 3
# on GPUs 0-2 produces the target hidden states, 5 FSDP trainer ranks on GPUs 3-7. speculators names a checkpoint by its
# epoch, so the saves every 1/16 epoch and the save at the end of the run all write <out dir>/checkpoints/0, which ends
# at the last step (step 18,400, the paper's path scorer). Then build_scorer_export.py puts the three tensors into the
# serving drafter.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: train_qwen3.8-27b.sh <init drafter dir> <train.jsonl> <out dir> [tree|ce]
  init drafter dir  the Qwen3.8-27B drafter in the speculators layout (config.json names the verifier)
  train.jsonl       the target-response training file (rows with pre-built input_ids / loss_mask)
  out dir           checkpoints/0 (every save overwrites it; it holds the last step at the end), logs/, train.log,
                    vllm.log
  tree|ce           tree (default): the path-scorer loss; ce: the selector CE alone (same data, steps and LR)
env: SPECULATORS     speculators checkout at 0a1b3e0a with training/speculators/patches/drafter-and-path-scorer.patch
                     applied (training/scripts/build_speculators.sh drafter-and-path-scorer; default
                     ${ARBORA_BUILD:-build}/training/speculators/drafter-and-path-scorer)
     PYTHON_SPECULATORS (default ${ARBORA_ENVS:-envs}/speculators/bin/python),
     PYTHON_VLLM (default ${ARBORA_ENVS:-envs}/vllm/bin/python)
     TARGET (default Qwen/Qwen3.8-27B), PREP (prepared data dir, default <out>/prepared; reused when present)
     HS_DIR (hidden-state exchange dir, default /dev/shm/arbora_hidden_states), PORT (8000)
     VERIFIER_GPUS (0,1,2), VERIFIER_DP (3), TRAIN_GPUS (3,4,5,6,7), STEPS (18400; the schedule's length too)
     TREE_BETA (1; the tree loss's beta, passed as --selector-tree-temperature 1/TREE_BETA), TREE_LAMBDA (0.1; weight of
                the selector CE, --selector-tree-ce-weight): tree only; the loss settings of the paper's Appendix C.2
     KEEP_OPTIMIZER=1 keeps the optimizer states (deleted after a clean exit otherwise)
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -ge 3 ] && [ $# -le 4 ] || { usage; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CKPT=$1; DATA=$2; OUT=$3; ARM=${4:-tree}
SPEC_SRC=${SPECULATORS:-${ARBORA_BUILD:-$REPO/build}/training/speculators/drafter-and-path-scorer}
ENVS=${ARBORA_ENVS:-$REPO/envs}
PY=${PYTHON_SPECULATORS:-$ENVS/speculators/bin/python}
VPY=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
TARGET=${TARGET:-Qwen/Qwen3.8-27B}
TARGET_LAYERS="5 19 33 47 61"
PREP=${PREP:-$OUT/prepared}
HS=${HS_DIR:-/dev/shm/arbora_hidden_states}
PORT=${PORT:-8000}; URL=http://127.0.0.1:$PORT
VERIFIER_GPUS=${VERIFIER_GPUS:-0,1,2}; VERIFIER_DP=${VERIFIER_DP:-3}; TRAIN_GPUS=${TRAIN_GPUS:-3,4,5,6,7}
STEPS=${STEPS:-18400}
TEMP=1.0; [ -z "${TREE_BETA:-}" ] || TEMP=$(awk -v b="$TREE_BETA" 'BEGIN { printf "%.10g", 1 / b }')
CE_WEIGHT=${TREE_LAMBDA:-0.1}
NPROC=$(echo "$TRAIN_GPUS" | tr "," "\n" | wc -l | tr -d " ")
case $ARM in
  tree) OBJ=(--selector-objective tree --selector-tree-nodes 16 --selector-tree-temperature "$TEMP"
             --selector-tree-ce-weight "$CE_WEIGHT" --selector-tree-tau per_prefix) ;;
  ce)   OBJ=(--selector-objective ce) ;;
  *) usage; exit 2 ;;
esac
for f in train.py prepare_data.py launch_vllm.py; do
  [ -f "$SPEC_SRC/scripts/$f" ] || { echo "missing $SPEC_SRC/scripts/$f"; exit 2; }
done
"$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('speculators_config',{}).get('verifier',{}).get('name_or_path') else 1)" "$CKPT/config.json" \
  || { echo "$CKPT/config.json lacks speculators_config.verifier.name_or_path"; exit 2; }
mkdir -p "$OUT" "$HS" "$(dirname "$PREP")"

# 1. verifier: renders chat templates and writes the hidden states of the target layers
CUDA_VISIBLE_DEVICES=$VERIFIER_GPUS "$VPY" "$SPEC_SRC/scripts/launch_vllm.py" "$TARGET" \
  --target-layer-ids $TARGET_LAYERS --hidden-states-path "$HS" --no-hash-checkpoints \
  --provenance-dir "$OUT/vllm_provenance" \
  -- --port "$PORT" --max-model-len 12288 --enforce-eager --gpu-memory-utilization 0.95 \
     --data-parallel-size "$VERIFIER_DP" > "$OUT/vllm.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true; wait $VPID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -sf "$URL/health" >/dev/null 2>&1 && break
  kill -0 $VPID 2>/dev/null || { echo "verifier exited; see $OUT/vllm.log"; exit 6; }
  sleep 10
done
curl -sf "$URL/health" >/dev/null || { echo "verifier not healthy; see $OUT/vllm.log"; exit 6; }

# 2. data (skipped when $PREP exists)
[ -d "$PREP" ] || "$PY" "$SPEC_SRC/scripts/prepare_data.py" --model "$TARGET" --data "$DATA" --output "$PREP" \
  --seq-length 8192 --render-endpoint "$URL" --seed 42 --num-preprocessing-workers 16 > "$OUT/prepare_train.log" 2>&1

# 3. train
TORCHRUN=$(dirname "$PY")/torchrun
set +e
CUDA_VISIBLE_DEVICES=$TRAIN_GPUS PYTHONPATH="$SPEC_SRC/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONFAULTHANDLER=1 \
  "$TORCHRUN" --standalone --nproc_per_node "$NPROC" "$SPEC_SRC/scripts/train.py" \
  --train-selector-only "${OBJ[@]}" --scheduler-total-steps "$STEPS" --train-data-ratio 0.999 --log-freq 10 \
  --speculator-type dflash2 \
  --from-pretrained "$CKPT" \
  --verifier-name-or-path "$TARGET" \
  --data-path "$PREP" \
  --hidden-states-path "$HS" \
  --vllm-endpoint "$URL/v1" \
  --on-missing generate --on-generate delete \
  --block-size 16 --target-layer-ids $TARGET_LAYERS --max-anchors 512 --dflash-decay-gamma 7.0 --total-seq-len 8192 \
  --optimizer adamw --lr 1e-4 --weight-decay 0.0 \
  --scheduler-type cosine --scheduler-warmup-ratio 0.005 \
  --epochs 1 --max-steps "$STEPS" --seed 42 --fsdp-shard \
  --save-path "$OUT/checkpoints" --log-dir "$OUT/logs" --run-name "path-scorer-27b-$ARM" \
  --checkpoint-freq 0.0625 --num-workers 8 --prefetch-factor 4 \
  2>&1 | tee "$OUT/train.log"
status=${PIPESTATUS[0]}
set -e
if [ "$status" -eq 0 ] && [ "${KEEP_OPTIMIZER:-0}" != 1 ]; then
  rm -f "$OUT"/checkpoints/*/optimizer_state_dict.pt
fi
exit "$status"
