#!/usr/bin/env bash
# Train a DFlash2 drafter or its Arbora experts with speculators: a vLLM server on the target exports hidden states
# to a directory, FSDP training ranks read them. Shared by Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: train_speculators.sh <target> <drafter|experts|experts-decay> <out dir>

<target>: qwen3.8-27b, glm-5.3-flash, minimax-m3.1-flash (settings in speculators_targets.sh) or custom.

  drafter        (qwen3.8-27b) the z-lab drafter (import_zlab_dflash2.py) trained for 4 epochs at LR 1e-4, cosine with
                 0.5% warm-up; one checkpoint per epoch in <out dir>/checkpoints/<epoch>. The paper uses the epoch-3
                 checkpoint, <out dir>/checkpoints/2. With DRAFTER_STEPS (further training of a trained drafter): one
                 cosine schedule of that many steps instead (0.5% warm-up, end checkpoint <out dir>/checkpoints/0).
  experts        frozen drafter + 8 eighth-width Arbora experts per layer (build_expert_init.py); each block trains
                 only the Arbora expert whose path-selector chain is correct longest (ties by CE), with DFlash2's loss;
                 the historical router tensors stay frozen (training/README.md). LR 6e-4 after 55 warm-up steps, then
                 constant; a model-only checkpoint every 2,000 steps in <out dir>/checkpoints/step<N>.
                 qwen3.8-27b: 16,000-step schedule, the paper continues from checkpoints/step4000. glm-5.3-flash,
                 minimax-m3.1-flash: 4,000 steps, end checkpoint checkpoints/0.
  experts-decay  from the step-4,000 checkpoint: fresh optimizer, LR 6e-4 -> 0 by cosine over 2,000 steps without
                 warm-up. qwen3.8-27b: runs all 2,000 steps, checkpoints/step1000 (global step 5,000) is used in the
                 paper. glm-5.3-flash, minimax-m3.1-flash: stops at its step 1,000, checkpoints/0 (global step 5,000).

Required environment:
  TARGET   local directory of the target; for glm-5.3-flash the trainer's view (make_verifier_view.py)
  PREP     prepared training dataset (data/README.md). If PREP has no *.arrow files and DATA is set, it is built
           from DATA (the trajectory JSONL) with speculators' prepare_data.py.
  INIT     warm-start checkpoint (config.json + model.safetensors):
             drafter        import_zlab_dflash2.py output
             experts        build_expert_init.py output (prepare_experts_inputs.sh writes <dir>/init)
             experts-decay  the step-4,000 checkpoint of the experts run
Optional environment (defaults per target in speculators_targets.sh):
  TARGET_LAYERS, EXPERT_WIDTH, TRAIN_GPUS (one rank per GPU), VERIFIER_GPUS, NUM_WORKERS
  VERIFIER_HOST       address of a hidden-state server on another node (run_verifier.sh there), required for glm-5.3-flash,
                      whose target needs 8 GPUs while training uses 4; HS_DIR must then be on storage both nodes see.
                      Unset: the server runs here on VERIFIER_GPUS.
  HS_DIR              hidden-state exchange directory (default /dev/shm/hidden_states)
  PORT                server port (default 8000)
  MAX_STEPS           stop after this many steps, e.g. 20 for a smoke test
  DRAFTER_LR          drafter only: learning rate (default 1e-4)
  DRAFTER_STEPS       drafter only: --epochs 1 --max-steps N --scheduler-total-steps N instead of --epochs 4
  DRAFTER_DATA_RATIO  drafter only: --train-data-ratio (default: speculators' 0.9, i.e. 10% held out for validation)
                      The paper's further training of the epoch-3 drafter (Appendix C.3): DRAFTER_STEPS=36800 and
                      DRAFTER_DATA_RATIO=0.999, then from its checkpoints/0 DRAFTER_STEPS=11000 DRAFTER_LR=3e-5
                      DRAFTER_DATA_RATIO=0.999.
  RESUME=1            drafter only: continue a run whose <out dir>/checkpoints exists: the trainer resumes from the newest
                      numbered checkpoint there (model, optimizer, scheduler, position in the data). Without it the script
                      refuses. experts and experts-decay save model-only checkpoints: start them again in a new <out dir>.
  SPECULATORS         patched speculators checkout (build_speculators.sh); default
                      ${ARBORA_BUILD:-build}/training/speculators/{drafter-and-path-scorer|arbora-experts}
  PYTHON_SPECULATORS  trainer env python (default envs/speculators/bin/python under ${ARBORA_ENVS:-<repo>/envs})

A hidden-state server that stops answering: qwen3.8-27b with the server on this machine restarts it after 2 failed probes,
30 s apart (the process group is killed, the GPUs are awaited, the same command runs again), and the trainer skips the samples
it cannot get in the meantime. glm-5.3-flash, minimax-m3.1-flash and a server on another node stop after 3 minutes.
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 3 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
# shellcheck source=speculators_targets.sh
. "$HERE/speculators_targets.sh"
PRESET=$1; MODE=$2; OUT=$(realpath -m "$3")
speculators_target "$PRESET"
: "${TARGET:?set TARGET}" "${PREP:?set PREP}" "${INIT:?set INIT}"
ENVS=${ARBORA_ENVS:-$ROOT/envs}
PY=${PYTHON_SPECULATORS:-$ENVS/speculators/bin/python}
VHOST=${VERIFIER_HOST:-}
if [ -n "$VHOST" ]; then HS=${HS_DIR:?VERIFIER_HOST is set: set HS_DIR to a directory both nodes see}
else HS=${HS_DIR:-/dev/shm/hidden_states}; fi
PORT=${PORT:-8000}
NPROC=$(echo "$TRAIN_GPUS" | tr ',' '\n' | wc -l)

[ "${RESUME:-0}" != 1 ] || [ "$MODE" = drafter ] \
  || { echo "RESUME=1 works only for drafter: $MODE saves model-only checkpoints, start it again in a new <out dir>" >&2; exit 3; }

BLOCK=16; ANCHORS=512; GAMMA=7.0
COMMON=(--train-data-ratio 0.999 --log-freq 10)
EXPERT_ARGS=(--balance-weight 0.01 --router-lr-multiplier 0.8333333 "${COMMON[@]}")
case $MODE in
  drafter)
    SPEC=${SPECULATORS:-${ARBORA_BUILD:-$ROOT/build}/training/speculators/drafter-and-path-scorer}
    TYPE=dflash2; LR=${DRAFTER_LR:-1e-4}; WARMUP=0.005
    if [ -z "${DRAFTER_STEPS:-}" ]; then
      STEP_ARGS=(--epochs 4); EXTRA=(--log-freq 10)
    else
      STEP_ARGS=(--epochs 1 --max-steps "$DRAFTER_STEPS"); EXTRA=(--scheduler-total-steps "$DRAFTER_STEPS" --log-freq 10)
    fi
    [ -z "${DRAFTER_DATA_RATIO:-}" ] || EXTRA+=(--train-data-ratio "$DRAFTER_DATA_RATIO") ;;
  experts|experts-decay)
    SPEC=${SPECULATORS:-${ARBORA_BUILD:-$ROOT/build}/training/speculators/arbora-experts}
    TYPE=dflash2_exd; LR=6e-4
    grep -q "\"specialist_intermediate_size\": $EXPERT_WIDTH" "$INIT/config.json" && grep -q '"num_specialists": 8' "$INIT/config.json" \
      || { echo "$INIT is not the 8 x $EXPERT_WIDTH Arbora experts checkpoint" >&2; exit 3; }
    # per block, train only the best of the 8 Arbora experts (ties by CE); drafter and token_router frozen
    export D2_WTA=1 D2_WTA_TIE=ce D2_WTA_PATHS=experts D2_FREEZE_NON_SPECIALIST=1 D2_FREEZE_ROUTER=1
    if [ "$MODE" = experts ]; then
      WARMUP=0.005; export D2_SAVE_EVERY_STEPS=2000
      STEP_ARGS=(--epochs 1 --max-steps "$EXPERTS_STEPS")
      EXTRA=("${EXPERT_ARGS[@]}" --scheduler-total-steps "$EXPERTS_STEPS" --scheduler-warmup-steps 55
             --scheduler-num-cosine-cycles 0)
    else
      WARMUP=0; [ "$DECAY_SAVE_EVERY" = 0 ] || export D2_SAVE_EVERY_STEPS=$DECAY_SAVE_EVERY
      STEP_ARGS=(--epochs 1 --max-steps "$DECAY_MAX_STEPS")
      EXTRA=("${EXPERT_ARGS[@]}" --scheduler-total-steps 2000 --scheduler-warmup-steps 0
             --scheduler-num-cosine-cycles 0.5)
    fi ;;
  *) usage >&2; exit 2 ;;
esac
[ -z "${MAX_STEPS:-}" ] || STEP_ARGS+=(--max-steps "$MAX_STEPS")
[ -z "$TRUST_REMOTE_CODE" ] || EXTRA+=("$TRUST_REMOTE_CODE")

command -v "$PY" >/dev/null || { echo "missing python: $PY" >&2; exit 3; }
for p in "$SPEC/scripts/train.py" "$SPEC/scripts/launch_vllm.py" "$SPEC/src/speculators/__init__.py" \
         "$TARGET/config.json" "$INIT/config.json" "$INIT/model.safetensors"; do
  [ -e "$p" ] || { echo "missing: $p" >&2; exit 3; }
done
# the warm-start config must name the target, else speculators trains on uniform targets
"$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('speculators_config',{}).get('verifier',{}).get('name_or_path') else 1)" \
  "$INIT/config.json" || { echo "$INIT/config.json lacks speculators_config.verifier.name_or_path" >&2; exit 3; }
[ "${RESUME:-0}" = 1 ] || [ ! -e "$OUT/checkpoints" ] \
  || { echo "$OUT/checkpoints exists; refusing to overwrite (RESUME=1 resumes from it)" >&2; exit 3; }
mkdir -p "$OUT" "$HS"

SERVER=""; TP=""
trap 'for p in $SERVER $TP; do kill -TERM -- -"$p" 2>/dev/null || true; done' EXIT
trap 'exit 130' INT TERM
start_server() {  # <log file> <provenance dir>
  SPECULATORS=$SPEC HS_DIR=$HS PORT=$PORT PROVENANCE_DIR=$2 \
    setsid bash "$HERE/run_verifier.sh" "$PRESET" >> "$1" 2>&1 &
  SERVER=$!
}
gpus_free() { [ "$(nvidia-smi -i "$VERIFIER_GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ]; }
restart_server() {  # same command; up to 5 minutes for the GPUs and 10 for the server
  kill -TERM -- -"$SERVER" 2>/dev/null || true
  sleep 20
  kill -KILL -- -"$SERVER" 2>/dev/null || true
  sleep 5
  for _ in $(seq 1 30); do gpus_free && break; sleep 10; done
  RESTARTS=$((RESTARTS + 1))
  start_server "$OUT/vllm-restart$RESTARTS.log" "$OUT/vllm_provenance_restart$RESTARTS"
  for _ in $(seq 1 60); do
    curl -sf -m 10 "http://$ENDPOINT/health" >/dev/null 2>&1 && return 0
    sleep 10
  done
  echo "restarted hidden-state server not healthy after 10 minutes" >&2
}
if [ -z "$VHOST" ]; then
  echo "=== hidden-state server (vLLM) on GPUs $VERIFIER_GPUS ==="
  export TARGET_LAYERS VERIFIER_LAST VERIFIER_GPUS
  start_server "$OUT/vllm.log" "$OUT/vllm_provenance"
  ENDPOINT=127.0.0.1:$PORT
else
  ENDPOINT=$VHOST:$PORT
fi
for _ in $(seq 1 360); do
  curl -sf "http://$ENDPOINT/health" >/dev/null 2>&1 && break
  if [ -z "$VHOST" ]; then
    kill -0 "$SERVER" 2>/dev/null || { echo "hidden-state server exited; see $OUT/vllm.log" >&2; exit 4; }
  fi
  sleep 10
done
curl -sf "http://$ENDPOINT/health" >/dev/null || { echo "hidden-state server at $ENDPOINT not healthy" >&2; exit 4; }

if ! ls "$PREP"/*.arrow >/dev/null 2>&1; then
  : "${DATA:?PREP has no prepared dataset: set DATA to the trajectory JSONL to build it}"
  echo "=== prepare-data -> $PREP ==="
  "$PY" "$SPEC/scripts/prepare_data.py" --model "$TARGET" --data "$DATA" --output "$PREP" \
    --seq-length 8192 --render-endpoint "http://$ENDPOINT" --seed 42 --num-preprocessing-workers 16 \
    > "$OUT/prepare_train.log" 2>&1
fi

echo "=== train $MODE ($TYPE, $PRESET) on GPUs $TRAIN_GPUS -> $OUT ==="
CUDA_VISIBLE_DEVICES=$TRAIN_GPUS PYTHONFAULTHANDLER=1 PYTHONPATH="$SPEC/src${PYTHONPATH:+:$PYTHONPATH}" \
  setsid "$(dirname "$PY")/torchrun" --standalone --nproc_per_node "$NPROC" \
  "$SPEC/scripts/train.py" "${EXTRA[@]}" \
  --speculator-type "$TYPE" --from-pretrained "$INIT" \
  --verifier-name-or-path "$TARGET" \
  --data-path "$PREP" \
  --hidden-states-path "$HS" \
  --vllm-endpoint "http://$ENDPOINT/v1" \
  --on-missing generate --on-generate delete \
  --block-size "$BLOCK" --target-layer-ids $TARGET_LAYERS --max-anchors "$ANCHORS" --dflash-decay-gamma "$GAMMA" \
  --total-seq-len 8192 \
  --optimizer adamw --lr "$LR" --weight-decay 0.0 \
  --scheduler-type cosine --scheduler-warmup-ratio "$WARMUP" \
  "${STEP_ARGS[@]}" --seed 42 --fsdp-shard \
  --save-path "$OUT/checkpoints" --log-dir "$OUT/logs" --run-name "$(basename "$OUT")" \
  --checkpoint-freq 1.0 --num-workers "$NUM_WORKERS" --prefetch-factor 4 \
  > >(tee -a "$OUT/train.log") 2>&1 &
TP=$!
# a trainer without its server keeps running on failed hidden-state requests and skips those samples: restart the server
# (qwen3.8-27b with the server here), or stop the trainer after 3 minutes without an answer
bad=0; RESTARTS=0
while kill -0 "$TP" 2>/dev/null; do
  if curl -sf -m 10 "http://$ENDPOINT/health" >/dev/null 2>&1; then bad=0; else bad=$((bad + 1)); fi
  if [ "$PRESET" = qwen3.8-27b ] && [ -z "$VHOST" ]; then
    if [ "$bad" -ge 2 ]; then
      echo "hidden-state server not answering: restarting it" >&2
      restart_server
      bad=0
    fi
  else
    [ "$bad" -lt 6 ] || { echo "hidden-state server not answering: stopping the trainer" >&2; exit 9; }
  fi
  sleep 30
done
rc=0; wait "$TP" || rc=$?
[ "$rc" = 0 ] || { echo "trainer exited with status $rc" >&2; exit "$rc"; }
# keep weights and config only
rm -f "$OUT"/checkpoints/*/optimizer_state_dict.pt
echo "=== done: $OUT/checkpoints ==="
