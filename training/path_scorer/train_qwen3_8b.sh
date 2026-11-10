#!/usr/bin/env bash
# Qwen3-8B path scorer: greedy training sequences on 8 GPUs, then two scorers side by side on 4 GPUs each:
#   tree  the paper's path-scorer loss (runs/qwen3-8b-tree.json: tree loss, per-prefix threshold, T = 1, + 0.1 x CE,
#         16 nodes; LR 1e-4, 18,400 steps, cosine to 0; the paper uses the step with the best held-out AL, 12,000)
#   ce    the DFlash2 selector CE alone (runs/qwen3-8b-ce.json), the selector of the DFlash2 baseline row
# One greedy sequence per GPU per step, held-out AL every 1,000 steps.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: train_qwen3_8b.sh <out dir>
env (required): DRAFT     Qwen3-8B drafter dir (Aurora HF export: config.json + model.safetensors)
                CORPUS    the drafter's training file jsonl (prompts are drawn from it)
                EVAL      evaluation prompt file jsonl (its prompts are excluded from training)
env (optional): TARGET (default Qwen/Qwen3-8B), PYTHON_AURORA (default envs/aurora/bin/python),
                AURORA_SRC (default training/aurora), RUNS ("tree ce"), EVAL_TRACE (requests.jsonl of a serving
                run of DRAFT on EVAL: adds the offline AL on EVAL to the curve; reporting only)
Writes <out>/gen/ (greedy sequences), <out>/train/<run>.{json,safetensors,log}.
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 1 ] || { usage; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=$1
: "${DRAFT:?}" "${CORPUS:?}" "${EVAL:?}"
TARGET=${TARGET:-Qwen/Qwen3-8B}
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
AURORA_SRC=${AURORA_SRC:-$REPO/training/aurora}
export PYTHONPATH="$AURORA_SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
mkdir -p "$OUT/gen" "$OUT/train"

"$PY" -m torch.distributed.run --nproc-per-node 8 --master-port 29621 "$HERE/gen_greedy_qwen3_8b.py" \
  --out "$OUT/gen" --corpus "$CORPUS" --eval-prompts "$EVAL" --target "$TARGET" --num-prompts 32000
echo "greedy sequences: $(cat "$OUT"/gen/gen-*.jsonl | wc -l)"

train() {  # <gpus> <port> <run>
  local extra=()
  [ -n "${EVAL_TRACE:-}" ] && extra=(--eval "$EVAL" --eval-trace "$EVAL_TRACE")
  CUDA_VISIBLE_DEVICES=$1 "$PY" -m torch.distributed.run --nproc-per-node 4 --master-port "$2" \
    "$HERE/train_qwen3_8b.py" --aurora-src "$AURORA_SRC" --draft "$DRAFT" --target "$TARGET" --gen "$OUT/gen" \
    --runs "$HERE/runs/qwen3-8b-$3.json" --out "$OUT/train" --seqs 1 --eval-every 1000 "${extra[@]}" \
    > "$OUT/train/$3.log" 2>&1
}
pids=()
gpus=(0,1,2,3 4,5,6,7); port=29631; i=0
for run in ${RUNS:-tree ce}; do
  train "${gpus[$i]}" "$port" "$run" & pids+=($!)
  i=$((i + 1)); port=$((port + 1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -h "best step" "$OUT"/train/*.log || true
exit $rc
