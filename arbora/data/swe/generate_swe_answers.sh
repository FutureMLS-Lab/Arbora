#!/usr/bin/env bash
# Generate the Qwen3-8B answers of the SWE training prompts: one SGLang server per GPU (target only, thinking off,
# greedy, max_tokens 512), then gen_swe_answers.py writes answers.jsonl and the training file train.jsonl.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: generate_swe_answers.sh <train-prompts.jsonl> <out dir>

Environment:
  TARGET_MODEL   local directory of Qwen/Qwen3-8B (required)
  SGLANG_STACK   directory holding the patched sglang/ package of the Qwen3-8B serving stack
                 (default ${ARBORA_BUILD:-build}/serving/qwen3-8b)
  PYTHON_AURORA  python of the Aurora env (default envs/aurora/bin/python under ${ARBORA_ENVS:-<repo>/envs})
  GPUS           space-separated GPU ids (default "0 1 2 3 4 5 6 7"); BACKEND attention backend (default fa4)
Writes <out dir>/answers.jsonl, <out dir>/train.jsonl (+ .stats.json) and server logs in <out dir>/logs.
EOF
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 2 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PROMPTS=$(realpath "$1"); D=$(realpath -m "$2")
: "${TARGET_MODEL:?set TARGET_MODEL}"
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$ROOT/envs}/aurora/bin/python}
SG=$(realpath "${SGLANG_STACK:-${ARBORA_BUILD:-$ROOT/build}/serving/qwen3-8b}")
[ -e "$SG/sglang/__init__.py" ] || { echo "missing $SG/sglang" >&2; exit 3; }
export PYTHONPATH="$SG${PYTHONPATH:+:$PYTHONPATH}" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 PYTHONNOUSERSITE=1 \
  TOKENIZERS_PARALLELISM=false
GPUS=${GPUS:-0 1 2 3 4 5 6 7}; BACKEND=${BACKEND:-fa4}
mkdir -p "$D/logs"
pids=(); ports=()
cleanup() { for p in "${pids[@]}"; do kill -TERM -- -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
for g in $GPUS; do
  port=$((31000 + g)); ports+=("$port")
  CUDA_VISIBLE_DEVICES=$g setsid "$PY" -m sglang.launch_server --model-path "$TARGET_MODEL" --host 127.0.0.1 \
    --port "$port" --tp-size 1 --dtype bfloat16 --attention-backend "$BACKEND" --mem-fraction-static 0.85 \
    --context-length 16384 --skip-server-warmup > "$D/logs/server-gpu$g.log" 2>&1 &
  pids+=($!)
done
for port in "${ports[@]}"; do
  for _ in $(seq 1 300); do curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 2; done
  curl -fsS "http://127.0.0.1:$port/health" >/dev/null || { echo "server $port not healthy" >&2; exit 6; }
done
"$PY" "$HERE/gen_swe_answers.py" --prompts "$PROMPTS" --answers "$D/answers.jsonl" --train "$D/train.jsonl" \
  --ports "$(IFS=,; echo "${ports[*]}")" --model "$TARGET_MODEL"
