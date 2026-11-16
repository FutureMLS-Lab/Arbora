#!/usr/bin/env bash
# The target's greedy answers to SWE-500 (thinking off, up to 512 tokens) from a target-only SGLang server on one GPU, then the
# held-out sets (make_eval_sets.py).
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: gen_test_answers.sh <Qwen3-8B dir> <dir with swe500.jsonl of build_stream.py> <evaluation prompt jsonl> <run>/pass1 <out dir>

<run>/pass1: the directory with requests.jsonl of a serving run of the Qwen3-8B drafter on the evaluation prompt file
(make_eval_sets.py).
Writes <out dir>/swe500-answers.jsonl, swe500.jsonl and other.jsonl.
Environment: GPU (default 0), PYTHON_AURORA (default envs/aurora/bin/python under ${ARBORA_ENVS:-<repo>/envs}),
  SGLANG_STACK (default ${ARBORA_BUILD:-<repo>/build}/serving/qwen3-8b; only the target runs, without a drafter)
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 5 ] || { usage >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
T=$(realpath "$1"); STREAM_DIR=$(realpath "$2"); EVAL=$(realpath "$3"); TRACE=$(realpath "$4"); OUT=$(realpath -m "$5")
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
STACK=${SGLANG_STACK:-${ARBORA_BUILD:-$REPO/build}/serving/qwen3-8b}
[ -e "$STACK/sglang/__init__.py" ] || { echo "missing $STACK/sglang (envs/aurora/bin/python arbora/serving/build_serving.py qwen3-8b)" >&2; exit 3; }
export PYTHONPATH="$STACK${PYTHONPATH:+:$PYTHONPATH}" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 PYTHONNOUSERSITE=1 \
  TOKENIZERS_PARALLELISM=false
GPU=${GPU:-0}; PORT=$((31000 + GPU)); mkdir -p "$OUT/logs"
CUDA_VISIBLE_DEVICES=$GPU setsid "$PY" -m sglang.launch_server --model-path "$T" --host 127.0.0.1 \
  --port "$PORT" --tp-size 1 --dtype bfloat16 --attention-backend fa4 --mem-fraction-static 0.85 --context-length 16384 \
  --skip-server-warmup > "$OUT/logs/target-only-gpu$GPU.log" 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null || kill -TERM $SP 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy; see $OUT/logs" >&2; exit 6; }
"$PY" "$HERE/gen_test_answers.py" --prompts "$STREAM_DIR/swe500.jsonl" --out "$OUT/swe500-answers.jsonl" --port "$PORT" --target "$T"
"$PY" "$HERE/make_eval_sets.py" --out "$OUT" --target "$T" --eval "$EVAL" --trace "$TRACE" --swe-prompts "$STREAM_DIR/swe500.jsonl" \
  --swe-answers "$OUT/swe500-answers.jsonl"
echo "done: $OUT"
