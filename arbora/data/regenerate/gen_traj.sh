#!/usr/bin/env bash
# The target's own answers for training its Arbora experts (GLM-5.3-Flash, MiniMax-M3.1-Flash): target-only SGLang servers
# and gen_traj.py over a prompt file, greedy, at most 4,096 new tokens, the first 60,000 prompts in the shuffled order.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: gen_traj.sh serve <glm-5.3-flash|minimax-m3.1-flash> <target dir>
       gen_traj.sh run   <glm-5.3-flash|minimax-m3.1-flash> <target dir> <prompt jsonl> <out jsonl>

serve  start this node's target-only servers and wait until stopped (for a second node of the run below)
run    start this node's servers, generate <out jsonl>, stop the servers. The rows are the trainer rows of gen_traj.py.

Servers per node:
  glm-5.3-flash       one server, TP8, port 31000, listens on every interface (the paper used two nodes: gen_traj.sh serve on
                      the second node and EXTRA_URLS=http://<second node>:31000 here)
  minimax-m3.1-flash  two servers, TP4 each, GPUs 0-3 and 4-7, ports 31000 and 31001
Both: context 12,288, up to 128 running requests, client concurrency 256.

Environment:
  LIMIT                training rows (default 60000; 0 = the whole file)
  EXTRA_URLS           comma-separated servers of other nodes, also used by the client
  PYTHON_SGLANG_GLM    python of the sglang-glm env (default envs/sglang-glm/bin/python under ${ARBORA_ENVS:-<repo>/envs})
  SGLANG_STACK         directory holding the sglang/ package put first on PYTHONPATH (default
                       ${ARBORA_BUILD:-<repo>/build}/serving/<glm|minimax>; only the target runs, without a drafter)
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -ge 3 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
CMD=$1; PRESET=$2; T=$(realpath "$3")
case $CMD in
  serve) [ $# -eq 3 ] || { usage >&2; exit 2; } ;;
  run) [ $# -eq 5 ] || { usage >&2; exit 2; }; IN=$(realpath "$4"); OUT=$(realpath -m "$5")
       [ -e "$IN" ] || { echo "missing $IN" >&2; exit 3; } ;;
  *) usage >&2; exit 2 ;;
esac
PY=${PYTHON_SGLANG_GLM:-${ARBORA_ENVS:-$REPO/envs}/sglang-glm/bin/python}
case $PRESET in
  glm-5.3-flash) STACK=${SGLANG_STACK:-${ARBORA_BUILD:-$REPO/build}/serving/glm} ;;
  minimax-m3.1-flash) STACK=${SGLANG_STACK:-${ARBORA_BUILD:-$REPO/build}/serving/minimax} ;;
  *) usage >&2; exit 2 ;;
esac
[ -e "$STACK/sglang/__init__.py" ] || { echo "missing $STACK/sglang (envs/sglang-glm/bin/python arbora/serving/build_serving.py glm minimax)" >&2; exit 3; }
export PYTHONPATH="$STACK${PYTHONPATH:+:$PYTHONPATH}"

pids=(); urls=()
trap 'for p in "${pids[@]}"; do kill -TERM -- -"$p" 2>/dev/null || true; done' EXIT
trap 'exit 130' INT TERM
start() {   # <gpus> <port> <server arguments ...>
  local gpus=$1 port=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpus setsid "$PY" -m sglang.launch_server --model-path "$T" --port "$port" \
    --context-length 12288 --max-running-requests 128 --cuda-graph-max-bs-decode 128 "$@" &
  pids+=($!); urls+=("http://127.0.0.1:$port")
}
case $PRESET in
  glm-5.3-flash)
    start 0,1,2,3,4,5,6,7 31000 --tp-size 8 --mem-fraction-static 0.85 --host 0.0.0.0 ;;
  minimax-m3.1-flash)
    M=(--trust-remote-code --tp-size 4 --mem-fraction-static 0.88 --host 127.0.0.1 --enable-metrics
       --cuda-graph-backend-prefill breakable --disable-radix-cache)
    start 0,1,2,3 31000 "${M[@]}"
    start 4,5,6,7 31001 "${M[@]}" ;;
esac
if [ "$CMD" = serve ]; then wait; exit 0; fi
mkdir -p "$(dirname "$OUT")"
U=$(IFS=,; echo "${urls[*]}"); [ -z "${EXTRA_URLS:-}" ] || U=$U,$EXTRA_URLS
for u in ${U//,/ }; do
  for _ in $(seq 1 1800); do curl -fsS -m 5 "$u/health" >/dev/null 2>&1 && break; sleep 2; done
  curl -fsS -m 5 "$u/health" >/dev/null || { echo "server $u not healthy" >&2; exit 4; }
done
"$PY" "$HERE/gen_traj.py" --pool "$IN" --target "$T" --out "$OUT" --urls "$U" --concurrency 256 --limit "${LIMIT:-60000}"
echo "done: $(wc -l < "$OUT") rows in $OUT"
