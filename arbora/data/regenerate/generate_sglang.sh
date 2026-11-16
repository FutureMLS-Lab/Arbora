#!/usr/bin/env bash
# Regenerate the responses of a prompt file with a target that fits on one GPU (Qwen3-8B): one target-only SGLang
# server per GPU, gen_self_distill.py greedy, thinking on, up to 4096 new tokens, prompts split by row index.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: generate_sglang.sh <target model> <prompt jsonl> <output dir>

Starts one SGLang server for <target model> (HF id or local directory) on every GPU in CUDA_VISIBLE_DEVICES and runs
gen_self_distill.py against each, GPU k taking the prompts whose row index is k modulo the number of GPUs. Shard k is
written to <output dir>/shard<k>.jsonl (resumable: rerun to finish missing ids); merge the shards with
merge_shards.py. Suggested settings for Qwen3-8B: SGLang server with --tp-size 1 --dtype bfloat16
--attention-backend fa4 --mem-fraction-static 0.85 --cuda-graph-max-bs 256; client concurrency 256, greedy,
thinking on, max tokens 4096. The generation settings of the paper's corpus are not recorded; some of its answers are
longer than 4,096 tokens, and training reads the first 3,072 tokens.
Environment:
  PYTHON_AURORA         python of the aurora env (default: <repo>/envs/aurora/bin/python)
  SGLANG_STACK          directory holding the sglang/ package put first on PYTHONPATH
                        (default: ${ARBORA_BUILD:-<repo>/build}/serving/train-target, used as a plain target server)
  BASE_PORT             server port of GPU k is BASE_PORT + k (default: 31000)
  CONCURRENCY           client requests in flight per server (default: 256)
  MAX_TOKENS            default 4096
  CUDA_VISIBLE_DEVICES  default 0,1,2,3,4,5,6,7
Hardware: H100 80GB GPUs, one server per GPU.
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
[[ $# -eq 3 ]] || { usage; exit 2; }
T=$1; IN=$2; OUT=$3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
STACK=${SGLANG_STACK:-${ARBORA_BUILD:-$REPO/build}/serving/train-target}
BASE=${BASE_PORT:-31000}
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
N=${#GPUS[@]}
log() { echo "[$(date -u +%FT%TZ)] $*"; }
[[ -f "$IN" ]] || { log "missing $IN"; exit 3; }
[[ -d "$STACK/sglang" ]] || { log "missing $STACK/sglang (envs/aurora/bin/python serving/build_serving.py train-target)"; exit 3; }
mkdir -p "$OUT/logs"
export PYTHONPATH="$STACK${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false

PIDS=()
trap 'for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done' EXIT
for k in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$k]} "$PY" -m sglang.launch_server --model-path "$T" --host 127.0.0.1 \
    --port $((BASE + k)) --tp-size 1 --dtype bfloat16 --attention-backend fa4 --mem-fraction-static 0.85 \
    --skip-server-warmup --cuda-graph-max-bs 256 --nccl-port $((BASE + 2000 + k)) > "$OUT/logs/server$k.log" 2>&1 &
  PIDS+=($!)
done
for k in "${!GPUS[@]}"; do
  for _ in $(seq 1 120); do curl -fsS "http://127.0.0.1:$((BASE + k))/health" >/dev/null 2>&1 && break; sleep 5; done
  curl -fsS "http://127.0.0.1:$((BASE + k))/health" >/dev/null || { log "server $k never healthy; see $OUT/logs/server$k.log"; exit 4; }
done
log "=== $N servers healthy; generating ==="
CLIENTS=()
for k in "${!GPUS[@]}"; do
  "$PY" "$HERE/gen_self_distill.py" --in "$IN" --out "$OUT/shard$k.jsonl" --model "$T" --port $((BASE + k)) \
    --concurrency "${CONCURRENCY:-256}" --max-tokens "${MAX_TOKENS:-4096}" --shard "$k" --num-shards "$N" \
    --source "self-distill-$(basename "$T")" > "$OUT/logs/client$k.log" 2>&1 &
  CLIENTS+=($!)
done
rc=0
for p in "${CLIENTS[@]}"; do wait "$p" || rc=1; done
log "=== done (exit $rc); merge with: $PY $HERE/merge_shards.py --prompts $IN --out <responses.jsonl> $OUT/shard*.jsonl ==="
exit $rc
