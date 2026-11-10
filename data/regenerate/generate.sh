#!/usr/bin/env bash
# Regenerate the responses of a prompt file with a target model on one 8-GPU node:
# vLLM OpenAI server (tensor parallel 2 x data parallel 4) + gen_self_distill.py (greedy, thinking on, 4096 tokens).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: generate.sh <target model> <prompt jsonl> <output jsonl> [gen_self_distill.py arguments]

Starts a vLLM server for <target model> (HF id or local directory) on 8 GPUs, generates one answer per prompt into
<output jsonl> (resumable: rerun to finish missing ids), prints a summary and stops the server.
Paper settings for Qwen3.8-27B: --tensor-parallel-size 2 --data-parallel-size 4 --max-model-len 12288
--gpu-memory-utilization 0.9 --max-num-seqs 128 --enable-prefix-caching; client concurrency 256, max tokens 4096.
Extra arguments go to gen_self_distill.py, e.g. --shard 3 --num-shards 8 to process one eighth of the prompts.
Environment:
  PYTHON_VLLM           python of the vLLM env (default: <repo>/envs/vllm/bin/python)
  PORT                  server port (default: 8200)
  TP, DP                tensor / data parallel sizes (default: 2, 4)
  MAX_MODEL_LEN         default 12288
  CONCURRENCY           client requests in flight (default: 256)
  MAX_TOKENS            default 4096
  CUDA_VISIBLE_DEVICES  default 0,1,2,3,4,5,6,7
Hardware: one node with 8 x H100 80GB.
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
[[ $# -ge 3 ]] || { usage; exit 2; }
T=$1; IN=$2; OUT=$3; shift 3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_VLLM:-${ARBORA_ENVS:-$REPO/envs}/vllm/bin/python}
PORT=${PORT:-8200}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
log() { echo "[$(date -u +%FT%TZ)] $*"; }
[[ -f "$IN" ]] || { log "missing $IN"; exit 3; }
mkdir -p "$(dirname "$OUT")"

log "=== $(wc -l < "$IN") prompts; vLLM TP${TP:-2} x DP${DP:-4} ==="
"$PY" -m vllm.entrypoints.openai.api_server --model "$T" --served-model-name "$T" --port "$PORT" \
  --tensor-parallel-size "${TP:-2}" --data-parallel-size "${DP:-4}" --max-model-len "${MAX_MODEL_LEN:-12288}" \
  --gpu-memory-utilization 0.9 --max-num-seqs 128 --enable-prefix-caching > "$OUT.vllm.log" 2>&1 &
VPID=$!
trap 'kill "$VPID" 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$VPID" 2>/dev/null || { log "vLLM exited; see $OUT.vllm.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { log "vLLM never became healthy; see $OUT.vllm.log"; exit 1; }

log "=== generate ==="
"$PY" "$HERE/gen_self_distill.py" --in "$IN" --out "$OUT" --model "$T" --port "$PORT" \
  --concurrency "${CONCURRENCY:-256}" --max-tokens "${MAX_TOKENS:-4096}" "$@"
log "=== done: $(wc -l < "$OUT") rows ==="
"$PY" - "$OUT" <<'PY'
import collections, json, sys
n = 0; fr = collections.Counter(); toks = []; think = 0
for line in open(sys.argv[1]):
    r = json.loads(line); n += 1; fr[r.get("finish_reason")] += 1; toks.append(r.get("gen_tokens") or 0)
    think += "</think>" in r["conversations"][1]["content"]
toks.sort()
print(f"rows {n} finish {dict(fr)} | gen tokens mean {sum(toks) / max(n, 1):.0f} p50 {toks[n // 2] if n else 0} | "
      f"rows with </think>: {think}")
PY
