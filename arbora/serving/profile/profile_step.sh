#!/usr/bin/env bash
# Per-step time breakdown (the paper's appendix section Per-Step Latency): start the server of (model, method) with the paper's
# settings (without --enable-metrics), record a torch-profiler window, stop the server, and split the step.
#   Qwen3-8B:     200 decode steps at one request (GPU activity), split by seg_breakdown_8b.py
#   Qwen3.8-27B:  30 decode steps per concurrency level (CPU + GPU, TP rank 0 trace), split by seg_breakdown_27b.py
set -euo pipefail
source "$(dirname "$0")/../common.sh"
source "$SERVING_DIR/methods.sh"

usage() {
  cat <<'EOF'
usage: profile_step.sh MODEL METHOD --eval EVAL.jsonl --out DIR [--levels "1 16"] [--port P]
  MODEL    qwen3-8b | qwen3.8-27b
  --levels Qwen3.8-27B concurrency levels (default 1; the paper also reports 16 for DFlash2 and Arbora)
Writes DIR/<trace files> and DIR/breakdown.txt (Qwen3.8-27B: DIR/c<C>/ and DIR/breakdown-c<C>.txt).
EOF
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
MODEL=$1 METHOD=$2; shift 2
EVAL="" OUT="" LEVELS=1 PORT=31000
while [[ $# -gt 0 ]]; do
  case $1 in
    --eval) EVAL=$2; shift 2 ;; --out) OUT=$2; shift 2 ;; --levels) LEVELS=$2; shift 2 ;; --port) PORT=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $EVAL && -n $OUT ]] || { usage >&2; exit 2; }
[[ -e $OUT ]] && { echo "output exists: $OUT" >&2; exit 3; }
mkdir -p "$OUT"
configure_method "$MODEL" "$METHOD"
PY=$(python_of "$PYENV")
P=$SERVING_DIR/profile
trap 'stop_server "$OUT/server.pid"' EXIT
URL=$(bash "$SERVING_DIR/launch_server.sh" "$MODEL" "$METHOD" --port "$PORT" --no-metrics --log "$OUT/server.log" \
      --pid-file "$OUT/server.pid")
case $MODEL in
  qwen3-8b)
    "${PIN[@]}" "$PY" "$P/profile_client.py" "$URL" "$EVAL" "$OUT" --mode sequential
    stop_server "$OUT/server.pid"
    tr=$(ls "$OUT"/*.trace.json.gz | tail -1)
    first=(); [[ $METHOD == dflash2 ]] && first=(--target-first)   # the chain row verifies before it drafts
    "$PY" "$P/seg_breakdown_8b.py" "$tr" --label "$METHOD" "${first[@]}" | tee "$OUT/breakdown.txt" ;;
  qwen3.8-27b)
    "$PY" "$P/profile_client.py" "$URL" "$EVAL" "$OUT" --mode streams --levels "$LEVELS"
    stop_server "$OUT/server.pid"
    for c in $LEVELS; do
      tr=$(ls "$OUT"/c$c/*TP-0*.trace.json.gz | head -1)
      "$PY" "$P/seg_breakdown_27b.py" "$tr" --label "$METHOD c=$c" | tee "$OUT/breakdown-c$c.txt"
    done ;;
  *) echo "profiling is set up for qwen3-8b and qwen3.8-27b" >&2; exit 2 ;;
esac
