#!/usr/bin/env bash
# Lossless reference: the target alone decodes every prompt greedily and returns its top-2 log-probs at each position
# (clients/lossless_client.py --logprobs). summarize_rounds.py compares every measured run with this file.
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$SERVING_DIR/methods.sh"

usage() {
  cat <<'EOF'
usage: run_reference.sh MODEL --eval FILE --out REF.jsonl [--max-tokens T] [--port P]
Uses the model's target-only server (launch_server.sh MODEL target).
EOF
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
MODEL=$1; shift
EVAL="" OUT="" MAXTOK=128 PORT=31000
while [[ $# -gt 0 ]]; do
  case $1 in
    --eval) EVAL=$2; shift 2 ;; --out) OUT=$2; shift 2 ;; --max-tokens) MAXTOK=$2; shift 2 ;; --port) PORT=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $EVAL && -n $OUT ]] || { usage >&2; exit 2; }
configure_method "$MODEL" target
PY=$(python_of "$PYENV")
mkdir -p "$(dirname "$OUT")"
LOG=$OUT.server.log
trap 'stop_server "$LOG.pid"' EXIT
URL=$(bash "$SERVING_DIR/launch_server.sh" "$MODEL" target --port "$PORT" --log "$LOG")
"${PIN[@]}" "$PY" "$SERVING_DIR/clients/lossless_client.py" "$URL" "$TARGET_PATH" "$OUT.tmp" --logprobs "$EVAL:$MAXTOK"
mv "$OUT.tmp" "$OUT"
