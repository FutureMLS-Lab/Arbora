#!/usr/bin/env bash
# Several measured rounds on one server (protocol of GLM-5.3-Flash and MiniMax-M3.1-Flash: a server takes long to start,
# and the scoring method is fixed at server start, so each method gets one server and its rounds run back to back on it).
# Results: <out>/<method>/r<k>/ for k = first .. first + rounds - 1 (same layout as run_rounds.sh).
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$SERVING_DIR/methods.sh"

usage() {
  cat <<'EOF'
usage: run_server_rounds.sh MODEL METHOD --rounds R --eval FILE --out DIR [--first-round K] [--max-tokens T] [--port P]
                            [--temperature T] [--seed S]
Each round is one full pass over the eval file at one request (10 uncounted warm-up requests first).
  --rounds R        the number of rounds on this server: rounds K .. K + R - 1 (run_rounds.sh takes the last round)
  --first-round K   number of the first round (default 1)
  --temperature T   target sampling at temperature T on the server (*-samp stack); the client still sends temperature 0
  --seed S          seed of the sampling (default: the first round K). The rounds of one server continue the same
                    random stream, so every round draws new samples.
EOF
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
MODEL=$1 METHOD=$2; shift 2
ROUNDS="" EVAL="" OUT="" FIRST=1 MAXTOK=128 PORT=31000 TEMP="" SEED=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --rounds) ROUNDS=$2; shift 2 ;; --eval) EVAL=$2; shift 2 ;; --out) OUT=$2; shift 2 ;;
    --first-round) FIRST=$2; shift 2 ;; --max-tokens) MAXTOK=$2; shift 2 ;; --port) PORT=$2; shift 2 ;;
    --temperature) TEMP=$2; shift 2 ;; --seed) SEED=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ -n $ROUNDS && -n $EVAL && -n $OUT ]] || { usage >&2; exit 2; }
S=()
if [[ -n $TEMP ]]; then
  export SAMPLE_TEMP=$TEMP SAMPLE_SEED=${SEED:-$FIRST}
  S=(--temperature "$SAMPLE_TEMP" --seed "$SAMPLE_SEED")
fi
configure_method "$MODEL" "$METHOD"
[[ $CLIENT == generate ]] || { echo "use run_rounds.sh for $MODEL" >&2; exit 2; }
PY=$(python_of "$PYENV")
D=$OUT/$METHOD; mkdir -p "$D"
LOG=$D/server-r$FIRST.log
trap 'stop_server "$LOG.pid"' EXIT
URL=$(bash "$SERVING_DIR/launch_server.sh" "$MODEL" "$METHOD" --port "$PORT" --log "$LOG" "${S[@]}")
for ((k = FIRST; k < FIRST + ROUNDS; k++)); do
  echo "$(date -u +%FT%TZ) START $MODEL $METHOD round $k" | tee -a "$OUT/rounds.log"
  meta=$(printf '{"model": "%s", "method": "%s", "target": "%s", "concurrency": 1, "tokens_per_step": 16, "temperature": "%s", "seed": "%s"}' \
         "$MODEL" "$METHOD" "$TARGET_PATH" "${SAMPLE_TEMP:-0}" "${SAMPLE_SEED:-}")
  bash "$SERVING_DIR/measure.sh" --kind generate --url "$URL" --python "$PY" --target "$TARGET_PATH" --eval "$EVAL" \
    --out "$D/r$k" --max-tokens "$MAXTOK" --draft "${DRAFT_PATH:-none}" --meta "$meta"
  echo "$(date -u +%FT%TZ) END $MODEL $METHOD round $k" | tee -a "$OUT/rounds.log"
done
