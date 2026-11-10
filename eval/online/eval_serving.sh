#!/usr/bin/env bash
# Serve weight versions of an online run on the held-out sets: one server (serve_online.sh, started from DRAFT and
# SELECTOR), then for each version: load it in place, as during the run, and run eval_serving.py on every set.
# Results: <eval dir>/<version>.json.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../serving/common.sh"

usage() {
  cat <<'USAGE'
usage: GPU=g ROW=row RUN=dir DRAFT=dir SELECTOR=file VERSIONS="start v10 v25" SETS="a.jsonl:512 b.jsonl:128" eval_serving.sh
  ROW         dflash2 | arbora8 | arbora9 | arbora2 (serve_online.sh)
  RUN         the run's directory; snapshots are read from RUN/snap/v<k>
  DRAFT       start checkpoint of the server, SELECTOR its selector.safetensors (the trainer's v0 for an online run)
  VERSIONS    "start" = the server's start weights, v<k> = RUN/snap/v<k>
  SETS        held-out sets, FILE.jsonl:MAX_NEW_TOKENS
  EVAL_DIR    where results go (default RUN/eval)
  EXTRA_ENV   "VAR=value ..." for the server (serve_online.sh)
  CLIENT_CPUS CPU list for the client's taskset (optional)
USAGE
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
: "${GPU:?}" "${ROW:?}" "${RUN:?}" "${DRAFT:?}" "${SELECTOR:?}" "${VERSIONS:?}" "${SETS:?}"
PY=$(python_of aurora)
PORT=${PORT:-$((31000 + GPU))}; URL=http://127.0.0.1:$PORT
EV=${EVAL_DIR:-$RUN/eval}; mkdir -p "$EV"
read -ra SET_ARGS <<< "$SETS"
PF=$EV/server-gpu$GPU.pid
GPU=$GPU ROW=$ROW DRAFT=$DRAFT SELECTOR=$SELECTOR PORT=$PORT setsid bash "$HERE/serve_online.sh" > "$EV/server-gpu$GPU.log" 2>&1 &
echo $! > "$PF"
trap 'stop_server "$PF"' EXIT
wait_healthy "$URL" "$(cat "$PF")" 900
CL=(); [[ -n ${CLIENT_CPUS:-} ]] && CL=(taskset -c "$CLIENT_CPUS")
for v in $VERSIONS; do
  if [[ $v != start ]]; then
    curl -fsS -X POST "$URL/update_weights_from_disk" -H 'Content-Type: application/json' \
      -d "{\"model_path\": \"$RUN/snap/$v\", \"update_draft_model\": true, \"load_format\": \"arbora_online\", \"flush_cache\": false, \"weight_version\": \"$v\"}"
    echo
  fi
  "${CL[@]}" "$PY" "$HERE/eval_serving.py" --port "$PORT" --out "$EV/$v" "${SET_ARGS[@]}"
done
