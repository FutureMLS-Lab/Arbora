#!/usr/bin/env bash
# One group of the online-learning run: for an online group the trainer (online_trainer.py, live mode) writes its start
# snapshot v0, the server (eval/online/serve_online.sh) starts from v0, then the stream driver (eval/online/stream_driver.py)
# sends the request stream one request at a time and appends every finished request to served.jsonl, which the trainer reads;
# the trainer loads a new snapshot into the server every SYNC_SEC seconds. A fixed group runs the server and the driver only.
set -uo pipefail

usage() {
  cat <<'USAGE'
usage: GROUP=<name> MODE=arbora|dflash2 ONLINE=1|0 SERVE_GPU=g LIMIT=N [TRAIN_GPUS=a,b] [TRAIN_ARGS="..."] run_online.sh

Required environment:
  ONLINE_DIR    output root; the group writes <ONLINE_DIR>/<GROUP>/ (served.jsonl, snap/, versions.jsonl, logs/)
  STREAM        stream.jsonl of data/online/build_stream.py
  TARGET        local Qwen3-8B directory
  DRAFTER       the drafter (HF export directory)
  EXPERTS       the drafter with its 8 Arbora experts (HF export directory)
  PATH_SCORER   the trained path scorer (safetensors)
  SELECTOR      DFlash2's path selector of the drafter (safetensors)
Optional environment:
  SYNC_SEC (120), ONLINE_ROW (server row of an online arbora group: arbora9 by default, arbora8, arbora2),
  SYNC_ROOT (snapshot exchange directory on a RAM disk, default /dev/shm/online-sync), TRAIN_CPUS, DRIVER_CPUS (taskset CPU
  lists; unset = no pinning), AURORA_SRC (default training/aurora), PYTHON_AURORA (default envs/aurora/bin/python)
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
: "${GROUP:?set GROUP}" "${MODE:?set MODE}" "${ONLINE:?set ONLINE}" "${SERVE_GPU:?set SERVE_GPU}" "${LIMIT:?set LIMIT}"
: "${ONLINE_DIR:?set ONLINE_DIR}" "${STREAM:?set STREAM}" "${TARGET:?set TARGET}" "${SELECTOR:?set SELECTOR}"

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
TREE=${AURORA_SRC:-$REPO/training/aurora}
OUT=$ONLINE_DIR/$GROUP; SYNC=${SYNC_ROOT:-/dev/shm/online-sync}/$GROUP; mkdir -p "$OUT/logs"
PORT=$((31000 + SERVE_GPU)); URL=http://127.0.0.1:$PORT
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/logs/run.log"; }
pin() { local cpus=$1; shift; if [ -n "$cpus" ]; then taskset -c "$cpus" "$@"; else "$@"; fi; }
pids=()
cleanup() { for p in "${pids[@]}"; do kill -TERM -- -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; done; }
trap cleanup EXIT
touch "$OUT/served.jsonl"
if [ "$ONLINE" = 1 ]; then
  : "${TRAIN_GPUS:?set TRAIN_GPUS}"
  N=$(echo "$TRAIN_GPUS" | tr ',' '\n' | wc -l)
  PIN=(); [ -z "${TRAIN_CPUS:-}" ] || PIN=(taskset -c "$TRAIN_CPUS")
  if [ "$MODE" = arbora ]; then MODEL=(--experts "${EXPERTS:?set EXPERTS}" --path-scorer "${PATH_SCORER:?set PATH_SCORER}")
  else MODEL=(--drafter "${DRAFTER:?set DRAFTER}"); fi
  # shellcheck disable=SC2086
  env PYTHONPATH="$TREE" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" \
    setsid "${PIN[@]}" "$PY" -m torch.distributed.run --nproc-per-node "$N" \
    --master-port $((29800 + SERVE_GPU)) "$HERE/online_trainer.py" --mode "$MODE" --tree "$TREE" --target "$TARGET" \
    "${MODEL[@]}" --selector "$SELECTOR" --stream "$OUT/served.jsonl" --out "$OUT" \
    --sync-dir "$SYNC" --reload-url "$URL/update_weights_from_disk" --sync-sec "${SYNC_SEC:-120}" --score 0 \
    ${TRAIN_ARGS:-} > "$OUT/logs/trainer.log" 2>&1 &
  pids+=($!)
  for _ in $(seq 1 600); do [ -e "$SYNC/v0/READY" ] && break; kill -0 "${pids[0]}" 2>/dev/null || { log "trainer exited"; exit 5; }; sleep 2; done
  [ -e "$SYNC/v0/READY" ] || { log "no v0"; exit 5; }
  DRAFT=$SYNC/v0; ROW_SELECTOR=$SYNC/v0/selector.safetensors
  if [ "$MODE" = arbora ]; then ROW=${ONLINE_ROW:-arbora9}; else ROW=dflash2; fi
else
  if [ "$MODE" = arbora ]; then ROW=arbora8; DRAFT=${EXPERTS:?set EXPERTS}; ROW_SELECTOR=${PATH_SCORER:?set PATH_SCORER}
  else ROW=dflash2; DRAFT=${DRAFTER:?set DRAFTER}; ROW_SELECTOR=$SELECTOR; fi
fi
log "group $GROUP mode $MODE online $ONLINE row $ROW gpu $SERVE_GPU draft $DRAFT"
GPU=$SERVE_GPU ROW=$ROW DRAFT=$DRAFT SELECTOR=$ROW_SELECTOR TARGET=$TARGET setsid bash "$REPO/eval/online/serve_online.sh" > "$OUT/logs/server.log" 2>&1 &
pids+=($!)
for _ in $(seq 1 600); do curl -fsS "$URL/health" >/dev/null 2>&1 && break; kill -0 "${pids[-1]}" 2>/dev/null || { log "server exited"; exit 6; }; sleep 2; done
curl -fsS "$URL/health" >/dev/null || { log "server not up"; exit 6; }
log "server up; stream starts"
pin "${DRIVER_CPUS:-}" "$PY" "$REPO/eval/online/stream_driver.py" --stream "$STREAM" --served "$OUT/served.jsonl" \
  --port "$PORT" --limit "$LIMIT" > "$OUT/logs/driver.log" 2>&1
log "stream done rc=$?"
if [ "$ONLINE" = 1 ]; then   # the trainer stops when the stream is over
  for _ in $(seq 1 1800); do kill -0 "${pids[0]}" 2>/dev/null || break; sleep 2; done
  log "trainer finished"
fi
