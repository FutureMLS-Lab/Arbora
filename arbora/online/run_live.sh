#!/usr/bin/env bash
# Live online learning on Qwen3-8B (docs/details.md, section 5): the trainer (online_trainer.py, live mode) writes its start
# snapshot v0; one SGLang server (serving/serve.sh with ONLINE=1, the stack with the in-place reload) serves from v0; the
# stream driver sends the request stream one request at a time and appends every completed request to served.jsonl,
# which the trainer reads; every SYNC_SEC seconds the trainer writes a snapshot and the server loads it in place.
#
#   GPU=0 TRAIN_GPUS=1,2 MODE=arbora|dflash2 OUT=<dir> STREAM=<stream.jsonl> TARGET=<Qwen3-8B dir> SELECTOR=<safetensors>
#   (arbora: EXPERTS=<experts-path-scorer dir> PATH_SCORER=<safetensors>; dflash2: DRAFTER=<dir>)
#   [LIMIT=20000] [SYNC_SEC=120] [TRAIN_ARGS="..."] arbora/online/run_live.sh
#
# The paper's groups: dflash2 TRAIN_ARGS="--lr-draft <1e-5, 3e-5 or 1e-4> --lr-sel 1e-4"; arbora, path scorer only
# "--new-experts 0 --lr-sel 1e-4"; arbora, new expert only "--train-scorer 0 --lr-draft 1e-3"; arbora, new expert
# and path scorer "--lr-draft 1e-3 --lr-sel 1e-4"; all with "--seqs 4 --max-uses 3 --score 0". Logs and results in
# OUT: served.jsonl (the server's counters per request), snap/ (every --save-every-th snapshot),
# logs/{run,trainer,server,driver}.log. Environment as serve.sh (ARBORA_ENVS,
# ARBORA_BUILD, CUDA_DRIVER_LIB_DIR) and run_sim.sh (AURORA_SRC, PYTHON_AURORA).
set -uo pipefail
[[ ${1:-} == -h || ${1:-} == --help ]] && { sed -n '2,/^set /{/^#/p}' "$0"; exit 0; }
: "${GPU:?set GPU}" "${TRAIN_GPUS:?set TRAIN_GPUS}" "${MODE:?set MODE}" "${OUT:?set OUT}" "${STREAM:?set STREAM}"
: "${TARGET:?set TARGET}" "${SELECTOR:?set SELECTOR}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
if [[ $MODE == arbora ]]; then MODEL=(--experts "${EXPERTS:?set EXPERTS}" --path-scorer "${PATH_SCORER:?set PATH_SCORER}"); ROW=arbora
else MODEL=(--drafter "${DRAFTER:?set DRAFTER}"); ROW=dflash2; fi
PORT=$((31000 + GPU)); URL=http://127.0.0.1:$PORT; SYNC=${SYNC_DIR:-/dev/shm/arbora-online/$(basename "$OUT")}
mkdir -p "$OUT/logs"; touch "$OUT/served.jsonl"
log() { echo "[$(date '+%m/%d %H:%M:%S')] $*" | tee -a "$OUT/logs/run.log"; }
pids=()
cleanup() { for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; done; }
trap cleanup EXIT

N=$(echo "$TRAIN_GPUS" | tr ',' '\n' | wc -l)
# shellcheck disable=SC2086
env PYTHONPATH="${AURORA_SRC:-$REPO}" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$TRAIN_GPUS \
  setsid "$PY" -m torch.distributed.run --nproc-per-node "$N" --master-port $((29800 + GPU)) "$HERE/online_trainer.py" \
  --mode "$MODE" --tree "${AURORA_SRC:-$REPO}" --target "$TARGET" "${MODEL[@]}" --selector "$SELECTOR" \
  --stream "$OUT/served.jsonl" --out "$OUT" --sync-dir "$SYNC" --reload-url "$URL/update_weights_from_disk" \
  --sync-sec "${SYNC_SEC:-120}" ${TRAIN_ARGS:-} > "$OUT/logs/trainer.log" 2>&1 &
pids+=($!)
for _ in $(seq 1 900); do [[ -e $SYNC/v0/READY ]] && break; kill -0 "${pids[0]}" 2>/dev/null || { log "trainer died"; exit 5; }; sleep 2; done
[[ -e $SYNC/v0/READY ]] || { log "no start snapshot"; exit 5; }

log "mode $MODE, row $ROW, server GPU $GPU, trainer GPUs $TRAIN_GPUS, start $SYNC/v0"
ONLINE=1 GPUS=$GPU PORT=$PORT TARGET_MODEL=$TARGET DRAFT=$SYNC/v0 setsid bash "$REPO/arbora/serving/serve.sh" qwen3-8b "$ROW" \
  > "$OUT/logs/server.log" 2>&1 &
pids+=($!)
for _ in $(seq 1 900); do curl -fsS "$URL/health" >/dev/null 2>&1 && break; kill -0 "${pids[-1]}" 2>/dev/null || { log "server died"; exit 6; }; sleep 2; done
curl -fsS "$URL/health" >/dev/null || { log "server not up"; exit 6; }
log "server up; the stream starts"
"$PY" "$HERE/stream_driver.py" --stream "$STREAM" --served "$OUT/served.jsonl" --port "$PORT" --limit "${LIMIT:-20000}" \
  > "$OUT/logs/driver.log" 2>&1
log "stream done rc=$?"
for _ in $(seq 1 3600); do kill -0 "${pids[0]}" 2>/dev/null || break; sleep 2; done   # the trainer stops when all is used
log "trainer finished"
