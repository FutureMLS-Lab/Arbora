#!/usr/bin/env bash
# Online learning replayed without the server (online_trainer.py --sim-chunk): the stream arrives CHUNK requests at a time, the
# trainer trains on what has arrived, a snapshot after each chunk. The paper picks the learning rates with these runs.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: GPUS=0 MODE=arbora|dflash2 OUT=<dir> STREAM=<stream.jsonl> TARGET=<dir> SELECTOR=<safetensors>
       (arbora: EXPERTS=<dir> PATH_SCORER=<safetensors>; dflash2: DRAFTER=<dir>) [LIMIT=0] [CHUNK=500] [EXTRA="..."] run_sim.sh
Environment: AURORA_SRC (default training/aurora), PYTHON_AURORA (default envs/aurora/bin/python). Results: <OUT>/prequential.r*.jsonl,
<OUT>/evals.jsonl, read by sim_curves.py.
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
: "${GPUS:?set GPUS}" "${MODE:?set MODE}" "${OUT:?set OUT}" "${STREAM:?set STREAM}" "${TARGET:?set TARGET}" "${SELECTOR:?set SELECTOR}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
TREE=${AURORA_SRC:-$REPO/training/aurora}
if [ "$MODE" = arbora ]; then MODEL=(--experts "${EXPERTS:?set EXPERTS}" --path-scorer "${PATH_SCORER:?set PATH_SCORER}")
else MODEL=(--drafter "${DRAFTER:?set DRAFTER}"); fi
export PYTHONPATH="$TREE" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$(echo "$GPUS" | tr ',' '\n' | wc -l); PORT=$((29700 + ${GPUS%%,*}))
mkdir -p "$OUT"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS "$PY" -m torch.distributed.run --nproc-per-node "$N" --master-port "$PORT" "$HERE/online_trainer.py" \
  --mode "$MODE" --tree "$TREE" --target "$TARGET" "${MODEL[@]}" --selector "$SELECTOR" --stream "$STREAM" --out "$OUT" \
  --sim-chunk "${CHUNK:-500}" --limit "${LIMIT:-0}" ${EXTRA:-} 2>&1 | tee "$OUT/train.log"
