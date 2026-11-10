#!/usr/bin/env bash
# Lattice dump of one DFlash2 drafter on SGLang (one request at a time; eager draft, overlap scheduler off;
# hook/lattice_dump.py). Every output position becomes one anchor and the output is the target's greedy output.
# Used for the Qwen3.8-27B offline evaluation (eval/offline) and, with SCORER_DUMP_HIDDEN=1, for path-scorer
# training / evaluation from cached inputs (train_cached.py).
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: dump_lattice.sh <target> <drafter dir> <prompts.jsonl> <out dir> [prefix]
  target        target model dir or HF id (e.g. Qwen/Qwen3.8-27B)
  drafter dir   DFlash2 drafter in the SGLang (z-lab) layout: config.json with dflash_config + model.safetensors
                (export_d2_for_sglang.py converts a speculators checkpoint)
  prompts.jsonl prompt file (JSONL: id, domain, conversations); the first user turn is sent, thinking on, greedy
  out dir       request files <prefix><id>.npz and trace.jsonl (prompt_id, domain per prompt)
  prefix        request id prefix: eval_ (default) or train_
env: PYTHON_SGLANG (default envs/sglang-main/bin/python), STACK (a patched SGLang stack dir put first on
     PYTHONPATH; default build/serving/d2-chain, which also loads Arbora expert checkpoints; STACK= uses the env's
     SGLang), TP (2), GPUS (CUDA_VISIBLE_DEVICES, 0,1), PORT (31000), MAX_NEW (128), MEM_FRACTION (0.85),
     SCORER_DUMP_HIDDEN (0; 1 adds hid / unary, needed by train_cached.py),
     SCORER_DUMP_MARGINAL (0; 1 adds cand_logit / lse),
     SCORER_DUMP_VARIANTS (empty; single:0,...,single:7 adds one pass per Arbora expert, cand_single<e> / sc_single<e>)
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -ge 4 ] && [ $# -le 5 ] || { usage; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
TARGET=$1; CK=$2; PROMPTS=$3; OUT=$4; PREFIX=${5:-eval_}
PY=${PYTHON_SGLANG:-${ARBORA_ENVS:-$REPO/envs}/sglang-main/bin/python}
PORT=${PORT:-31000}; URL=http://127.0.0.1:$PORT
BLK=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1] + '/config.json'))['dflash_config']['block_size'])" "$CK")
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export SCORER_DUMP_KIND=lattice SCORER_DUMP_DIR=$OUT/.raw SCORER_DUMP_HIDDEN=${SCORER_DUMP_HIDDEN:-0} SCORER_DUMP_MARGINAL=${SCORER_DUMP_MARGINAL:-0}
export SCORER_DUMP_VARIANTS=${SCORER_DUMP_VARIANTS:-}
STACK=${STACK-${ARBORA_BUILD:-$REPO/build}/serving/d2-chain}
export PYTHONPATH="${STACK:+$STACK:}$HERE/hook${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT" "$SCORER_DUMP_DIR"

setsid "$PY" -m sglang.launch_server --model-path "$TARGET" --tp-size "${TP:-2}" --dtype bfloat16 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$CK" --speculative-num-draft-tokens "$BLK" \
  --mem-fraction-static "${MEM_FRACTION:-0.85}" --enable-metrics --host 127.0.0.1 --port "$PORT" \
  --disable-cuda-graph --disable-overlap-schedule > "$OUT/server.log" 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do
  curl -fsS "$URL/health" >/dev/null 2>&1 && break
  kill -0 $SP 2>/dev/null || { echo "server exited; see $OUT/server.log"; exit 6; }
  sleep 10
done
curl -fsS "$URL/health" >/dev/null || { echo "server not healthy; see $OUT/server.log"; exit 6; }

# conc 1: the hook records batches of one request
"$PY" "$HERE/dump_client.py" --url "$URL" --tokenizer "$TARGET" --rows "$PROMPTS" --done-dir "$OUT" \
  --prefix "$PREFIX" --max-new "${MAX_NEW:-128}" --conc 1
sleep 5
find "$SCORER_DUMP_DIR" -maxdepth 1 -name "${PREFIX}*.npz" -exec mv -t "$OUT" {} +
echo "request files: $(find "$OUT" -maxdepth 1 -name "${PREFIX}*.npz" | wc -l) of $(grep -c . "$PROMPTS")"
