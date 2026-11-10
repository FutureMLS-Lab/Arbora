#!/usr/bin/env bash
# Path-scorer dump of a target with its released DFlash2 drafter on SGLang (one server, up to CONC requests per batch,
# eager, overlap scheduler off, the DFlash2 chain with 16 positions per step). hook/batched_dump.py writes one request
# file per prompt: evaluation prompts into <dump>/eval (hid fp16, lattice scores), training prompts into <dump>/train
# (hid int8, one scale per 128 elements), in chunks of 1,000 rows. A rerun sends only the prompts without a file (also
# a request the hook did not write because its anchors did not match its output). Size per output token: about 15 x H
# bytes for a training request and 30 x H + 60 x K x K bytes for an evaluation request (H the drafter's hidden width,
# K the candidates per position); 90-260 GB for 20,000 training prompts of 128 tokens.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: dump_batched.sh <target> <evaluation prompts.jsonl> <training prompts.jsonl> <n training rows> <dump dir>

<target>  settings (stack, python env, TP, memory fraction, CONC, server flags, default TARGET and DRAFT):
  glm-5.3-flash       glm, sglang-glm, TP8, 0.85, 64, --context-length 16384 --speculative-draft-attention-backend fa3;
                      zai-org/GLM-5.3-Flash, incoai/GLM-5.3-Flash-DFlash2
  minimax-m3.1-flash  minimax, sglang-glm, TP8, 0.85, 64, --trust-remote-code --context-length 16384
                      --cuda-graph-backend-prefill breakable --disable-radix-cache
                      --speculative-draft-model-quantization unquant;
                      MiniMaxAI/MiniMax-M3.1-Flash, incoai/MiniMax-M3.1-Flash-DFlash2 (32 candidates per position)
  qwen3.6-35b-a3b     d2-tree, sglang-main, TP2, 0.85, 16, --dtype bfloat16 --disable-radix-cache;
                      Qwen/Qwen3.6-35B-A3B, incoai/Qwen3.6-35B-A3B-DFlash2
  muse-glimmer-30b    d2-tree-swa, sglang-main, TP2, 0.70, 32, --dtype bfloat16 (the server starts only with the radix
                      cache on); meta-models/Muse-Glimmer-30B, z-lab/Muse-Glimmer-30B-DFlash2
  gemma-4-31b-it      d2-gemma-tree, sglang-main, TP2, 0.80, 16 (32 does not fit the KV pool), --dtype bfloat16
                      --disable-radix-cache; google/gemma-4-31B-it, ${ARBORA_MODELS:-models}/gemma-4-31b-it-drafter
                      (the released RedHatAI drafter converted by export_d2_for_sglang.py, eval/serving/README.md)
Every server: --disable-cuda-graph --disable-overlap-schedule --watchdog-timeout 1800 --speculative-algorithm DFLASH
--speculative-num-draft-tokens 16; the client sends 128-token greedy requests (dump_client.py), CONC at a time.
env: TARGET, DRAFT (a local dir or HF id), STACK (default ${ARBORA_BUILD:-build}/serving/<stack>),
     PYTHON_SGLANG (default ${ARBORA_ENVS:-envs}/<env>/bin/python), GPUS (CUDA_VISIBLE_DEVICES, default 0-7 for TP8,
     0,1 for TP2), PORT (31000), CONC, MAX_NEW (128)
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 5 ] || { usage; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
NAME=$1; EVAL=$2; TR=$3; NT=$4; DUMP=$5
MODELS=${ARBORA_MODELS:-$REPO/models}
case $NAME in
  glm-5.3-flash)
    ST=glm; ENV=sglang-glm; TP=8; MEM=0.85; C=64; T0=zai-org/GLM-5.3-Flash; D0=incoai/GLM-5.3-Flash-DFlash2
    BASE_ARGS=(--context-length 16384); SPEC_X=(--speculative-draft-attention-backend fa3) ;;
  minimax-m3.1-flash)
    ST=minimax; ENV=sglang-glm; TP=8; MEM=0.85; C=64; T0=MiniMaxAI/MiniMax-M3.1-Flash; D0=incoai/MiniMax-M3.1-Flash-DFlash2
    BASE_ARGS=(--trust-remote-code --context-length 16384 --cuda-graph-backend-prefill breakable --disable-radix-cache)
    SPEC_X=(--speculative-draft-model-quantization unquant) ;;
  qwen3.6-35b-a3b)
    ST=d2-tree; ENV=sglang-main; TP=2; MEM=0.85; C=16; T0=Qwen/Qwen3.6-35B-A3B; D0=incoai/Qwen3.6-35B-A3B-DFlash2
    BASE_ARGS=(--dtype bfloat16 --disable-radix-cache); SPEC_X=() ;;
  muse-glimmer-30b)
    ST=d2-tree-swa; ENV=sglang-main; TP=2; MEM=0.70; C=32; T0=meta-models/Muse-Glimmer-30B; D0=z-lab/Muse-Glimmer-30B-DFlash2
    BASE_ARGS=(--dtype bfloat16); SPEC_X=() ;;
  gemma-4-31b-it)
    ST=d2-gemma-tree; ENV=sglang-main; TP=2; MEM=0.80; C=16; T0=google/gemma-4-31B-it; D0=$MODELS/gemma-4-31b-it-drafter
    BASE_ARGS=(--dtype bfloat16 --disable-radix-cache); SPEC_X=() ;;
  *) echo "unknown target $NAME" >&2; usage; exit 2 ;;
esac
STACK=${STACK:-${ARBORA_BUILD:-$REPO/build}/serving/$ST}
PY=${PYTHON_SGLANG:-${ARBORA_ENVS:-$REPO/envs}/$ENV/bin/python}
T=${TARGET:-$T0}; CK=${DRAFT:-$D0}
CONC=${CONC:-$C}; MAX_NEW=${MAX_NEW:-128}
if [ "$TP" = 8 ]; then G0=0,1,2,3,4,5,6,7; else G0=0,1; fi
export CUDA_VISIBLE_DEVICES=${GPUS:-$G0}
PORT=${PORT:-31000}; URL=http://127.0.0.1:$PORT
export PYTHONPATH="$STACK:$HERE/hook${PYTHONPATH:+:$PYTHONPATH}" SCORER_DUMP_DIR=$DUMP/raw SCORER_DUMP_KIND=batched
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p "$DUMP/raw" "$DUMP/eval" "$DUMP/train"

setsid "$PY" -m sglang.launch_server --model-path "$T" --tp-size "$TP" --mem-fraction-static "$MEM" --host 127.0.0.1 \
  --port "$PORT" "${BASE_ARGS[@]}" --max-running-requests "$CONC" --disable-cuda-graph --disable-overlap-schedule \
  --watchdog-timeout 1800 --speculative-algorithm DFLASH --speculative-draft-model-path "$CK" \
  --speculative-num-draft-tokens 16 "${SPEC_X[@]}" > "$DUMP/server.log" 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null || true' EXIT
for _ in $(seq 1 1800); do
  curl -fsS "$URL/health" >/dev/null 2>&1 && break
  kill -0 $SP 2>/dev/null || { log "server exited; see $DUMP/server.log"; exit 6; }
  sleep 2
done
curl -fsS "$URL/health" >/dev/null || { log "server not healthy"; exit 6; }

run() {  # <rows> <subdir> <prefix>
  "$PY" "$HERE/dump_client.py" --url "$URL" --tokenizer "$T" --rows "$1" --done-dir "$DUMP/$2" --prefix "$3" \
    --max-new "$MAX_NEW" --conc "$CONC"
  sleep 5
  find "$DUMP/raw" -maxdepth 1 -name "$3*.npz" -exec mv -t "$DUMP/$2" {} +
  log "$2: $(find "$DUMP/$2" -maxdepth 1 -name '*.npz' | wc -l) files"
}
run "$EVAL" eval eval_
for s in $(seq 0 1000 $((NT - 1))); do
  sed -n "$((s + 1)),$((s + 1000))p" "$TR" > "$DUMP/chunk.jsonl"
  run "$DUMP/chunk.jsonl" train train_
done
log "dump done; requests not written because their anchors did not match their output (a rerun sends them again):" \
  "$(grep -c SCORER-DUMP-SKIP "$DUMP/server.log" || true)"
