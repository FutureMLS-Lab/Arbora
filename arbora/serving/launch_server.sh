#!/usr/bin/env bash
# Start the SGLang server of one (model, method) pair with the paper's flags and switches (methods.sh), wait until it
# is healthy, and leave it running in the background (its process group id is written to the pid file).
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$SERVING_DIR/methods.sh"

usage() {
  cat <<'EOF'
usage: launch_server.sh MODEL METHOD [options]
  MODEL   qwen3-8b | qwen3.8-27b | glm-5.3-flash | minimax-m3.1-flash | qwen3.6-35b-a3b | muse-glimmer-30b
          | gemma-4-31b-it | qwen3.8-27b-released | qwen3-8b-released | qwen3-8b-upstream | qwen3.8-27b-upstream
  METHOD  target | dflash2 | ddtree | arbora-no-experts | arbora-no-scorer | arbora | ngram
options:
  --port P                 server port (default 31000)
  --tokens-per-step N      tokens verified per step (default 16; Qwen3.8-27B: selects the sweep configuration)
  --experts LIST           expert subset for the methods with Arbora experts, e.g. 3,7 (default: all eight)
  --max-concurrency C      largest request concurrency (Qwen3-8B CUDA-graph range max(C, 8); default 1)
  --max-running K          Qwen3.8-27B --max-running-requests / CUDA-graph range (default 16)
  --temperature T          target sampling at temperature T on the server (ARBORA_SAMPLE_TEMP, *-samp stack)
  --seed S                 seed of the target sampling (ARBORA_SAMPLE_SEED, default 0)
  --plain-chain            qwen3-8b dflash2: the drafter's most probable token per position as one chain
  --trace-dir DIR          Qwen3-8B: directory for the server's acceptance trace (acceptance.jsonl); must not
                           already contain one
  --no-metrics             do not pass --enable-metrics (profiling runs)
  --log FILE               server log (default: server-<model>-<method>.log in the current directory)
  --pid-file FILE          where the server's process group id is written (default: <log>.pid)
  --print                  print the environment and command, do not start
GPUs: set CUDA_VISIBLE_DEVICES (1 GPU for Qwen3-8B, 2 for the ~30B targets, 8 for GLM-5.3-Flash and MiniMax-M3.1-Flash).
Stop the server with: source arbora/serving/common.sh; stop_server <pid file>   (from the repository root)
EOF
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
MODEL=$1 METHOD=$2; shift 2
PORT=31000 TRACE_DIR="" METRICS=1 LOG="" PID_FILE="" PRINT=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --port) PORT=$2; shift 2 ;;
    --tokens-per-step) export TOKENS_PER_STEP=$2; shift 2 ;;
    --experts) export EXPERTS=$2; shift 2 ;;
    --max-concurrency) export MAX_CONCURRENCY=$2; shift 2 ;;
    --max-running) export MAX_RUNNING=$2; shift 2 ;;
    --temperature) export SAMPLE_TEMP=$2; shift 2 ;;
    --seed) export SAMPLE_SEED=$2; shift 2 ;;
    --plain-chain) export PLAIN_CHAIN=1; shift ;;
    --trace-dir) TRACE_DIR=$2; shift 2 ;;
    --no-metrics) METRICS=0; shift ;;
    --log) LOG=$2; shift 2 ;;
    --pid-file) PID_FILE=$2; shift 2 ;;
    --print) PRINT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done

configure_method "$MODEL" "$METHOD"
PY=$(python_of "$PYENV")
SITE=$ARBORA_BUILD/serving/$STACK
LOG=${LOG:-$PWD/server-$MODEL-$METHOD.log}
PID_FILE=${PID_FILE:-$LOG.pid}
URL=http://127.0.0.1:$PORT
CMD=("$PY" -m sglang.launch_server --model-path "$TARGET_PATH" --host 127.0.0.1 --port "$PORT" --tp-size "$TP"
     "${SERVER_ARGS[@]}")
(( METRICS )) && CMD+=(--enable-metrics)
# the Qwen rows with Arbora experts compile .cu files at start (tvm_ffi.cpp.load): ninja comes from the environment's bin directory,
# nvcc from CUDA_HOME (or CUDA_PATH), else PATH, else /usr/local/cuda
ENVV=(PYTHONPATH="$SITE" PATH="$(dirname "$PY"):$PATH" "${METHOD_ENV[@]}")
[[ -n $TRACE_DIR ]] && ENVV+=(SGLANG_DFLASH_BENCH_TRACE_DIR="$TRACE_DIR")

if (( PRINT )); then
  printf '%q ' env "${ENVV[@]}" "${CMD[@]}"; echo
  exit 0
fi
[[ -f $SITE/sglang/__init__.py ]] || { echo "stack not built: $SITE (run the serving build script first)" >&2; exit 3; }
[[ -x $PY ]] || { echo "python environment missing: $PY" >&2; exit 3; }
[[ -n $TRACE_DIR ]] && mkdir -p "$TRACE_DIR"
mkdir -p "$(dirname "$LOG")"
{ echo "# stack $STACK, env $PYENV, tp $TP"; printf '%q ' env "${ENVV[@]}" "${CMD[@]}"; echo; } > "$LOG"
env "${ENVV[@]}" setsid "${PIN[@]}" "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
SP=$!
echo "$SP" > "$PID_FILE"
if ! wait_healthy "$URL" "$SP" "$HEALTH_TIMEOUT"; then
  stop_server "$PID_FILE"; echo "see $LOG" >&2; exit 6
fi
echo "$URL"
