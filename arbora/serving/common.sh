# Shared paths and helpers for the serving scripts (sourced, not executed).
#
# Environment variables (all optional):
#   ARBORA_BUILD          build root holding serving/<stack>/sglang (default: <repo>/build)
#   ARBORA_ENVS           Python environments created by arbora/setup.sh (default: <repo>/envs)
#   ARBORA_MODELS         local directory with the released checkpoints of this paper (default: <repo>/models)
#   PYTHON_AURORA, PYTHON_SGLANG_MAIN, PYTHON_SGLANG_GLM   override the interpreter of one environment
#   CUDA_DRIVER_LIB_DIR   a directory holding only the CUDA driver libraries; when set it becomes LD_LIBRARY_PATH and
#                         TRITON_LIBCUDA_PATH (needed on hosts where libcuda.so is outside the default search path)
#   BENCH_CPUS            CPU list (taskset -c) for the server and the client; unset = no pinning

SERVING_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SERVING_DIR/../.." && pwd)
ARBORA_BUILD=${ARBORA_BUILD:-$REPO_ROOT/build}
ARBORA_ENVS=${ARBORA_ENVS:-$REPO_ROOT/envs}
ARBORA_MODELS=${ARBORA_MODELS:-$REPO_ROOT/models}
PYTHON_AURORA=${PYTHON_AURORA:-$ARBORA_ENVS/aurora/bin/python}
PYTHON_SGLANG_MAIN=${PYTHON_SGLANG_MAIN:-$ARBORA_ENVS/sglang-main/bin/python}
PYTHON_SGLANG_GLM=${PYTHON_SGLANG_GLM:-$ARBORA_ENVS/sglang-glm/bin/python}

if [[ -n "${CUDA_DRIVER_LIB_DIR:-}" ]]; then
  export LD_LIBRARY_PATH=$CUDA_DRIVER_LIB_DIR TRITON_LIBCUDA_PATH=$CUDA_DRIVER_LIB_DIR
fi

# As in the paper's runs: set for every process
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

# Command prefix that pins a process to BENCH_CPUS: "${PIN[@]}" cmd ...
PIN=()
if [[ -n "${BENCH_CPUS:-}" ]] && command -v taskset >/dev/null; then PIN=(taskset -c "$BENCH_CPUS"); fi

python_of() {   # <env name> -> interpreter path
  case $1 in
    aurora) echo "$PYTHON_AURORA" ;;
    sglang-main) echo "$PYTHON_SGLANG_MAIN" ;;
    sglang-glm) echo "$PYTHON_SGLANG_GLM" ;;
    *) echo "unknown environment $1" >&2; return 2 ;;
  esac
}

wait_healthy() {   # <url> <server pid> <timeout s>
  local url=$1 pid=$2 timeout=$3 t=0
  while (( t < timeout )); do
    curl -fsS "$url/health" >/dev/null 2>&1 && return 0
    kill -0 "$pid" 2>/dev/null || { echo "server exited during startup" >&2; return 6; }
    sleep 2; t=$((t + 2))
  done
  echo "server not healthy after ${timeout}s" >&2; return 6
}

stop_server() {   # <pid file>: stop the server's process group (started with setsid) and wait for it to exit
  local pf=$1 pid
  [[ -s $pf ]] || return 0
  pid=$(cat "$pf")
  kill -TERM -- -"$pid" 2>/dev/null || true
  for _ in $(seq 1 120); do
    ps -o stat= --sid "$pid" 2>/dev/null | grep -qv '^Z' || break
    sleep 1
  done
  kill -KILL -- -"$pid" 2>/dev/null || true
  rm -f "$pf"
}
