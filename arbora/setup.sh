#!/usr/bin/env bash
# One-command environment setup for the Arbora training and serving in this repository.
#
#   arbora/setup.sh                  every environment and every serving stack
#   arbora/setup.sh aurora vllm      only the named environments (then the serving stacks they need)
#
# Environments (Python 3.12, exact versions in arbora/requirements-<name>.txt) under ${ARBORA_ENVS:-envs}:
#   aurora       training of Qwen3-8B (target hidden states from SGLang 0.5.12.post1), online learning, the tests
#   vllm         training of Qwen3.8-27B and MiniMax-M3.1-Flash (target hidden states from vLLM nightly b8c04dd3b455)
#   sglang-main  serving of Qwen3-8B and Qwen3.8-27B with DFlash2 drafters (SGLang main f5866545)
#   sglang-glm   serving of MiniMax-M3.1-Flash and GLM-5.3-Flash (SGLang main 03aba9e)
# Serving stacks (patched SGLang packages, arbora/serving/patches) are built under ${ARBORA_BUILD:-build}/serving by
# arbora/serving/build_serving.py. Needs Linux x86_64, git and patch on PATH, network access to pypi.org,
# download.pytorch.org, github.com and wheels.vllm.ai, and an NVIDIA driver for CUDA 13 (13.2 for vllm). The serving rows
# with Arbora experts compile .cu files for H100 when the server starts: they need a CUDA toolkit on the host.
set -euo pipefail
for a in "$@"; do case "$a" in -h|--help) sed -n '2,/^set /{/^#/p}' "$0"; exit 0;; esac; done
cd "$(dirname "$0")/.."
ROOT=$(pwd)
ENVS=${ARBORA_ENVS:-$ROOT/envs}
export ARBORA_BUILD=${ARBORA_BUILD:-$ROOT/build}
PY=${PYTHON:-python3.12}
SGLANG_GIT=https://github.com/sgl-project/sglang.git
TORCH_CU130=https://download.pytorch.org/whl/cu130
TORCH_CU132=https://download.pytorch.org/whl/cu132
TORCH_CPU=https://download.pytorch.org/whl/cpu
VLLM_NIGHTLY_INDEX=https://wheels.vllm.ai/b8c04dd3b455affd8d91f0ab436b815491c9af38
VLLM_NIGHTLY=0.33.0rc1.dev454+gb8c04dd3b

ALL=(aurora vllm sglang-main sglang-glm)
TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=("${ALL[@]}")
for t in "${TARGETS[@]}"; do
  case "$t" in aurora|vllm|sglang-main|sglang-glm) ;; *) echo "unknown environment $t (choose from: ${ALL[*]})" >&2; exit 2 ;; esac
done
command -v git >/dev/null && command -v patch >/dev/null || { echo "setup.sh needs git and patch on PATH" >&2; exit 2; }

mkdir -p "$ENVS"
if ! command -v uv >/dev/null; then
  "$PY" -m venv "$ENVS/.bootstrap"; "$ENVS/.bootstrap/bin/pip" install -q uv==0.12.20; UV="$ENVS/.bootstrap/bin/uv"
else
  UV=uv
fi
venv() { "$UV" venv -q --seed --python "$PY" "$ENVS/$1" >&2 || return 1; echo "$ENVS/$1/bin/python"; }
pin() {  # pin <python> <requirements> <torch index> [more indexes]
  local p=$1 r=$2; shift 2
  local idx=(); for i in "$@"; do idx+=(--extra-index-url "$i"); done
  PIP_CONSTRAINT= "$UV" pip install -q --python "$p" --no-deps --index-strategy unsafe-best-match "${idx[@]}" -r "$r"
}

for t in "${TARGETS[@]}"; do
  echo "== $t"
  case "$t" in
    aurora)
      p=$(venv aurora); pin "$p" arbora/requirements-aurora.txt "$TORCH_CU130"
      PIP_CONSTRAINT= "$UV" pip install -q --python "$p" --no-deps "sglang==0.5.12.post1" ;;
    vllm)
      p=$(venv vllm); pin "$p" arbora/requirements-vllm.txt "$TORCH_CU132" "$TORCH_CPU"
      PIP_CONSTRAINT= "$UV" pip install -q --python "$p" --no-deps --extra-index-url "$VLLM_NIGHTLY_INDEX" "vllm==$VLLM_NIGHTLY" ;;
    sglang-main)
      p=$(venv sglang-main); pin "$p" arbora/requirements-sglang-main.txt "$TORCH_CU130"
      SGLANG_BUILD_RUST_EXTS=none "$UV" pip install -q --python "$p" --no-deps \
        "sglang @ git+$SGLANG_GIT@f5866545186f27a8a01c1a083e8c32809b5506f3#subdirectory=python" ;;
    sglang-glm)
      p=$(venv sglang-glm); pin "$p" arbora/requirements-sglang-glm.txt "$TORCH_CU130"
      SGLANG_BUILD_RUST_EXTS=none "$UV" pip install -q --python "$p" --no-deps \
        "sglang @ git+$SGLANG_GIT@03aba9e6479788470750b884333f20cc270e06f6#subdirectory=python" ;;
  esac
done

STACKS=(); BUILD_PY=""
for t in "${TARGETS[@]}"; do
  case "$t" in
    aurora) STACKS+=(train-target) ;;
    sglang-main) STACKS+=(d2-chain d2-tree d2-arbora-experts) ;;
    sglang-glm) STACKS+=(minimax glm) ;;
    *) continue ;;
  esac
  [ -n "$BUILD_PY" ] || BUILD_PY=$ENVS/$t/bin/python
done
[ ${#STACKS[@]} -eq 0 ] || "$BUILD_PY" arbora/serving/build_serving.py "${STACKS[@]}"
echo "done: environments in $ENVS, serving stacks in $ARBORA_BUILD/serving"
