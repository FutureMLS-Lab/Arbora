#!/usr/bin/env bash
# One-command environment setup.
#
#   ./setup.sh            create every environment and build every serving stack
#   ./setup.sh cpu        only the small CPU environment (offline analyses and tests)
#   ./setup.sh aurora sglang-main      only the named environments (then the serving stacks they need)
#
# Environments (Python 3.12; exact versions from requirements.txt for cpu, requirements/<name>.txt for the others) are
# created under ${ARBORA_ENVS:-envs}:
#   cpu           numpy / scikit-learn for the offline tree analyses and the unit tests
#   aurora        Qwen3-8B: Aurora/TorchSpec training, online learning, drafter dumps, SGLang 0.5.12.post1 serving;
#                 path-scorer training of Qwen3-8B and of the targets with a released DFlash2 drafter
#   sglang-main   SGLang main f5866545: Qwen3.8-27B, Qwen3.6-35B-A3B, Muse-Glimmer-30B, Gemma-4-31B-it and the released
#                 Qwen3.8-27B and Qwen3-8B drafters
#   sglang-glm    SGLang main 03aba9e: GLM-5.3-Flash, MiniMax-M3.1-Flash, n-gram reference
#   speculators   speculators 0a1b3e0a trainer (Qwen3.8-27B drafter and path scorer; Arbora experts of Qwen3.8-27B,
#                 GLM-5.3-Flash and MiniMax-M3.1-Flash)
#   vllm          vLLM 0.25.1: Qwen3.8-27B hidden states for the speculators trainer, response generation
#   vllm-nightly  vLLM nightly (commit b8c04dd3b455): GLM-5.3-Flash and MiniMax-M3.1-Flash hidden states for the trainer
# Serving stacks (patched SGLang packages) are built under ${ARBORA_BUILD:-build}/serving by serving/build_serving.py,
# run with the python of the first of aurora, sglang-main, sglang-glm set up here. By hand it needs a Python >= 3.11 with
# pip, e.g. envs/aurora/bin/python serving/build_serving.py <stack>.
# Requirements: Linux x86_64; network access to pypi.org, download.pytorch.org, github.com and wheels.vllm.ai; git and
# patch on PATH (checked before anything is installed: git for sglang-main, sglang-glm, speculators, vllm; patch for
# aurora, sglang-main, sglang-glm, speculators). uv is used if it is on PATH; otherwise it is installed into
# ${ARBORA_ENVS:-envs}/.bootstrap with PYTHON (default python3.12), which also names the Python of the environments.
# GPU environments need an NVIDIA driver for CUDA 13 (aurora, sglang-*), CUDA 12.8 (speculators, vllm) or
# CUDA 13.2 (vllm-nightly). The Qwen3-8B and Qwen3.8-27B serving rows with Arbora experts compile .cu files for H100
# (sm_90a) when the server starts (tvm_ffi.cpp.load): they need a CUDA toolkit on the host (nvcc found through CUDA_HOME,
# PATH or /usr/local/cuda; the kernels also include /usr/local/cuda/include) and ninja on PATH (pinned in the
# environments; the serving scripts put the environment's bin directory on PATH).
set -euo pipefail
for a in "$@"; do case "$a" in -h|--help) sed -n '2,/^set /{/^#/p}' "$0"; exit 0;; esac; done
cd "$(dirname "$0")"
ROOT=$(pwd)
ENVS=${ARBORA_ENVS:-$ROOT/envs}
export ARBORA_BUILD=${ARBORA_BUILD:-$ROOT/build}
PY=${PYTHON:-python3.12}
SGLANG_GIT=https://github.com/sgl-project/sglang.git
SPEC_GIT=https://github.com/vllm-project/speculators.git
SPEC_SHA=0a1b3e0a15d67d551041933529c2c41032f5b28d
TORCH_CU130=https://download.pytorch.org/whl/cu130
TORCH_CU128=https://download.pytorch.org/whl/cu128
TORCH_CU132=https://download.pytorch.org/whl/cu132
TORCH_CPU=https://download.pytorch.org/whl/cpu
VLLM_WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.25.1/vllm-0.25.1%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl
VLLM_NIGHTLY_INDEX=https://wheels.vllm.ai/b8c04dd3b455affd8d91f0ab436b815491c9af38
VLLM_NIGHTLY=0.33.0rc1.dev454+gb8c04dd3b

ALL=(cpu aurora sglang-main sglang-glm speculators vllm vllm-nightly)
TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=("${ALL[@]}")

# every name and the tools the named environments need are checked before anything is installed
need() { command -v "$1" >/dev/null || { echo "setup.sh: $1 is not on PATH; $2 needs it" >&2; exit 2; }; }
for t in "${TARGETS[@]}"; do
  case "$t" in
    cpu|vllm-nightly) ;;
    aurora) need patch "$t" ;;
    sglang-main|sglang-glm|speculators) need git "$t"; need patch "$t" ;;
    vllm) need git "$t" ;;
    *) echo "unknown environment $t (choose from: ${ALL[*]})" >&2; exit 2 ;;
  esac
done

mkdir -p "$ENVS"
if ! command -v uv >/dev/null; then
  "$PY" -m venv "$ENVS/.bootstrap"
  "$ENVS/.bootstrap/bin/pip" install -q uv==0.12.20
  UV="$ENVS/.bootstrap/bin/uv"
else
  UV=uv
fi

venv() { "$UV" venv -q --seed --python "$PY" "$ENVS/$1" >&2 || return 1; echo "$ENVS/$1/bin/python"; }
pin() {  # pin <python> <requirements> <torch index>
  "$UV" pip install -q --python "$1" --no-deps --index-strategy unsafe-best-match \
    --extra-index-url "$3" -r "$2"
}

for t in "${TARGETS[@]}"; do
  echo "== $t"
  case "$t" in
    cpu)
      p=$(venv cpu); "$UV" pip install -q --python "$p" -r requirements.txt ;;
    aurora)
      p=$(venv aurora); pin "$p" requirements/aurora.txt "$TORCH_CU130"
      "$UV" pip install -q --python "$p" --no-deps "sglang==0.5.12.post1" ;;
    sglang-main)
      p=$(venv sglang-main); pin "$p" requirements/sglang-main.txt "$TORCH_CU130"
      SGLANG_BUILD_RUST_EXTS=none "$UV" pip install -q --python "$p" --no-deps \
        "sglang @ git+$SGLANG_GIT@f5866545186f27a8a01c1a083e8c32809b5506f3#subdirectory=python" ;;
    sglang-glm)
      p=$(venv sglang-glm); pin "$p" requirements/sglang-glm.txt "$TORCH_CU130"
      SGLANG_BUILD_RUST_EXTS=none "$UV" pip install -q --python "$p" --no-deps \
        "sglang @ git+$SGLANG_GIT@03aba9e6479788470750b884333f20cc270e06f6#subdirectory=python" ;;
    speculators)
      p=$(venv speculators); pin "$p" requirements/speculators.txt "$TORCH_CU128"
      "$UV" pip install -q --python "$p" --no-deps \
        "hs_connectors @ git+$SPEC_GIT@$SPEC_SHA#subdirectory=hs_connectors" "speculators @ git+$SPEC_GIT@$SPEC_SHA"
      bash training/scripts/build_speculators.sh all ;;
    vllm)
      p=$(venv vllm); pin "$p" requirements/vllm.txt "$TORCH_CU128"
      "$UV" pip install -q --python "$p" --no-deps "$VLLM_WHEEL" "speculators @ git+$SPEC_GIT@$SPEC_SHA" ;;
    vllm-nightly)
      p=$(venv vllm-nightly)
      "$UV" pip install -q --python "$p" --no-deps --index-strategy unsafe-best-match \
        --extra-index-url "$TORCH_CU132" --extra-index-url "$TORCH_CPU" -r requirements/vllm-nightly.txt
      "$UV" pip install -q --python "$p" --no-deps --extra-index-url "$VLLM_NIGHTLY_INDEX" "vllm==$VLLM_NIGHTLY" ;;
    *) echo "unknown environment $t (choose from: ${ALL[*]})" >&2; exit 2 ;;
  esac
done

# serving stacks for the SGLang environments that were set up, built with the python (3.12, with pip) of the first of them
STACKS=(); BUILD_PY=""
for t in "${TARGETS[@]}"; do
  case "$t" in
    aurora) STACKS+=(qwen3-8b qwen3-8b-samp qwen3-8b-online train-target) ;;
    sglang-main) STACKS+=(d2-chain d2-chain-samp d2-tree d2-tree-samp d2-arbora-experts d2-arbora-experts-samp
                          d2-arbora-experts-nsweep d2-tree-swa d2-gemma d2-gemma-tree) ;;
    sglang-glm) STACKS+=(glm glm-samp minimax minimax-samp ngram) ;;
    *) continue ;;
  esac
  [ -n "$BUILD_PY" ] || BUILD_PY=$ENVS/$t/bin/python
done
if [ ${#STACKS[@]} -gt 0 ]; then
  "$BUILD_PY" serving/build_serving.py "${STACKS[@]}"
fi
echo "done: environments in $ENVS, serving stacks in $ARBORA_BUILD/serving"
