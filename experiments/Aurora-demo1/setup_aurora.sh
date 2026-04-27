#!/bin/bash
# Phase 0a-c: clone togethercomputer/aurora + forked SGLang + Aurora's sglang patch,
# build conda env "aurora" with Python 3.12.
#
# Mirrors Aurora's tools/build_conda.sh (canonical setup) but uses conda (not micromamba)
# since hmt03 has miniconda installed.
#
# Run on a node with internet (login or gpuh2001).
# Idempotent: rerun safely; recreates env if Python version mismatches.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
VENDOR_DIR="$EXP_DIR/vendor/aurora"
ENV_NAME="aurora"
PY_VER="3.12"
SGLANG_FOLDER_NAME="_sglang"
SGLANG_DIR="$VENDOR_DIR/$SGLANG_FOLDER_NAME"
SGLANG_COMMIT="0f2df9370a1de1b4fb11b071d39ab3ce2287a350"   # pinned by Aurora's build_conda.sh
SGLANG_VERSION="v0.5.8.post1"                                # patch path uses this
# Aurora vendor commit pin (so re-clones across machines reproduce the same
# trainer / loop / checkpoint behavior). Update here when intentionally bumping.
AURORA_COMMIT="${AURORA_COMMIT:-cd7d0dec0bd8abfc6db271c41127d86612119c8a}"

cd "$REPO_ROOT"

# --- 1. Clone Aurora source ---
if [[ ! -d "$VENDOR_DIR/.git" ]]; then
    echo "Cloning togethercomputer/aurora into $VENDOR_DIR ..."
    rm -rf "$VENDOR_DIR"
    git clone https://github.com/togethercomputer/aurora.git "$VENDOR_DIR"
else
    echo "Aurora source already at $VENDOR_DIR; fetching"
    git -C "$VENDOR_DIR" fetch origin || echo "WARN: fetch failed, using current HEAD"
fi
echo "Pinning Aurora to commit $AURORA_COMMIT"
git -C "$VENDOR_DIR" checkout "$AURORA_COMMIT"
git -C "$VENDOR_DIR" reset --hard HEAD
ACTUAL_AURORA_COMMIT=$(git -C "$VENDOR_DIR" rev-parse HEAD)
[[ "$ACTUAL_AURORA_COMMIT" == "$AURORA_COMMIT" ]] \
    || { echo "FATAL: Aurora HEAD ($ACTUAL_AURORA_COMMIT) != pinned ($AURORA_COMMIT)"; exit 1; }
echo "Aurora HEAD: $AURORA_COMMIT"

# --- 2. Activate conda; recreate env if Python version is wrong ---
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"

NEED_RECREATE=0
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    EXISTING_PY=$(conda run -n "$ENV_NAME" python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>/dev/null || echo "?")
    if [[ "$EXISTING_PY" != "$PY_VER" ]]; then
        echo "Existing env $ENV_NAME has Python $EXISTING_PY (need $PY_VER); will recreate"
        NEED_RECREATE=1
    else
        echo "Env $ENV_NAME exists with Python $PY_VER; reusing"
    fi
fi

if [[ "$NEED_RECREATE" == "1" ]]; then
    conda env remove -n "$ENV_NAME" -y
fi

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Creating conda env: $ENV_NAME (python=$PY_VER + uv)"
    conda create -n "$ENV_NAME" -c conda-forge "python=$PY_VER" uv -y
fi

conda activate "$ENV_NAME"

# --- 3. Clone forked SGLang at the pinned commit ---
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com

if [[ ! -d "$SGLANG_DIR/.git" ]]; then
    echo "Cloning sgl-project/sglang into $SGLANG_DIR ..."
    git clone https://github.com/sgl-project/sglang.git "$SGLANG_DIR"
fi

cd "$SGLANG_DIR"
echo "Pinning sglang to commit $SGLANG_COMMIT"
git fetch origin || echo "WARN: sglang fetch failed; using local objects"
git checkout "$SGLANG_COMMIT"
git reset --hard HEAD

# --- 4. pip install (sglang first, then aurora) ---
cd "$VENDOR_DIR"
pip install --upgrade pip

echo "Installing _sglang/python[all] (forked, patched build) ..."
pip install -e "$SGLANG_FOLDER_NAME/python[all]"

echo "Installing aurora (with [dev] extras) ..."
pip install -e ".[dev]"

# --- 5. Apply Aurora's sglang patch (mooncake / aux hidden states / training callback hooks) ---
PATCH_PATH="$VENDOR_DIR/patches/sglang/$SGLANG_VERSION/sglang.patch"
if [[ -f "$PATCH_PATH" ]]; then
    echo "Applying $PATCH_PATH ..."
    cd "$SGLANG_DIR"
    if git apply --check "$PATCH_PATH" 2>/dev/null; then
        git apply "$PATCH_PATH"
        echo "Patch applied"
    else
        if git apply --reverse --check "$PATCH_PATH" 2>/dev/null; then
            echo "Patch already applied; skipping"
        else
            echo "WARN: patch neither applies cleanly nor is already applied; manual inspection needed:"
            echo "  $PATCH_PATH"
        fi
    fi
else
    echo "WARN: expected patch file missing at $PATCH_PATH; sglang training hooks may be unavailable"
fi

# --- 6. Pre-warm HF cache for Qwen3-4B (so gpuh2002 can read offline later) ---
cd "$REPO_ROOT"
QWEN_CACHE_DIR="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B"
if [[ -d "$QWEN_CACHE_DIR/snapshots" ]] && [[ -n "$(find "$QWEN_CACHE_DIR/snapshots" -name '*.safetensors' -size +100M 2>/dev/null)" ]]; then
    QWEN_CACHE_SIZE=$(du -sh "$QWEN_CACHE_DIR" 2>/dev/null | cut -f1)
    echo "Qwen3-4B already cached at $QWEN_CACHE_DIR ($QWEN_CACHE_SIZE); skipping prefetch."
else
    echo "Pre-warming Qwen3-4B HF cache (using hf_transfer for parallel chunks)..."
    HF_HUB_ENABLE_HF_TRANSFER=1 python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B', dtype='bfloat16')
" || echo "WARN: HF prefetch failed; verify network or rerun on a networked node"
fi

# --- 7. Sanity: required example files exist ---
WITH_DRAFT_DIR="$VENDOR_DIR/examples/qwen3-4b-external-with-draft"
for f in run.sh config.yaml draft_config.json; do
    [[ -f "$WITH_DRAFT_DIR/$f" ]] || { echo "FATAL: $WITH_DRAFT_DIR/$f missing"; exit 1; }
done

echo
echo "=============================================="
echo "Aurora setup complete"
echo "  vendor:      $VENDOR_DIR ($AURORA_COMMIT)"
echo "  forked sgl:  $SGLANG_DIR ($SGLANG_COMMIT)"
echo "  env:         $ENV_NAME (python=$PY_VER)"
echo "  example:     $WITH_DRAFT_DIR"
echo "Next: bash $EXP_DIR/preflight.sh"
echo "=============================================="
