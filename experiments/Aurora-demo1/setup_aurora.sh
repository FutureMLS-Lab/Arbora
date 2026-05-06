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
    elif git apply --reverse --check "$PATCH_PATH" 2>/dev/null; then
        echo "Patch already applied; skipping"
    else
        # Phase 7 found a partial-apply state where new files (e.g. spec_training_info.py)
        # exist as UNTRACKED but file modifications were reset. `git apply --check` fails
        # because the patch tries to create files that already exist; `--reverse --check`
        # fails because the modifications aren't there to reverse. Auto-recover by
        # extracting new-file paths from the patch, removing matching untracked files,
        # and retrying. Real conflicts (e.g. local edits to patched files) still WARN.
        echo "Patch fails initial check; attempting auto-recover from partial-apply state..."
        new_files=$(grep '^+++ b/' "$PATCH_PATH" | sed 's|^+++ b/||')
        cleaned=0
        for nf in $new_files; do
            if [[ -f "$nf" ]] && ! git ls-files --error-unmatch "$nf" >/dev/null 2>&1; then
                # File exists AND is not tracked by git → leftover from a prior partial apply.
                # Safe to remove (the patch is about to re-create it identically).
                rm -f "$nf"
                cleaned=$((cleaned + 1))
            fi
        done
        if [[ $cleaned -gt 0 ]]; then
            echo "  removed $cleaned untracked file(s) left from partial apply; retrying..."
        fi
        if git apply --check "$PATCH_PATH" 2>/dev/null; then
            git apply "$PATCH_PATH"
            echo "Patch applied (after auto-recover)"
        elif git apply --reverse --check "$PATCH_PATH" 2>/dev/null; then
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

# --- 6.5 Phase 7: Pre-warm Llama-3.1-8B + create vendor example dir ---
# Phase 7 adds Llama-3.1-8B as a second target. Vendor doesn't ship a llama
# example, so we create one by copying qwen3-4b's + patching config.yaml +
# substituting draft_config.json. Idempotent: skips if already done.
LLAMA_CACHE_DIR="$HOME/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct"
if [[ -d "$LLAMA_CACHE_DIR/snapshots" ]] && [[ -n "$(find "$LLAMA_CACHE_DIR/snapshots" -name 'model-00004-of-00004.safetensors' -size +100M 2>/dev/null)" ]]; then
    LLAMA_CACHE_SIZE=$(du -sh "$LLAMA_CACHE_DIR" 2>/dev/null | cut -f1)
    echo "Llama-3.1-8B (unsloth mirror) already cached at $LLAMA_CACHE_DIR ($LLAMA_CACHE_SIZE); skipping prefetch."
else
    echo "Pre-warming Llama-3.1-8B unsloth mirror (single-worker mode for hf-mirror stability)..."
    HF_ENDPOINT=https://hf-mirror.com hf download unsloth/Meta-Llama-3.1-8B-Instruct --max-workers 1 \
        || echo "WARN: Llama prefetch failed; rerun manually before Phase 7 sbatch"
fi

LLAMA_EXAMPLE_DIR="$VENDOR_DIR/examples/llama3.1-8b-external-with-draft"
if [[ -d "$LLAMA_EXAMPLE_DIR" ]] && [[ -f "$LLAMA_EXAMPLE_DIR/draft_config.json" ]] \
        && grep -q 'unsloth/Meta-Llama-3.1-8B-Instruct' "$LLAMA_EXAMPLE_DIR/config.yaml" 2>/dev/null; then
    echo "Llama vendor example already patched at $LLAMA_EXAMPLE_DIR; skipping."
else
    echo "Creating Llama vendor example by copying qwen3-4b-external-with-draft + patching..."
    QWEN_EXAMPLE="$VENDOR_DIR/examples/qwen3-4b-external-with-draft"
    [[ -d "$QWEN_EXAMPLE" ]] || { echo "FATAL: $QWEN_EXAMPLE missing — vendor not initialized"; exit 1; }
    cp -r "$QWEN_EXAMPLE" "$LLAMA_EXAMPLE_DIR"
    # Patch config.yaml
    sed -i \
        -e 's|target_model_path: Qwen/Qwen3-4B|target_model_path: unsloth/Meta-Llama-3.1-8B-Instruct|' \
        -e 's|chat_template: qwen|chat_template: llama3|' \
        -e 's|qwen3-4b-external-with-draft|llama3.1-8b-external-with-draft|g' \
        "$LLAMA_EXAMPLE_DIR/config.yaml"
    # Patch run.sh internals (paths reference example dir name)
    sed -i 's|qwen3-4b-external-with-draft|llama3.1-8b-external-with-draft|g' \
        "$LLAMA_EXAMPLE_DIR/run.sh"
    # Replace draft_config.json with Llama EAGLE3 architecture + bump max_position
    cp "$REPO_ROOT/configs/llama3-8B-eagle3.json" "$LLAMA_EXAMPLE_DIR/draft_config.json"
    python -c "
import json, sys
p = '$LLAMA_EXAMPLE_DIR/draft_config.json'
d = json.load(open(p))
d['max_position_embeddings'] = 8192   # bump from 2048; Llama-3.1 conversations may exceed
d['eos_token_id'] = [128001, 128009]  # Llama-3.1 has eot_id=128009 in addition to base eos
d['torch_dtype'] = 'bfloat16'         # Llama-3.1-8B target loads bf16; fp16 here causes
                                      # qkv_proj dtype mismatch during EAGLE3 cuda graph capture
json.dump(d, open(p, 'w'), indent=2)
print('  patched draft_config.json: max_position_embeddings=8192, eos_token_id=[128001,128009], torch_dtype=bfloat16')
"
    # Drop any vendor-shipped run_patched_*.sh from the copy (they're per-job artifacts)
    rm -f "$LLAMA_EXAMPLE_DIR"/run_patched_*.sh
    echo "Llama vendor example created at $LLAMA_EXAMPLE_DIR"
fi

# --- 7. Sanity: required example files exist (both targets) ---
WITH_DRAFT_DIR="$VENDOR_DIR/examples/qwen3-4b-external-with-draft"
for f in run.sh config.yaml draft_config.json; do
    [[ -f "$WITH_DRAFT_DIR/$f" ]] || { echo "FATAL: $WITH_DRAFT_DIR/$f missing"; exit 1; }
done
for f in run.sh config.yaml draft_config.json; do
    [[ -f "$LLAMA_EXAMPLE_DIR/$f" ]] || { echo "FATAL: $LLAMA_EXAMPLE_DIR/$f missing"; exit 1; }
done

echo
echo "=============================================="
echo "Aurora setup complete"
echo "  vendor:      $VENDOR_DIR ($AURORA_COMMIT)"
echo "  forked sgl:  $SGLANG_DIR ($SGLANG_COMMIT)"
echo "  env:         $ENV_NAME (python=$PY_VER)"
echo "  qwen example: $WITH_DRAFT_DIR"
echo "  llama example: $LLAMA_EXAMPLE_DIR"
echo "Next: bash $EXP_DIR/preflight.sh"
echo "=============================================="
