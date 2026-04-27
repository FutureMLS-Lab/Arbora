#!/bin/bash
# Phase 0a-c: clone togethercomputer/aurora into vendor/, build conda env "aurora".
# Run on a node with internet (login or gpuh2001).
#
# Idempotent: rerun safely if interrupted.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
VENDOR_DIR="$EXP_DIR/vendor/aurora"
ENV_NAME="aurora"

cd "$REPO_ROOT"

# 1. Clone Aurora source if not present
if [[ ! -d "$VENDOR_DIR/.git" ]]; then
    echo "Cloning togethercomputer/aurora into $VENDOR_DIR ..."
    rm -rf "$VENDOR_DIR"
    git clone --depth=1 https://github.com/togethercomputer/aurora.git "$VENDOR_DIR"
else
    echo "Aurora source already at $VENDOR_DIR; pulling latest"
    git -C "$VENDOR_DIR" pull --ff-only || echo "WARN: pull failed, continuing with current HEAD"
fi
AURORA_COMMIT=$(git -C "$VENDOR_DIR" rev-parse HEAD)
echo "Aurora HEAD: $AURORA_COMMIT"

# 2. Create / reuse conda env
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
if ! conda env list | grep -q "^${ENV_NAME} "; then
    echo "Creating conda env: $ENV_NAME"
    conda create -n "$ENV_NAME" python=3.11 -y
else
    echo "Conda env $ENV_NAME already exists; reusing"
fi
conda activate "$ENV_NAME"

# 3. Install Aurora in editable mode
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com

cd "$VENDOR_DIR"
# Aurora's pyproject defines optional [fa] extra for flash-attn
pip install --upgrade pip
pip install -e ".[fa]" || pip install -e .
# Some Aurora deps not in pyproject extras
pip install ray omegaconf hydra-core sglang transformers accelerate flash-attn || true

# 4. Pre-warm HF cache for Qwen3-4B (so gpuh2002 can read offline later)
echo "Pre-warming Qwen3-4B HF cache ..."
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
    AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', cache_dir='$REPO_ROOT/cache'); \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B', cache_dir='$REPO_ROOT/cache', torch_dtype='bfloat16')" \
    || echo "WARN: HF prefetch failed; verify network on this node"

# 5. Sanity check: the YAML exists
WITH_DRAFT_DIR="$VENDOR_DIR/examples/qwen3-4b-external-with-draft"
if [[ ! -f "$WITH_DRAFT_DIR/run.sh" ]] || [[ ! -f "$WITH_DRAFT_DIR/config.yaml" ]] || [[ ! -f "$WITH_DRAFT_DIR/draft_config.json" ]]; then
    echo "FATAL: expected files missing in $WITH_DRAFT_DIR"
    ls -la "$WITH_DRAFT_DIR" || true
    exit 1
fi

echo
echo "=============================================="
echo "Aurora setup complete"
echo "  vendor:  $VENDOR_DIR ($AURORA_COMMIT)"
echo "  env:     $ENV_NAME (python=3.11)"
echo "  example: $WITH_DRAFT_DIR"
echo "Next: bash $EXP_DIR/preflight.sh"
echo "=============================================="
