#!/bin/bash
#SBATCH --job-name=flash-attn-build
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=jobs/flash_attn_build_%j.log
#SBATCH --error=jobs/flash_attn_build_%j.log

# ============================================================================
# Flash Attention Build Script
#
# GPU nodes have NO internet access. This script builds from a pre-downloaded
# source tree. You MUST run the download step on the login node first:
#
#   cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
#   conda activate specforge
#   pip download flash-attn --no-binary :all: --no-deps -d ./cache/pip_downloads
#
# Or clone the repo:
#   git clone https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention
# ============================================================================

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

echo "=== Node: $(hostname) | Time: $(date) ==="
nvidia-smi | head -5
nvcc --version | tail -1

# ── Method 1: Build from pip-downloaded source tarball ──
if ls ./cache/pip_downloads/flash_attn-*.tar.gz 1>/dev/null 2>&1; then
    echo ""
    echo ">>> Found downloaded tarball, installing from local file..."
    MAX_JOBS=16 pip install ./cache/pip_downloads/flash_attn-*.tar.gz --no-build-isolation --no-deps
# ── Method 2: Build from cloned git repo ──
elif [ -d "./cache/flash-attention" ]; then
    echo ""
    echo ">>> Found cloned repo, installing from source..."
    cd ./cache/flash-attention
    MAX_JOBS=16 pip install . --no-build-isolation --no-deps
    cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
else
    echo "ERROR: No flash-attn source found!"
    echo ""
    echo "GPU nodes have no internet. Please run one of these on login002 first:"
    echo ""
    echo "  Option A (pip download):"
    echo "    pip download flash-attn --no-binary :all: --no-deps -d ./cache/pip_downloads"
    echo ""
    echo "  Option B (git clone):"
    echo "    git clone https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention"
    echo ""
    exit 1
fi

echo ""
echo ">>> Verify"
python -c "import flash_attn; print(f'flash_attn={flash_attn.__version__}')"

echo "=== done ==="
