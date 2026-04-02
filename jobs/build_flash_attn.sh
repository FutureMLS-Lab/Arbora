#!/bin/bash
#SBATCH --job-name=flash-attn-build
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=jobs/flash_attn_build_%j.log
#SBATCH --error=jobs/flash_attn_build_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

echo "=== 节点: $(hostname) | 时间: $(date) ==="
nvidia-smi | head -5
nvcc --version | tail -1

echo ""
echo ">>> 安装 flash-attn"
MAX_JOBS=8 pip install flash-attn --no-build-isolation

echo ""
echo ">>> 验证"
python -c "import flash_attn; print(f'flash_attn={flash_attn.__version__}')"

echo "=== done ==="
