#!/bin/bash
#SBATCH --job-name=check-cuda
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=4
#SBATCH --output=jobs/check_cuda_%j.log
#SBATCH --error=jobs/check_cuda_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

echo "=== 节点: $(hostname) | 时间: $(date) ==="

echo ""
echo ">>> nvidia-smi"
nvidia-smi

echo ""
echo ">>> nvcc"
nvcc --version

echo ""
echo ">>> gcc"
gcc --version | head -1

echo ""
echo ">>> PyTorch + GPU"
python -c "
import torch
print(f'torch={torch.__version__}, cuda={torch.version.cuda}')
print(f'cudnn={torch.backends.cudnn.version()}')
print(f'GPU count={torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name}, {p.total_mem//1024**3}GB, SM {p.major}.{p.minor}')
print()
print('flash_attn: ', end='')
try:
    import flash_attn; print(flash_attn.__version__)
except: print('未安装')
"

echo ""
echo "=== done ==="