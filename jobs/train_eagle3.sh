#!/bin/bash
#SBATCH --job-name=eagle3-qwen3-4b
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=jobs/train_eagle3_%j.log
#SBATCH --error=jobs/train_eagle3_%j.log

# ============================================================================
# Qwen3-4B EAGLE3 Single-GPU Training (for testing / small runs)
# For full 8x H200 training, use: sbatch jobs/train_qwen3_4b_eagle3.sh
# ============================================================================

# ── Environment ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# GPU nodes have no internet - use cached models only
export HF_HUB_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

echo "=== Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ==="
echo "=== Start: $(date) ==="

NUM_GPUS=1

torchrun \
    --standalone \
    --nproc_per_node ${NUM_GPUS} \
    scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-dir ./outputs/qwen3-4b-eagle3-sharegpt \
    --num-epochs 2 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --max-length 2048 \
    --chat-template qwen \
    --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 \
    --target-model-backend sglang \
    --log-interval 50

echo "=== Training complete: $(date) ==="
ls -la ./outputs/qwen3-4b-eagle3-sharegpt/
