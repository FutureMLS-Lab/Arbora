#!/bin/bash
#SBATCH --job-name=eagle3-qwen3-4b-flex
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:7
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=168
#SBATCH --mem=1700G
#SBATCH --output=jobs/train_qwen3_4b_flex_%j.log
#SBATCH --error=jobs/train_qwen3_4b_flex_%j.log

# ============================================================================
# Qwen3-4B EAGLE3 Training on gpuh2001 (7x H200, flex_attention)
# ============================================================================
#
# gpuh2001 has 7 free GPUs. Using DP=7, TP=1.
# Effective batch size = 7 GPUs x 2 = 14
# ============================================================================

# ── Environment ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# GPU nodes have no internet
export HF_HUB_OFFLINE=1

# Optimize NCCL for H200 NVLink
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL

# TorchInductor cache
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

echo "================================================================"
echo " Job: $SLURM_JOB_ID | Node: $(hostname)"
echo " GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x 7"
echo " Start: $(date)"
echo "================================================================"

# ── Training Configuration ──
NUM_GPUS=7
TP_SIZE=1
BATCH_SIZE=2       # Per-GPU (effective BS = 7 x 2 = 14)

torchrun \
    --standalone \
    --nproc_per_node $NUM_GPUS \
    scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-dir ./outputs/qwen3-4b-eagle3-flex \
    --num-epochs 10 \
    --batch-size $BATCH_SIZE \
    --learning-rate 1e-4 \
    --max-length 4096 \
    --warmup-ratio 0.015 \
    --max-grad-norm 0.5 \
    --chat-template qwen \
    --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size $TP_SIZE \
    --target-model-backend sglang \
    --build-dataset-num-proc 64 \
    --dataloader-num-workers 4 \
    --dist-timeout 60 \
    --log-interval 50 \
    --save-interval 5000 \
    --eval-interval 5000 \
    --report-to wandb \
    --wandb-project specforge-qwen3-4b \
    --wandb-name qwen3-4b-eagle3-7xh200-flex

echo "================================================================"
echo " Training complete: $(date)"
echo "================================================================"
ls -la ./outputs/qwen3-4b-eagle3-flex/
