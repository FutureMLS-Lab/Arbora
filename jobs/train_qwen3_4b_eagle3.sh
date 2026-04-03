#!/bin/bash
#SBATCH --job-name=eagle3-qwen3-4b
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=jobs/train_qwen3_4b_eagle3_%j.log
#SBATCH --error=jobs/train_qwen3_4b_eagle3_%j.log

# ============================================================================
# Qwen3-4B EAGLE3 Training on 8x H200
# ============================================================================
#
# Architecture:  TP=1, DP=8 (8-way data parallelism)
# Reason:        Qwen3-4B (~8GB BF16) fits easily on a single H200 (141GB).
#                No need for tensor parallelism; use all 8 GPUs for data
#                parallelism to maximize training throughput.
#
# Effective batch size = NUM_GPUS(8) x BATCH_SIZE(2) = 16
# ============================================================================

# ── Environment ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# GPU nodes have no internet - use cached models only, fail fast if missing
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
echo " GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x 8"
echo " Start: $(date)"
echo "================================================================"

# ── Training Configuration ──
TARGET_MODEL="Qwen/Qwen3-4B"
DRAFT_CONFIG="./configs/qwen3-4b-eagle3.json"
TRAIN_DATA="./cache/dataset/sharegpt_train.jsonl"
OUTPUT_DIR="./outputs/qwen3-4b-eagle3-flash-v2"

NUM_GPUS=8
TP_SIZE=1          # No tensor parallelism needed for 4B model
BATCH_SIZE=1       # Per-GPU batch size (effective BS = 8 x 1 = 8)
NUM_EPOCHS=15      # More epochs to compensate smaller dataset per epoch
LR=5e-5            # Smaller LR for smaller batch size, more stable
MAX_LENGTH=4096
WARMUP_RATIO=0.015
MAX_GRAD_NORM=0.5

# ── Launch Training ──
torchrun \
    --standalone \
    --nproc_per_node $NUM_GPUS \
    scripts/train_eagle3.py \
    --target-model-path $TARGET_MODEL \
    --draft-model-config $DRAFT_CONFIG \
    --train-data-path $TRAIN_DATA \
    --output-dir $OUTPUT_DIR \
    --num-epochs $NUM_EPOCHS \
    --batch-size $BATCH_SIZE \
    --learning-rate $LR \
    --max-length $MAX_LENGTH \
    --warmup-ratio $WARMUP_RATIO \
    --max-grad-norm $MAX_GRAD_NORM \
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
    --report-to none

echo "================================================================"
echo " Training complete: $(date)"
echo "================================================================"
ls -la $OUTPUT_DIR/
