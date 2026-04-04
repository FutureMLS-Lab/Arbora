#!/bin/bash
#SBATCH --job-name=eagle3-flex-v2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=jobs/train_qwen3_4b_flex_v2_%j.log
#SBATCH --error=jobs/train_qwen3_4b_flex_v2_%j.log

# ============================================================================
# Qwen3-4B EAGLE3 Training - Flex v2 (controlled comparison with Flash v2)
# ============================================================================
#
# Identical to flash v2 except attention backend:
#   flash v2: flash_attn on gpuh2002
#   flex  v2: flex_attention on gpuh2001
#
# All other params are the same for fair comparison.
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
echo " GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x 8"
echo " Experiment: flex v2 (controlled comparison with flash v2)"
echo " Start: $(date)"
echo "================================================================"

# ── Training Configuration (same as flash v2) ──
TARGET_MODEL="Qwen/Qwen3-4B"
DRAFT_CONFIG="./configs/qwen3-4b-eagle3.json"
TRAIN_DATA="./cache/dataset/sharegpt_train.jsonl"
OUTPUT_DIR="./outputs/qwen3-4b-eagle3-flex-v2"

NUM_GPUS=8
TP_SIZE=1
BATCH_SIZE=1       # Per-GPU batch size (effective BS = 8 x 1 = 8)
NUM_EPOCHS=15
LR=5e-5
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
    --save-interval 15000 \
    --eval-interval 15000 \
    --report-to none

echo "================================================================"
echo " Training complete: $(date)"
echo "================================================================"
ls -la $OUTPUT_DIR/
