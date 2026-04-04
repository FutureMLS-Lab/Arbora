#!/bin/bash
#SBATCH --job-name=exp-a-lr1e4
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=jobs/exp_a_lr1e4_%j.log
#SBATCH --error=jobs/exp_a_lr1e4_%j.log

# ============================================================================
# Experiment A: Learning Rate Ablation
# ============================================================================
#
# Baseline (flash v2):  LR=5e-5,  BS=1(eff=8), 15ep, max_len=4096, gpuh2002
# This experiment:      LR=1e-4,  BS=1(eff=8), 15ep, max_len=4096, gpuh2001
#                       ^^^^^^^^
#                       唯一变量: Learning Rate
#
# 目的: 在 effective BS=8 下，对比 LR=1e-4 vs 5e-5 哪个更优。
#       flex v1 (LR=1e-4, eff BS=14) 取得了 loss=0.43, acc=90%，
#       但无法确定是 LR 还是 BS 的贡献。本实验固定 BS=8，
#       单独测试 LR=1e-4 的效果。
#
# 预期: 若 LR=1e-4 效果更好 → 小 BS + 大 LR 是最优组合
#       若 LR=5e-5 效果更好 → 小 BS 需要小 LR 才稳定
# ============================================================================

# ── Environment ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

export HF_HUB_OFFLINE=1

export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL

export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

echo "================================================================"
echo " Job: $SLURM_JOB_ID | Node: $(hostname)"
echo " Experiment A: LR=1e-4 (baseline flash v2 uses LR=5e-5)"
echo " GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x 8"
echo " Start: $(date)"
echo "================================================================"

# ── Training Configuration ──
# All params identical to flash v2 EXCEPT LR
TARGET_MODEL="Qwen/Qwen3-4B"
DRAFT_CONFIG="./configs/qwen3-4b-eagle3.json"
TRAIN_DATA="./cache/dataset/sharegpt_train.jsonl"
OUTPUT_DIR="./outputs/exp-a-lr1e4"

NUM_GPUS=8
TP_SIZE=1
BATCH_SIZE=1       # Same as flash v2: effective BS = 8
NUM_EPOCHS=15      # Same as flash v2
LR=1e-4            # ← CHANGED: flash v2 uses 5e-5
MAX_LENGTH=4096    # Same as flash v2
WARMUP_RATIO=0.015 # Same as flash v2
MAX_GRAD_NORM=0.5  # Same as flash v2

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
echo " Experiment A complete: $(date)"
echo "================================================================"
ls -la $OUTPUT_DIR/
