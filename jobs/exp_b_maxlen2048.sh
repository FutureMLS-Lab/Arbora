#!/bin/bash
#SBATCH --job-name=exp-b-len2048
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=jobs/exp_b_maxlen2048_%j.log
#SBATCH --error=jobs/exp_b_maxlen2048_%j.log

# ============================================================================
# Experiment B: Sequence Length Ablation
# ============================================================================
#
# Baseline (flash v2):  max_len=4096, BS=1(eff=8), 15ep, LR=5e-5, gpuh2002
# This experiment:      max_len=2048, BS=1(eff=8), 15ep, LR=5e-5, gpuh2002
#                       ^^^^^^^^^^^^
#                       唯一变量: max_length
#
# 目的: 测试更短的序列长度（2048 vs 4096）对 draft model 质量的影响。
#       max_length 减半 → 每步处理 token 数减少 → 每步训练更快
#       预计总训练时间从 ~27h 降到 ~16h。
#
# 预期: 若 accept length 持平（差异<5%）→ 可用 2048 节省一半训练时间
#       若 accept length 明显下降 → 长上下文对 draft model 很重要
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
echo " Experiment B: max_length=2048 (baseline flash v2 uses 4096)"
echo " GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x 8"
echo " Start: $(date)"
echo "================================================================"

# ── Training Configuration ──
# All params identical to flash v2 EXCEPT max_length
TARGET_MODEL="Qwen/Qwen3-4B"
DRAFT_CONFIG="./configs/qwen3-4b-eagle3.json"
TRAIN_DATA="./cache/dataset/sharegpt_train.jsonl"
OUTPUT_DIR="./outputs/exp-b-maxlen2048"

NUM_GPUS=8
TP_SIZE=1
BATCH_SIZE=1       # Same as flash v2: effective BS = 8
NUM_EPOCHS=15      # Same as flash v2
LR=5e-5            # Same as flash v2
MAX_LENGTH=2048    # ← CHANGED: flash v2 uses 4096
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
echo " Experiment B complete: $(date)"
echo "================================================================"
ls -la $OUTPUT_DIR/
