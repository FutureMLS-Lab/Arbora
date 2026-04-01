#!/bin/bash
#SBATCH --job-name=eagle3-qwen3-4b
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=train_eagle3_%j.log
#SBATCH --error=train_eagle3_%j.log

# ── 环境 ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

cd ~/SpecForge

echo "=== 节点: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ==="
echo "=== 时间: $(date) ==="

# ── 配置（根据 Step 1.7 检查结果修改）──
TARGET_MODEL="Qwen/Qwen3-4B-Instruct"
TRAIN_DATA="./cache/dataset/sharegpt_train.jsonl"
OUTPUT_DIR="./outputs/qwen3-4b-eagle3"
NUM_GPUS=1

# draft model config（如果脚本能自动推导就留空）
DRAFT_CONFIG=""  # 例如 "./configs/qwen3-dense-eagle3.json"

# chat template（grep specforge/data/template*.py 确认）
CHAT_TEMPLATE="qwen3"

# 训练入口（ls scripts/train_eagle3*.py 确认）
TRAIN_SCRIPT="scripts/train_eagle3.py"

# ── 构建命令 ──
CMD="torchrun \
    --standalone \
    --nproc_per_node ${NUM_GPUS} \
    ${TRAIN_SCRIPT} \
    --target-model-path ${TARGET_MODEL} \
    --train-data-path ${TRAIN_DATA} \
    --output-dir ${OUTPUT_DIR} \
    --num-epochs 2 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --max-length 2048 \
    --chat-template ${CHAT_TEMPLATE} \
    --cache-dir ./cache \
    --report-to wandb"

if [ -n "${DRAFT_CONFIG}" ]; then
    CMD="${CMD} --draft-model-config ${DRAFT_CONFIG}"
fi

echo "=== 命令 ==="
echo "${CMD}"
echo "============="

eval ${CMD}

echo "=== 训练完成: $(date) ==="
ls -la ${OUTPUT_DIR}/
