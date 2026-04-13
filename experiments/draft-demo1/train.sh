#!/bin/bash
#SBATCH --job-name=draft-demo1
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=176
#SBATCH --mem=1800G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/draft-demo1/logs/train_%j.log
#SBATCH --error=experiments/draft-demo1/logs/train_%j.log

# ============================================================================
# Draft Demo1: EAGLE3 draft model 流程验证实验
# ============================================================================
# Key changes vs flash-v2:
#   1. num-epochs: 15 -> 6 (旧实验 epoch 5-6 达峰值，之后过拟合)
#   2. batch-size: 1 -> 2 (提高 GPU 利用率，加速训练)
#   3. learning-rate: 5e-5 -> 1e-4 (effective BS 翻倍，LR 线性缩放)
#   4. weight-decay: 0.0 -> 0.01 (新增正则化)
#   5. eval-data-path: 启用 eval (之前从未设置)
#   6. save/eval-interval: 15000 -> 5000 (更细粒度)
#   7. warmup-ratio: 0.015 -> 0.03 (总步数少，保持绝对 warmup 步数)
#
# Effective batch size = batch_size(2) × num_gpus(8) = 16
# Dataset: ShareGPT 95% split ~114K samples
# Steps per epoch: floor(114000 / 16) = 7125
# Total steps: 7125 * 6 = 42750
# Checkpoints: every 5000 steps -> ~8 checkpoints
# Estimated time: ~5-6 hours
# ============================================================================

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export NCCL_IB_DISABLE=0 && export NCCL_NET_GDR_LEVEL=5 && export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Step 0: Prepare eval split if not exist
# Run on login node beforehand:
#   python scripts/prepare_data.py --dataset sharegpt --split-eval
# This produces: cache/dataset/sharegpt_train.jsonl + cache/dataset/sharegpt_test.jsonl

torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path ./cache/dataset/sharegpt_train.jsonl \
    --eval-data-path ./cache/dataset/sharegpt_test.jsonl \
    --output-dir ./outputs/qwen3-4b-eagle3-draft-demo1 \
    --num-epochs 6 --batch-size 2 --learning-rate 1e-4 \
    --weight-decay 0.01 \
    --max-length 4096 --warmup-ratio 0.03 --max-grad-norm 0.5 \
    --chat-template qwen --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 --target-model-backend sglang \
    --build-dataset-num-proc 64 --dataloader-num-workers 4 \
    --dist-timeout 60 --log-interval 50 \
    --save-interval 5000 --eval-interval 5000 --report-to none
