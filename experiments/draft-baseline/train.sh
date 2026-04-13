#!/bin/bash
#SBATCH --job-name=draft-baseline
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=176
#SBATCH --mem=1800G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/draft-baseline/logs/train_%j.log
#SBATCH --error=experiments/draft-baseline/logs/train_%j.log

# ============================================================================
# Draft Model Baseline Experiment
# ============================================================================
# Goal: Train EAGLE3 draft model with corrected parameters
#
# Key fixes vs previous experiments:
#   1. num-epochs: 15 -> 6 (old exps peaked at epoch 5-6 step 90000, 15 epochs was overfitting)
#   2. weight-decay: 0.0 -> 0.01 (regularization to prevent overfitting)
#   3. save-interval: 15000 -> 5000 (finer checkpoint granularity)
#   4. eval-interval: 15000 -> 5000 (must monitor eval loss to detect overfitting)
#   5. eval-data-path: none -> sharegpt_test.jsonl (CRITICAL: was never set before)
#   6. warmup-ratio: 0.015 -> 0.03 (total steps shorter, need proportionally longer warmup)
#
# Fixed params (same as flash-v2 baseline):
#   8 GPU, BS=1 (effective global BS=8), max_length=4096, ttt_length=7, grad_clip=0.5
#
# Effective batch size = batch_size(1) × num_gpus(8) = 8
# Dataset: ShareGPT 95% split ~114K samples
# Steps per epoch: floor(114000 / 8) = 14250
# Total steps: 14250 * 6 = 85500
# Checkpoints: every 5000 steps -> ~17 checkpoints
# Estimated time: ~9.5 hours (training ~8.6h + eval ~0.85h)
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
    --output-dir ./outputs/qwen3-4b-eagle3-draft-baseline \
    --num-epochs 6 --batch-size 1 --learning-rate 5e-5 \
    --weight-decay 0.01 \
    --max-length 4096 --warmup-ratio 0.03 --max-grad-norm 0.5 \
    --chat-template qwen --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 --target-model-backend sglang \
    --build-dataset-num-proc 64 --dataloader-num-workers 4 \
    --dist-timeout 60 --log-interval 50 \
    --save-interval 5000 --eval-interval 5000 --report-to none
