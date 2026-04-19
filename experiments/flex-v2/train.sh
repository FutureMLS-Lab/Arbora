#!/bin/bash
#SBATCH --job-name=flex-v2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=176
#SBATCH --mem=1800G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/flex-v2/logs/train_%j.log
#SBATCH --error=experiments/flex-v2/logs/train_%j.log

# flex v2: 8 GPUs, BS=1(eff=8), 15ep, LR=5e-5, flex_attention
# Controlled comparison with flash v2 (only attention backend differs)
# Job 58822

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export NCCL_IB_DISABLE=0 && export NCCL_NET_GDR_LEVEL=5 && export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-dir ./outputs/qwen3-4b-eagle3-flex-v2 \
    --num-epochs 15 --batch-size 1 --learning-rate 5e-5 \
    --max-length 4096 --warmup-ratio 0.015 --max-grad-norm 0.5 \
    --chat-template qwen --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 --target-model-backend sglang \
    --build-dataset-num-proc 64 --dataloader-num-workers 4 \
    --dist-timeout 60 --log-interval 50 \
    --save-interval 15000 --eval-interval 15000 --report-to none
