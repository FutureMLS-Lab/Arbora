#!/bin/bash
#SBATCH --job-name=eval-acc
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/draft-demo1/logs/eval_acc_%j.log
#SBATCH --error=experiments/draft-demo1/logs/eval_acc_%j.log

# ============================================================================
# Evaluate per-token acceptance rate (acc_0 ~ acc_6) on best checkpoint
# ~30-40 minutes on 8 GPU
# ============================================================================

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export NCCL_IB_DISABLE=0 && export NCCL_NET_GDR_LEVEL=5 && export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Best checkpoint from benchmark results
BEST_CKPT="./outputs/qwen3-4b-eagle3-draft-demo1/epoch_4_step_35000"

torchrun --standalone --nproc_per_node 8 scripts/eval_per_token_acc.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --ckpt-dir $BEST_CKPT \
    --train-data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-path ./experiments/draft-demo1/results/per_token_acc.json \
    --max-length 4096 --batch-size 2 --chat-template qwen \
    --cache-dir ./cache --tp-size 1 --target-model-backend sglang \
    --embedding-key model.embed_tokens.weight \
    --build-dataset-num-proc 64 --dataloader-num-workers 4 \
    --dist-timeout 60
