#!/bin/bash
#SBATCH --job-name=draft-demo2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/draft-demo2/logs/train_%x_%j.log
#SBATCH --error=experiments/draft-demo2/logs/train_%x_%j.log

# ============================================================================
# Draft Demo2: onlinesd × 6 domain EAGLE3 draft training
# ============================================================================
# Usage:   sbatch experiments/draft-demo2/train.sh <domain>
#   <domain> ∈ {chat, code, commonsense, finance, math, mixed}
#
# Config per run (identical across the 6 runs; ONLY training data differs):
#   N=50,000 samples, effective BS=16 (2/GPU × 8 GPU), 6 epochs
#   => 18,750 steps per run
#   Save interval 3125 = 1 ckpt / epoch  -> 6 ckpts/run (final @ step 18750)
#   seed=42, --report-to tensorboard
#
# Diffs vs demo1:
#   - Data: ShareGPT 120K (mixed) -> onlinesd_${DOMAIN}_50k.jsonl (domain-pure)
#   - Save interval: 5000 -> 3125 (1 ckpt/epoch for 50K×6ep at BS=16)
#   - --report-to: none -> tensorboard (fixes demo1 acc_0~acc_6 logging bug)
#   - --seed 42 pinned (isolate data-domain effect)
# ============================================================================

set -euo pipefail

DOMAIN="${1:-}"
if [[ -z "$DOMAIN" ]]; then
    echo "Usage: sbatch $0 <domain>"
    echo "  <domain> ∈ {chat, code, commonsense, finance, math, mixed, mix_no_math}"
    echo "  (mix_no_math is the ablation — see README §ablation)"
    exit 1
fi

case "$DOMAIN" in
    chat|code|commonsense|finance|math|mixed|mix_no_math) ;;
    *) echo "ERROR: unknown domain '$DOMAIN'"; exit 1 ;;
esac

# --- Conda / CUDA / HF mirror -------------------------------------------------
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com   # HF 镜像
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# --- Paths --------------------------------------------------------------------
# Prefer the _with_resp jsonl (produced by generate_responses.sh full) — the
# original 50K.jsonl is prompt-only and causes loss=0 (see git log c86d1d9..).
# Fall back to the original only if _with_resp is missing, so this script stays
# usable if upstream fills in responses some other day.
TRAIN_DATA="./cache/dataset/onlinesd_${DOMAIN}_50k_with_resp.jsonl"
if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "WARN: $TRAIN_DATA missing — falling back to prompt-only jsonl."
    echo "      loss will be 0 unless upstream added assistant turns."
    TRAIN_DATA="./cache/dataset/onlinesd_${DOMAIN}_50k.jsonl"
fi
OUTPUT_DIR="./experiments/draft-demo2/checkpoints/${DOMAIN}"
LOG_DIR="./experiments/draft-demo2/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "ERROR: train data not found: $TRAIN_DATA"
    echo "Run: python experiments/draft-demo2/prepare_data.py"
    exit 1
fi

echo "================================================================"
echo " draft-demo2 train | domain=${DOMAIN}"
echo " data   : $TRAIN_DATA"
echo " output : $OUTPUT_DIR"
echo " start  : $(date)"
echo "================================================================"

# --- Launch -------------------------------------------------------------------
# 50K samples × 6 epochs / BS16 = 18,750 steps
# save-interval 3125 -> 1 ckpt per epoch (steps 3125/6250/9375/12500/15625/18750)
torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs 6 \
    --batch-size 2 \
    --learning-rate 1e-4 \
    --weight-decay 0.01 \
    --max-length 4096 \
    --warmup-ratio 0.03 \
    --max-grad-norm 0.5 \
    --ttt-length 7 \
    --chat-template qwen \
    --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 \
    --target-model-backend sglang \
    --build-dataset-num-proc 64 \
    --dataloader-num-workers 4 \
    --dist-timeout 60 \
    --log-interval 50 \
    --save-interval 3125 \
    --seed 42 \
    --report-to tensorboard

echo "================================================================"
echo " done | domain=${DOMAIN} | $(date)"
ls -lh "$OUTPUT_DIR" 2>/dev/null || true
echo "================================================================"
