#!/bin/bash
#SBATCH --job-name=aurora_train_init_draft
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/train_init_%x_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/train_init_%x_%j.log

# Phase 0.5: retrain a single init draft using Aurora's draft_config.json (20/4 head),
# but driven by SpecForge's train_eagle3.py (proven training pipeline).
#
# Usage:
#   sbatch experiments/Aurora-demo1/train_init_drafts.sh <domain>            # auto node
#   sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/train_init_drafts.sh chat
#
# Domains: chat | mixed | math (matches demo2's onlinesd splits)

set -euo pipefail

DOMAIN="${1:?missing domain (chat|mixed|math)}"
case "$DOMAIN" in chat|mixed|math) ;; *) echo "FATAL: bad domain '$DOMAIN'"; exit 1 ;; esac

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
AURORA_DRAFT_CFG="$EXP_DIR/vendor/aurora/examples/qwen3-4b-external-with-draft/draft_config.json"
TRAIN_DATA="$REPO_ROOT/cache/dataset/onlinesd_${DOMAIN}_50k_with_resp.jsonl"
OUTPUT_DIR="$EXP_DIR/init_drafts_train/$DOMAIN"

cd "$REPO_ROOT"

# --- Env (training node, can use HF mirror if gpuh2001 / login; gpuh2002 must be offline) ---
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
HOST=$(hostname)
if [[ "$HOST" == gpuh2002* ]]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
# Per-job cache to avoid lock contention when multiple Phase 0.5 jobs run concurrently
export TORCHINDUCTOR_CACHE_DIR="$REPO_ROOT/cache/compiled_kernels/${SLURM_JOB_ID:-local}_${DOMAIN}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# --- Sanity ---
[[ -f "$AURORA_DRAFT_CFG" ]] || { echo "FATAL: missing $AURORA_DRAFT_CFG; run setup_aurora.sh"; exit 1; }
[[ -f "$TRAIN_DATA" ]]       || { echo "FATAL: missing $TRAIN_DATA"; exit 1; }
mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Train init draft (Aurora 20/4-head arch)"
echo "  domain:  $DOMAIN"
echo "  config:  $AURORA_DRAFT_CFG"
echo "  data:    $TRAIN_DATA"
echo "  out:     $OUTPUT_DIR"
echo "  host:    $HOST"
echo "=============================================="

# Effective BS = 8 GPUs × 2 = 16, save_interval=3125 → 1 ckpt/epoch on 50K rows × 6 epoch.
# ttt_length=5 to match Aurora YAML training.ttt_length (NOT demo2's 7).
torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config "$AURORA_DRAFT_CFG" \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs 6 \
    --batch-size 2 \
    --learning-rate 1e-4 \
    --weight-decay 0.01 \
    --max-length 4096 \
    --warmup-ratio 0.03 \
    --max-grad-norm 0.5 \
    --ttt-length 5 \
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

echo
echo "Train done for $DOMAIN. Final epoch:"
ls -d "$OUTPUT_DIR"/epoch_*_step_* | sort -V | tail -1
