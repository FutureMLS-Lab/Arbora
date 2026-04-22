#!/bin/bash
#SBATCH --job-name=draft-demo2-smoke
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=2:00:00
#SBATCH --output=experiments/draft-demo2/logs/train_smoke_%x_%j.log
#SBATCH --error=experiments/draft-demo2/logs/train_smoke_%x_%j.log

# ============================================================================
# Smoke training for draft-demo2: verify pipeline works on 5K data per domain
# BEFORE committing to full 50K × 6 run.
#
# Usage:  sbatch experiments/draft-demo2/train_smoke.sh <domain>
#
# Data:    cache/dataset/onlinesd_<d>_5k_smoke.jsonl  (must already exist,
#          produced by generate_responses.sh smoke)
# Epochs:  3 (not 6 — just needs to show loss trending down + acc non-zero)
# Steps:   5000 / 16 × 3 = ~937 steps/run
# Time:    ~15-20 min per run
# Output:  experiments/draft-demo2/checkpoints-smoke/<d>/epoch_*_step_*/
#
# Pass criterion: final acc_0 > 0.3 (was 0.00 before the fix)
# ============================================================================

set -euo pipefail

DOMAIN="${1:-}"
[[ -z "$DOMAIN" ]] && { echo "Usage: sbatch $0 <domain>"; exit 1; }

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

TRAIN_DATA="./cache/dataset/onlinesd_${DOMAIN}_5k_smoke.jsonl"
OUTPUT_DIR="./experiments/draft-demo2/checkpoints-smoke/${DOMAIN}"
mkdir -p "$OUTPUT_DIR" "./experiments/draft-demo2/logs"

[[ ! -f "$TRAIN_DATA" ]] && {
    echo "ERROR: $TRAIN_DATA missing — run sbatch generate_responses.sh smoke first"
    exit 1
}

# Sanity: reject if assistant role still absent
n_asst=$(python -c "
import json
c = 0
for line in open('$TRAIN_DATA'):
    if any(t.get('role')=='assistant' for t in json.loads(line).get('conversations',[])):
        c += 1
print(c)
")
if [[ "$n_asst" -lt 4000 ]]; then
    echo "ERROR: $TRAIN_DATA has only $n_asst rows with assistant turn — re-run generation"
    exit 1
fi
echo "$TRAIN_DATA has $n_asst rows with assistant turn ✓"

torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs 3 \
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
    --log-interval 20 \
    --save-interval 500 \
    --seed 42 \
    --report-to tensorboard

echo "smoke train done: $(date)"
ls -lh "$OUTPUT_DIR"
