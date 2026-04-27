#!/bin/bash
#SBATCH --job-name=aurora_baseline_train
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=10:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/baseline_train_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/baseline_train_%j.log

# Phase 0.5: train ONE multi-domain shuffle baseline draft, used as the
# offline-pretrained reference line in the trajectory plot.
#
# Data: 5 domains × 50K samples = 250K, fully shuffled. Built on the fly
# from cache/dataset/merged/merged_<domain>_train_shuffled.jsonl.
#
# Architecture: Aurora's draft_config.json (20/4 heads). Same as the random
# init Aurora trainer would create; this draft is what a "shuffle multi-domain
# offline pretrain" deployment would look like.
#
# Epochs: 5 (matches demo2 convention).
#
# Time estimate: demo2 trained 50K × 6 epoch in ~1.5h on 8 H200. We have
# 250K × 5 epoch = 5.2x the sample-passes, so ~7.5h. SLURM time set to 10h.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
AURORA_DRAFT_CFG="$EXP_DIR/vendor/aurora/examples/qwen3-4b-external-with-draft/draft_config.json"

# Per-domain pool sources (demo2 onlinesd merged_*_shuffled)
DOMAINS=(chat code commonsense finance math)
PER_DOMAIN_SAMPLES=50000   # baseline = 50K from each of 5 domains, 250K total
EPOCHS=5

# Where to assemble the combined shuffled jsonl
COMBINED_DATA="$REPO_ROOT/cache/dataset/aurora_baseline_5x50k_shuffled.jsonl"
OUTPUT_DIR="$EXP_DIR/baseline_train"

cd "$REPO_ROOT"

# --- Env ---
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
export TORCHINDUCTOR_CACHE_DIR="$REPO_ROOT/cache/compiled_kernels/${SLURM_JOB_ID:-local}_baseline"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# --- Build combined shuffled jsonl if not present ---
[[ -f "$AURORA_DRAFT_CFG" ]] || { echo "FATAL: missing $AURORA_DRAFT_CFG"; exit 1; }

if [[ ! -f "$COMBINED_DATA" ]]; then
    echo "Building combined shuffled $((${#DOMAINS[@]} * PER_DOMAIN_SAMPLES))-sample dataset ..."
    TMP_DIR=$(mktemp -d)
    for d in "${DOMAINS[@]}"; do
        SRC="$REPO_ROOT/cache/dataset/merged/merged_${d}_train_shuffled.jsonl"
        [[ -f "$SRC" ]] || { echo "FATAL: missing $SRC"; rm -rf "$TMP_DIR"; exit 1; }
        head -n "$PER_DOMAIN_SAMPLES" "$SRC" > "$TMP_DIR/${d}.jsonl"
        N=$(wc -l < "$TMP_DIR/${d}.jsonl")
        [[ "$N" -eq "$PER_DOMAIN_SAMPLES" ]] || { echo "FATAL: $d has only $N (want $PER_DOMAIN_SAMPLES)"; rm -rf "$TMP_DIR"; exit 1; }
        echo "  ${d}: ${N} samples"
    done
    # Use a deterministic shuffle so this jsonl is reproducible across reruns
    # (and across machines). The seed source is a fixed-key SHA stream.
    SHUF_SEED_KEY="aurora-demo1-baseline-5x50k-v1"
    cat "$TMP_DIR"/*.jsonl | shuf --random-source=<(openssl enc -aes-256-ctr -pass "pass:${SHUF_SEED_KEY}" -nosalt < /dev/zero 2>/dev/null) \
        > "$COMBINED_DATA"
    rm -rf "$TMP_DIR"
    TOTAL=$(wc -l < "$COMBINED_DATA")
    echo "Combined: $TOTAL samples → $COMBINED_DATA"
else
    TOTAL=$(wc -l < "$COMBINED_DATA")
    echo "Reusing combined dataset: $TOTAL samples at $COMBINED_DATA"
fi

mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Baseline draft training (multi-domain shuffle)"
echo "  domains:       ${DOMAINS[*]}"
echo "  per-domain:    $PER_DOMAIN_SAMPLES"
echo "  total samples: $TOTAL"
echo "  epochs:        $EPOCHS"
echo "  draft config:  $AURORA_DRAFT_CFG"
echo "  output:        $OUTPUT_DIR"
echo "  host:          $HOST"
echo "=============================================="

torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config "$AURORA_DRAFT_CFG" \
    --train-data-path "$COMBINED_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs "$EPOCHS" \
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
    --save-interval 5000 \
    --seed 42 \
    --report-to tensorboard

echo
echo "Baseline training done. Final epoch:"
ls -d "$OUTPUT_DIR"/epoch_*_step_* | sort -V | tail -1
