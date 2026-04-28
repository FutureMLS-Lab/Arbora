#!/bin/bash
#SBATCH --job-name=aurora_baseline_train
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/baseline_train_%x_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/baseline_train_%x_%j.log

# Phase 0.5: train an offline-shuffled multi-domain baseline draft. Two
# variants exist, matching online's data exposure at end of each round:
#
#   round1    = 5 × 24K = 120K shuffled samples (≡ what online sees in round 1)
#               trained on aurora_baseline_round1_shuffled.jsonl
#               ~3h on 8 H200 (5 epochs × 600K sample-passes)
#
#   round1_2  = 5 × 48K = 240K shuffled samples (≡ what online sees in 2 rounds)
#               trained on aurora_baseline_round1_2_shuffled.jsonl
#               ~5.5h on 8 H200 (5 epochs × 1.2M sample-passes)
#
# Both reference jsonls are pre-built by tools/build_traffic_segments.py. The
# resulting drafts serve as STATIC reference lines on the trajectory plot
# (plotted at the wall-clock when online finishes each respective round).
#
# Usage:
#   sbatch experiments/Aurora-demo1/train_baseline.sh round1                  # 5 epochs from scratch
#   sbatch experiments/Aurora-demo1/train_baseline.sh round1 8                # 8 epochs from scratch (override default)
#   RESUME=1 sbatch experiments/Aurora-demo1/train_baseline.sh round1_2 8     # resume + extend to 8 epochs total
#   sbatch --nodelist=gpuh2002 --cpus-per-task=24 --mem=800G \
#          experiments/Aurora-demo1/train_baseline.sh round1
#   sbatch experiments/Aurora-demo1/train_baseline.sh round1_2
#
# Args:  $1 = variant (round1 | round1_2)
#        $2 = num epochs (optional, default 5)
# Env:   RESUME=1  → pass --resume to train_eagle3.py (loads last ckpt's
#                    training_state.pt and continues from saved epoch/step)
#
# Both variants run in parallel (one per node) to halve wall-clock if both
# nodes free.

set -euo pipefail

VARIANT="${1:?missing arg: round1 or round1_2}"
case "$VARIANT" in
    round1|round1_2) ;;
    *) echo "FATAL: bad variant '$VARIANT' (must be 'round1' or 'round1_2')"; exit 1 ;;
esac
EPOCHS="${2:-5}"
RESUME_FLAG=""
if [[ "${RESUME:-0}" == "1" ]]; then
    RESUME_FLAG="--resume"
fi

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
AURORA_DRAFT_CFG="$EXP_DIR/vendor/aurora/examples/qwen3-4b-external-with-draft/draft_config.json"

INPUT_DATA="$REPO_ROOT/cache/dataset/aurora_baseline_${VARIANT}_shuffled.jsonl"
OUTPUT_DIR="$EXP_DIR/baseline_train_${VARIANT}"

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
export TORCHINDUCTOR_CACHE_DIR="$REPO_ROOT/cache/compiled_kernels/${SLURM_JOB_ID:-local}_baseline_${VARIANT}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# --- Sanity ---
[[ -f "$AURORA_DRAFT_CFG" ]] \
    || { echo "FATAL: missing $AURORA_DRAFT_CFG; run setup_aurora.sh"; exit 1; }
[[ -f "$INPUT_DATA" ]] \
    || { echo "FATAL: missing $INPUT_DATA; run \`python experiments/Aurora-demo1/tools/build_traffic_segments.py\` first"; exit 1; }

# Sanity-check sample count matches expected for this variant
N_SAMPLES_ACTUAL=$(wc -l < "$INPUT_DATA")
case "$VARIANT" in
    round1)    EXPECTED=120000 ;;   # 5 × 24K
    round1_2)  EXPECTED=240000 ;;   # 5 × 48K
esac
# Allow slight slack — segment slicer may have used a different --per-segment.
# Fail only if off by more than 5% (catches gross mismatches).
SLACK=$(( EXPECTED / 20 ))
DELTA=$(( N_SAMPLES_ACTUAL > EXPECTED ? N_SAMPLES_ACTUAL - EXPECTED : EXPECTED - N_SAMPLES_ACTUAL ))
if [[ "$DELTA" -gt "$SLACK" ]]; then
    echo "WARN: $INPUT_DATA has $N_SAMPLES_ACTUAL samples; expected ~$EXPECTED for variant=$VARIANT (delta=$DELTA > ${SLACK}=5%)" >&2
fi

mkdir -p "$OUTPUT_DIR"

N_SAMPLES=$(wc -l < "$INPUT_DATA")
echo "=============================================="
echo "Baseline draft training (variant: $VARIANT)"
echo "  input data:    $INPUT_DATA"
echo "  total samples: $N_SAMPLES"
echo "  epochs:        $EPOCHS"
echo "  resume:        ${RESUME:-0}"
echo "  draft config:  $AURORA_DRAFT_CFG"
echo "  output:        $OUTPUT_DIR"
echo "  host:          $HOST"
echo "=============================================="

torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config "$AURORA_DRAFT_CFG" \
    --train-data-path "$INPUT_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs "$EPOCHS" \
    $RESUME_FLAG \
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
echo "Baseline ($VARIANT) training done. Final epoch:"
ls -d "$OUTPUT_DIR"/epoch_*_step_* | sort -V | tail -1
