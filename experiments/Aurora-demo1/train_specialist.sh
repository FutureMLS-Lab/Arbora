#!/bin/bash
#SBATCH --job-name=mos_train
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# Default 24h fits all variants with ample buffer:
#   spec ~25min × 3 epoch (24K reqs / 8 GPU)
#   b2_mix ~78min × 3 epoch (115K reqs / 8 GPU)
# 24h leaves 22h+ buffer for queue stalls, slow steps, etc.
# Bump to 60h+ via `sbatch --time=60:00:00 ...` if running multi-epoch
# or larger data with extra safety margin.
#SBATCH --time=24:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/mos_train_%x_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/mos_train_%x_%j.log

# §6 MoS specialist + B2 mix training launcher.
#
# Variants:
#   math, code, commonsense, finance, chat   — single-domain specialist (24K reqs)
#   b2_mix                                    — same-compute B2 baseline (~120K mix)
#
# All variants use SpecForge offline batched training (scripts/train_eagle3.py),
# 3 epoch default, identical hyperparams (lr / batch / lr-schedule / warmup) so
# the only variable across runs is the training-data split.
#
# Pre-req: tools/build_specialist_data.py + generate_responses.py have produced:
#   cache/dataset/specialist_data/onlinesd_<domain>_specialist_24k_with_resp.jsonl
#   cache/dataset/specialist_data/onlinesd_b2_mix_<N>k_with_resp.jsonl
#
# Usage:
#   sbatch experiments/Aurora-demo1/train_specialist.sh math
#   sbatch experiments/Aurora-demo1/train_specialist.sh b2_mix
#   sbatch experiments/Aurora-demo1/train_specialist.sh math 5    # 5 epochs override
#   RESUME=1 sbatch experiments/Aurora-demo1/train_specialist.sh code 5
#
# Output: experiments/Aurora-demo1/specialist_train_<variant>/epoch_*_step_*/
#
# Walltime estimate (Qwen 3-4B on 8 H200, 3 epoch):
#   specialist (24K reqs): ~2-2.5h
#   b2_mix (~115K reqs):   ~10-12h  → run on its own sbatch with --time=14:00:00

set -euo pipefail

VARIANT="${1:?missing arg: domain (math|code|commonsense|finance|chat) or b2_mix}"
case "$VARIANT" in
    math|code|commonsense|finance|chat|b2_mix) ;;
    *) echo "FATAL: bad variant '$VARIANT'"; exit 1 ;;
esac
EPOCHS="${2:-3}"
RESUME_FLAG=""
if [[ "${RESUME:-0}" == "1" ]]; then
    RESUME_FLAG="--resume"
fi

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
AURORA_DRAFT_CFG="$EXP_DIR/vendor/aurora/examples/qwen3-4b-external-with-draft/draft_config.json"

if [[ "$VARIANT" == "b2_mix" ]]; then
    # Filename includes total K count produced by build_specialist_data.py
    INPUT_DATA=$(ls "$REPO_ROOT"/cache/dataset/specialist_data/onlinesd_b2_mix_*k_with_resp.jsonl 2>/dev/null | head -1)
    OUTPUT_DIR="$EXP_DIR/specialist_train_b2_mix"
else
    INPUT_DATA="$REPO_ROOT/cache/dataset/specialist_data/onlinesd_${VARIANT}_specialist_24k_with_resp.jsonl"
    OUTPUT_DIR="$EXP_DIR/specialist_train_${VARIANT}"
fi

cd "$REPO_ROOT"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
HOST=$(hostname)
if [[ "$HOST" == gpu* ]]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi
export TORCHINDUCTOR_CACHE_DIR="$REPO_ROOT/cache/compiled_kernels/${SLURM_JOB_ID:-local}_mos_${VARIANT}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

[[ -f "$AURORA_DRAFT_CFG" ]] \
    || { echo "FATAL: missing $AURORA_DRAFT_CFG"; exit 1; }
[[ -n "$INPUT_DATA" && -f "$INPUT_DATA" ]] \
    || { echo "FATAL: missing $INPUT_DATA — run tools/build_specialist_data.py + generate_responses.py first"; exit 1; }

mkdir -p "$OUTPUT_DIR"

N_SAMPLES=$(wc -l < "$INPUT_DATA")
echo "=============================================="
echo "MoS training (variant: $VARIANT)"
echo "  input:    $INPUT_DATA"
echo "  samples:  $N_SAMPLES"
echo "  epochs:   $EPOCHS"
echo "  resume:   ${RESUME:-0}"
echo "  output:   $OUTPUT_DIR"
echo "  host:     $HOST"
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
echo "MoS training ($VARIANT) done. Final epoch:"
ls -d "$OUTPUT_DIR"/epoch_*_step_* 2>/dev/null | sort -V | tail -1
