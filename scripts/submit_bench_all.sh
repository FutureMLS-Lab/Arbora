#!/bin/bash
# ============================================================================
# Submit Bench Jobs - One per Checkpoint, 1 GPU each
# ============================================================================
# Usage:
#   bash scripts/submit_bench_all.sh <experiment_name>
#
# Example:
#   bash scripts/submit_bench_all.sh flash-v2
#
# This submits one SLURM job per checkpoint. SLURM auto-schedules them
# across available GPUs. N free GPUs = N checkpoints benched in parallel.
# ============================================================================

set -e

if [ -z "$1" ]; then
    echo "Usage: bash scripts/submit_bench_all.sh <experiment_name>"
    echo "Available experiments:"
    ls -d experiments/*/bench_all.sh 2>/dev/null | sed 's|experiments/||;s|/bench_all.sh||' | sed 's/^/  /'
    exit 1
fi

EXP_NAME=$1
ROOT_DIR="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="${ROOT_DIR}/experiments/${EXP_NAME}"
BENCH_TEMPLATE="${EXP_DIR}/bench_all.sh"

if [ ! -f "$BENCH_TEMPLATE" ]; then
    echo "Error: ${BENCH_TEMPLATE} not found"
    exit 1
fi

# Read OUTPUT_DIR and RESULTS_DIR from bench_all.sh (convert to absolute)
OUTPUT_DIR_REL=$(grep "^OUTPUT_DIR=" $BENCH_TEMPLATE | sed 's/OUTPUT_DIR=//' | tr -d '"')
RESULTS_DIR_REL=$(grep "^RESULTS_DIR=" $BENCH_TEMPLATE | sed 's/RESULTS_DIR=//' | tr -d '"')
OUTPUT_DIR="${ROOT_DIR}/${OUTPUT_DIR_REL#./}"
RESULTS_DIR="${ROOT_DIR}/${RESULTS_DIR_REL#./}"

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Error: Output dir not found: $OUTPUT_DIR"
    echo "Has training completed for this experiment?"
    exit 1
fi

mkdir -p $RESULTS_DIR

echo "============================================"
echo " Experiment:  $EXP_NAME"
echo " Checkpoints: $OUTPUT_DIR"
echo " Results:     $RESULTS_DIR"
echo "============================================"
echo ""

# Collect checkpoints to bench
SUBMITTED=0
SKIPPED=0

for CKPT_DIR in $(ls -d ${OUTPUT_DIR}/epoch_* 2>/dev/null | sort -t_ -k4,4n); do
    CKPT_NAME=$(basename $CKPT_DIR)

    # Skip incomplete checkpoints
    if [ ! -f "$CKPT_DIR/config.json" ]; then
        echo "  Skip $CKPT_NAME (no config.json)"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Skip already benched
    if ls ${RESULTS_DIR}/${CKPT_NAME}_results_*.jsonl 1>/dev/null 2>&1; then
        echo "  Skip $CKPT_NAME (already benched)"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Port: use sequential number, jobs on same node get different ports
    PORT=$((31000 + SUBMITTED))

    # Submit individual bench job
    JOBID=$(sbatch --parsable \
        --job-name="bench-${CKPT_NAME}" \
        --account=hmt03 \
        --partition=h200 \
        --gres=gpu:1 \
        --time=01:00:00 \
        --output="${RESULTS_DIR}/${CKPT_NAME}_slurm.log" \
        --error="${RESULTS_DIR}/${CKPT_NAME}_slurm.log" \
        --wrap="
eval \"\$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)\"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=\$CUDA_HOME/bin:\$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd ${ROOT_DIR}

# Copy bench data to expected locations
cp -f mtbench.jsonl benchmarks/mtbench.jsonl 2>/dev/null
cp -f cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

cd benchmarks
python bench_eagle3.py \\
    --model-path Qwen/Qwen3-4B \\
    --speculative-draft-model-path ${CKPT_DIR} \\
    --speculative-algorithm EAGLE3 \\
    --speculative-num-steps 3 \\
    --speculative-eagle-topk 1 \\
    --speculative-num-draft-tokens 4 \\
    --dtype bfloat16 \\
    --port ${PORT} \\
    --tp-size 1 \\
    --config-list '4,3,1,4' \\
    --benchmark-list mtbench gsm8k math500 \\
    --output-dir ${RESULTS_DIR} \\
    --name ${CKPT_NAME}
")

    echo "  Submitted $CKPT_NAME → job $JOBID (port $PORT)"
    SUBMITTED=$((SUBMITTED + 1))
done

echo ""
echo "============================================"
echo " Submitted: $SUBMITTED jobs"
echo " Skipped:   $SKIPPED checkpoints"
echo "============================================"
echo ""
echo "Monitor:  squeue -u chuyi2024"
echo "Results:  ls $RESULTS_DIR/*.jsonl"
echo "Compare:  python scripts/compare_results.py $RESULTS_DIR"
echo "Visualize: python scripts/visualize_results.py $RESULTS_DIR"
