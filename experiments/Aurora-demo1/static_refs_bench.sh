#!/bin/bash
#SBATCH --job-name=aurora_static_refs
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/static_refs_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/static_refs_%j.log

# Phase 1: bench the offline-pretrained shuffle multi-domain BASELINE draft
# on each of the 5 onlinesd domain eval splits. Output is the source for the
# horizontal reference lines drawn in the trajectory figure.
#
# Spec config (1, 5, 1, 6) — same as Aurora's run.sh defaults.
# Single-GPU bench per cell, 5 cells (one per eval domain), 8-GPU wave fits in 1 wave.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
RESULTS_DIR="$EXP_DIR/results/static_refs"
EVAL_DIR="$REPO_ROOT/cache/dataset"

# The Phase 0.5 baseline draft. Pick the final epoch of the latest train output.
BASELINE_PARENT="$EXP_DIR/baseline_train"
BASELINE_DRAFT=$(ls -d "$BASELINE_PARENT"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)

if [[ -z "$BASELINE_DRAFT" || ! -f "$BASELINE_DRAFT/config.json" ]]; then
    echo "FATAL: no baseline draft under $BASELINE_PARENT/epoch_*_step_*" >&2
    echo "       Run sbatch $EXP_DIR/train_baseline.sh first." >&2
    exit 1
fi

EVAL_DOMAINS=(chat code commonsense finance math)
# Match demo2's onlinesd eval split sizes (see experiments/draft-demo2/bench_matrix.sh)
declare -A EVAL_N=(
    [chat]=200 [code]=364 [commonsense]=400 [finance]=200 [math]=400
)

cd "$REPO_ROOT"
mkdir -p "$RESULTS_DIR"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=============================================="
echo "Static refs bench"
echo "  baseline draft: $BASELINE_DRAFT"
echo "  eval domains:   ${EVAL_DOMAINS[*]}"
echo "=============================================="

bench_one() {
    local gpu="$1" eval_d="$2"
    local out_dir="$RESULTS_DIR/baseline__${eval_d}"
    mkdir -p "$out_dir"
    local n="${EVAL_N[$eval_d]}"
    [[ -n "$n" ]] || { echo "WARN: no EVAL_N for $eval_d" >&2; return 0; }
    echo "GPU=$gpu  baseline @ onlinesd:${n}:${eval_d}"
    CUDA_VISIBLE_DEVICES="$gpu" \
    python benchmarks/bench_eagle3.py \
        --model-path Qwen/Qwen3-4B \
        --speculative-draft-model-path "$BASELINE_DRAFT" \
        --speculative-algorithm EAGLE3 \
        --speculative-num-steps 5 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 6 \
        --dtype bfloat16 \
        --port $((31000 + gpu)) \
        --tp-size 1 \
        --config-list "1,5,1,6" \
        --benchmark-list "onlinesd:${n}:${eval_d}" \
        --output-dir "$out_dir" \
        --name "baseline__${eval_d}" \
        > "$EXP_DIR/logs/static_baseline_${eval_d}_gpu${gpu}.log" 2>&1 \
        || echo "FAIL gpu=$gpu eval=$eval_d" >> "$RESULTS_DIR/failures.log"
}

# 5 cells fits in 1 wave (GPU 0..4)
PIDS=()
for g in 0 1 2 3 4; do
    [[ "$g" -lt "${#EVAL_DOMAINS[@]}" ]] || break
    bench_one "$g" "${EVAL_DOMAINS[$g]}" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

# Aggregate
python "$EXP_DIR/tools/aggregate_static_refs.py" \
    --results-dir "$RESULTS_DIR" \
    --out "$RESULTS_DIR/static_refs.csv"

echo
echo "=============================================="
echo "Static refs done. CSV:"
cat "$RESULTS_DIR/static_refs.csv"
echo "=============================================="
