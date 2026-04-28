#!/bin/bash
#SBATCH --job-name=aurora_static_refs
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/static_refs_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/static_refs_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 1: bench BOTH offline-shuffled baselines on each of the 5 onlinesd
# domain eval splits. These are the horizontal reference lines on the trajectory
# figure — plotted at the wall-clock where online completes each round.
#
# Variants benched:
#   baseline_round1    (120K shuffled, ≡ online round-1 exposure)
#   baseline_round1_2  (240K shuffled, ≡ online 2-round total exposure)
#
# Spec config (1, 5, 1, 6) — same as Aurora's run.sh defaults.
# 2 ckpts × 5 evals = 10 cells. 8-GPU wave fits in 2 waves.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
RESULTS_DIR="$EXP_DIR/results/static_refs"

VARIANTS=(${STATIC_REF_VARIANTS:-round1 round1_2})
EVAL_DOMAINS=(chat code commonsense finance math)
# demo2 onlinesd eval split sizes (matches benchmarker/onlinesd.py registry)
declare -A EVAL_N=(
    [chat]=200 [code]=364 [commonsense]=400 [finance]=200 [math]=400
)

# Locate baseline final epochs
declare -A BASELINE_DRAFT
for v in "${VARIANTS[@]}"; do
    parent="$EXP_DIR/baseline_train_${v}"
    last=$(ls -d "$parent"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
    if [[ -z "$last" || ! -f "$last/config.json" ]]; then
        echo "FATAL: no baseline_${v} draft at $parent/epoch_*_step_*" >&2
        echo "       Run: sbatch $EXP_DIR/train_baseline.sh ${v}" >&2
        exit 1
    fi
    BASELINE_DRAFT[$v]="$last"
    echo "  baseline_${v}: $last"
done

cd "$REPO_ROOT"
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR/failures.log"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
python - <<'PY'
import sys
import datasets
print(f"Python: {sys.executable}")
print(f"datasets: {datasets.__version__}")
PY
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Build cell list: 2 variants × 5 domains = 10 cells
declare -a CELLS=()
for v in "${VARIANTS[@]}"; do
    for d in "${EVAL_DOMAINS[@]}"; do
        CELLS+=("$v|$d")
    done
done
NCELLS=${#CELLS[@]}
echo "Total cells: $NCELLS"

bench_one() {
    local gpu="$1" cell="$2"
    local variant eval_d
    IFS='|' read -r variant eval_d <<< "$cell"
    local draft="${BASELINE_DRAFT[$variant]}"
    local out_dir="$RESULTS_DIR/baseline_${variant}__${eval_d}"
    mkdir -p "$out_dir"
    local n="${EVAL_N[$eval_d]}"
    [[ -n "$n" ]] || { echo "WARN: no EVAL_N for $eval_d" >&2; return 0; }
    echo "GPU=$gpu  baseline_${variant} @ onlinesd:${n}:${eval_d}"
    CUDA_VISIBLE_DEVICES="$gpu" \
    python benchmarks/bench_eagle3.py \
        --model-path Qwen/Qwen3-4B \
        --speculative-draft-model-path "$draft" \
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
        --name "baseline_${variant}__${eval_d}" \
        > "$EXP_DIR/logs/static_baseline_${variant}_${eval_d}_gpu${gpu}.log" 2>&1
}

# 8-GPU wave (2 waves to cover 10 cells)
i=0
while [[ "$i" -lt "$NCELLS" ]]; do
    PIDS=()
    PID_CELLS=()
    for g in 0 1 2 3 4 5 6 7; do
        idx=$((i + g))
        [[ "$idx" -lt "$NCELLS" ]] || break
        cell="${CELLS[$idx]}"
        bench_one "$g" "$cell" &
        PIDS+=("$!")
        PID_CELLS+=("gpu=$g cell=$cell")
    done
    for j in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$j]}"; then
            echo "FAIL ${PID_CELLS[$j]}" | tee -a "$RESULTS_DIR/failures.log" >&2
        fi
    done
    if [[ -s "$RESULTS_DIR/failures.log" ]]; then
        echo "FATAL: one or more static-ref bench cells failed:" >&2
        cat "$RESULTS_DIR/failures.log" >&2
        exit 1
    fi
    i=$((i + 8))
    echo "Wave done: $i / $NCELLS"
done

# Aggregate (handles multiple ckpts)
python "$EXP_DIR/tools/aggregate_static_refs.py" \
    --results-dir "$RESULTS_DIR" \
    --out "$RESULTS_DIR/static_refs.csv"

echo
echo "=============================================="
echo "Static refs done. CSV:"
cat "$RESULTS_DIR/static_refs.csv"
echo "=============================================="
