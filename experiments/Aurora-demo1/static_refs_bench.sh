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

# Phase 1: bench static AL of init_drafts/{chat,mixed,math} on math500/mtbench/gsm8k
# at Aurora's spec config (1, 5, 1, 6) — replaces stale demo2 numbers (which used (1,3,1,4)).
# 8-GPU wave: 9 cells (3 ckpts × 3 evals) packed into 2 waves.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
RESULTS_DIR="$EXP_DIR/results/static_refs"
LINK_ROOT="$EXP_DIR/init_drafts"

cd "$REPO_ROOT"
mkdir -p "$RESULTS_DIR"

# --- Env (compute-node, force HF offline; specforge env has bench_eagle3) ---
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CKPTS=("chat" "mixed" "math")
EVALS=("math500" "mtbench" "gsm8k")

# Cell list: 9 cells total; assign to 8 GPUs in 2 waves (8 + 1).
declare -a CELLS=()
for c in "${CKPTS[@]}"; do
    for e in "${EVALS[@]}"; do
        CELLS+=("$c|$e")
    done
done
echo "Total cells: ${#CELLS[@]}"

bench_one() {
    local gpu="$1" cell="$2"
    local ckpt eval_name
    IFS='|' read -r ckpt eval_name <<< "$cell"
    local draft_path="$LINK_ROOT/$ckpt"
    local out_dir="$RESULTS_DIR/${ckpt}__${eval_name}"
    mkdir -p "$out_dir"
    if [[ ! -d "$draft_path" ]]; then
        echo "WARN: GPU=$gpu missing draft $draft_path; skip" >&2
        return 0
    fi
    echo "GPU=$gpu cell=$cell starting"
    CUDA_VISIBLE_DEVICES="$gpu" \
    python benchmarks/bench_eagle3.py \
        --model-path Qwen/Qwen3-4B \
        --speculative-draft-model-path "$draft_path" \
        --speculative-algorithm EAGLE3 \
        --speculative-num-steps 5 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 6 \
        --dtype bfloat16 \
        --port $((31000 + gpu)) \
        --tp-size 1 \
        --config-list "1,5,1,6" \
        --benchmark-list "$eval_name" \
        --output-dir "$out_dir" \
        --name "${ckpt}__${eval_name}" \
        > "$EXP_DIR/logs/static_${ckpt}__${eval_name}_gpu${gpu}.log" 2>&1 \
        || echo "FAIL gpu=$gpu cell=$cell" >> "$RESULTS_DIR/failures.log"
}

# Wave 1: cells 0..7 → GPU 0..7
PIDS=()
for g in 0 1 2 3 4 5 6 7; do
    [[ "$g" -lt "${#CELLS[@]}" ]] || break
    bench_one "$g" "${CELLS[$g]}" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

# Wave 2: remaining cells (cell 8 = ${CKPTS[2]} | ${EVALS[2]} = math|gsm8k)
PIDS=()
for i in 8 9 10 11 12 13 14 15; do
    [[ "$i" -lt "${#CELLS[@]}" ]] || break
    g=$((i - 8))
    bench_one "$g" "${CELLS[$i]}" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

# --- Aggregate into static_refs.csv ---
python "$EXP_DIR/tools/aggregate_static_refs.py" \
    --results-dir "$RESULTS_DIR" \
    --out "$RESULTS_DIR/static_refs.csv"

echo
echo "=============================================="
echo "Static refs done. Output:"
cat "$RESULTS_DIR/static_refs.csv"
echo "=============================================="
