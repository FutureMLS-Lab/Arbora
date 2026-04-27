#!/bin/bash
#SBATCH --job-name=aurora_snapshot_bench
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/snapshot_bench_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/snapshot_bench_%j.log

# Phase 6: bench AL on every Aurora snapshot, 8-GPU wave-parallel.
# Each cell: bench_eagle3 with spec config (1,5,1,6) on math500 (primary) +
# mtbench/gsm8k (secondary). Each cell repeated 2x for std/CI.
#
# Snapshots scanned from:
#   experiments/Aurora-demo1/checkpoints/{unseen,included,oracle}_seed*/iter_*/

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
CKPT_ROOT="$EXP_DIR/checkpoints"
RESULTS_ROOT="$EXP_DIR/results"
mkdir -p "$RESULTS_ROOT"

cd "$REPO_ROOT"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge   # bench_eagle3 lives in specforge env, not aurora env
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Discover snapshots: each cell = (run_dir, iter_dir, eval_name, rep)
# Aurora writes ckpts to $out_dir/checkpoints/<subdir>/.  We DO NOT match *_smoke*
# tags here — smoke runs are diagnostic only and must not pollute the trajectory.
declare -a CELLS=()
for run_dir in "$CKPT_ROOT"/{unseen,included,oracle}_seed*; do
    [[ -d "$run_dir" ]] || continue
    # safety: skip anything containing "smoke" even if seed is in the name
    case "$(basename "$run_dir")" in *smoke*) continue ;; esac
    run_tag=$(basename "$run_dir")
    aurora_ckpt_root="$run_dir/checkpoints"
    [[ -d "$aurora_ckpt_root" ]] || { echo "WARN: $aurora_ckpt_root missing for $run_tag"; continue; }
    for iter_dir in "$aurora_ckpt_root"/*; do
        [[ -d "$iter_dir" && -f "$iter_dir/config.json" ]] || continue
        iter_name=$(basename "$iter_dir")
        for eval_name in math500 mtbench gsm8k; do
            for rep in 1 2; do
                CELLS+=("$run_tag|$iter_name|$eval_name|$rep|$iter_dir")
            done
        done
    done
done

NCELLS=${#CELLS[@]}
echo "Discovered $NCELLS bench cells across runs"
[[ "$NCELLS" -gt 0 ]] || { echo "FATAL: no snapshots found under $CKPT_ROOT"; exit 1; }

bench_one() {
    local gpu="$1" cell="$2"
    local run_tag iter_name eval_name rep iter_dir
    IFS='|' read -r run_tag iter_name eval_name rep iter_dir <<< "$cell"
    local out_dir="$RESULTS_ROOT/$run_tag/${iter_name}__${eval_name}__rep${rep}"
    mkdir -p "$out_dir"
    echo "GPU=$gpu  run=$run_tag iter=$iter_name eval=$eval_name rep=$rep"
    CUDA_VISIBLE_DEVICES="$gpu" \
    python benchmarks/bench_eagle3.py \
        --model-path Qwen/Qwen3-4B \
        --speculative-draft-model-path "$iter_dir" \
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
        --name "${run_tag}__${iter_name}__${eval_name}__rep${rep}" \
        > "$EXP_DIR/logs/bench_${run_tag}_${iter_name}_${eval_name}_rep${rep}_gpu${gpu}.log" 2>&1 \
        || echo "FAIL gpu=$gpu cell=$cell" >> "$RESULTS_ROOT/failures.log"
}

# Wave loop: 8 cells per wave, GPU 0..7. Use `wait pid || true` to avoid one bad cell aborting the wave.
i=0
while [[ "$i" -lt "$NCELLS" ]]; do
    PIDS=()
    for g in 0 1 2 3 4 5 6 7; do
        idx=$((i + g))
        [[ "$idx" -lt "$NCELLS" ]] || break
        bench_one "$g" "${CELLS[$idx]}" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || true; done
    i=$((i + 8))
    echo "Wave done: $i / $NCELLS"
done

# Aggregate to a wide CSV joined with run_meta + event_log
python "$EXP_DIR/tools/ingest_event_log.py" \
    --results-root "$RESULTS_ROOT" \
    --checkpoints-root "$CKPT_ROOT" \
    --out "$RESULTS_ROOT/al_trajectory.csv"

echo
echo "=============================================="
echo "Snapshot bench wave done."
echo "  results:  $RESULTS_ROOT"
echo "  csv:      $RESULTS_ROOT/al_trajectory.csv"
[[ -f "$RESULTS_ROOT/failures.log" ]] && echo "  failures: $RESULTS_ROOT/failures.log ($(wc -l < $RESULTS_ROOT/failures.log) entries)"
echo "=============================================="
