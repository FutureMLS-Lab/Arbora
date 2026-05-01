#!/bin/bash
#SBATCH --job-name=aurora_snapshot_bench_phase6_codetwice
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# 16h: 45 waves × ~17 min/wave = ~12.8h real ETA (per-cell timing measured at
# 2.56s/it for SGLang EAGLE3 spec dec @ Qwen3-4B, with EVAL_N up to 400 for
# math/commonsense). Old 8h estimate was based on a 3-min/wave guess that
# didn't match current EVAL_N — see README §7.8.7.b table.
#SBATCH --time=16:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/snapshot_bench_phase6_codetwice_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/snapshot_bench_phase6_codetwice_%j.log

# Phase 6 (codetwice): bench AL on every Aurora snapshot from the
# phase6_codetwice run, on ALL 5 domain evals, 2 reps each, 8-GPU wave parallel.
#
# Aurora writes ckpts to checkpoints/<run_tag>/checkpoints/<subdir>/.
# We scan for any subdir containing config.json (Aurora's actual naming
# pattern, e.g., iter_500/, depends on version).
#
# Cell = (run_tag, iter_subdir, eval_domain, rep).
# At default save_interval=500 + 6 segments × 3000 train steps/seg = 18000
# total steps → 36 ckpts × 5 evals × 2 reps = 360 cells per run.
#   8-GPU wave: 360/8 = 45 waves × ~3min = ~2.25h, comfortably within 8h.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
CKPT_ROOT="$EXP_DIR/checkpoints"
RESULTS_ROOT="$EXP_DIR/results"
EVAL_DIR="$REPO_ROOT/cache/dataset"

EVAL_DOMAINS=(chat code commonsense finance math)
# Per-domain eval N (matches demo2 bench_matrix.sh / onlinesd:N:domain registry key)
declare -A EVAL_N=(
    [chat]=200 [code]=364 [commonsense]=400 [finance]=200 [math]=400
)

cd "$REPO_ROOT"
mkdir -p "$RESULTS_ROOT"
rm -f "$RESULTS_ROOT/failures.log"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge   # bench_eagle3 lives in specforge env
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- Sanity: eval files present ---
for d in "${EVAL_DOMAINS[@]}"; do
    f="$EVAL_DIR/onlinesd_eval_${d}.jsonl"
    [[ -f "$f" ]] || { echo "FATAL: missing eval file $f"; exit 1; }
done

# --- Discover snapshots ---
declare -a CELLS=()
for run_dir in "$CKPT_ROOT"/phase6_codetwice_seed*; do
    [[ -d "$run_dir" ]] || continue
    case "$(basename "$run_dir")" in *smoke*) continue ;; esac
    run_tag=$(basename "$run_dir")
    aurora_ckpt_root="$run_dir/checkpoints"
    if [[ ! -d "$aurora_ckpt_root" ]]; then
        echo "WARN: $aurora_ckpt_root missing for $run_tag"
        continue
    fi
    for iter_dir in "$aurora_ckpt_root"/*; do
        [[ -d "$iter_dir" && -f "$iter_dir/hf/config.json" ]] || continue
        iter_name=$(basename "$iter_dir")
        for eval_d in "${EVAL_DOMAINS[@]}"; do
            for rep in 1 2; do
                CELLS+=("$run_tag|$iter_name|$eval_d|$rep|$iter_dir/hf")
            done
        done
    done
done

NCELLS=${#CELLS[@]}
echo "Discovered $NCELLS bench cells"
[[ "$NCELLS" -gt 0 ]] || { echo "FATAL: no snapshots under $CKPT_ROOT/phase6_codetwice_seed*/checkpoints"; exit 1; }

bench_one() {
    local gpu="$1" cell="$2"
    local run_tag iter_name eval_d rep iter_dir
    IFS='|' read -r run_tag iter_name eval_d rep iter_dir <<< "$cell"
    local out_dir="$RESULTS_ROOT/$run_tag/${iter_name}__eval-${eval_d}__rep${rep}"
    mkdir -p "$out_dir"
    local n="${EVAL_N[$eval_d]}"
    [[ -n "$n" ]] || { echo "WARN: no EVAL_N for $eval_d" >&2; return 0; }
    echo "GPU=$gpu  run=$run_tag iter=$iter_name onlinesd:${n}:${eval_d} rep=$rep"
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
        --benchmark-list "onlinesd:${n}:${eval_d}" \
        --output-dir "$out_dir" \
        --name "${run_tag}__${iter_name}__${eval_d}__rep${rep}" \
        > "$EXP_DIR/logs/bench_${run_tag}_${iter_name}_${eval_d}_rep${rep}_gpu${gpu}.log" 2>&1 \
        || echo "FAIL gpu=$gpu cell=$cell" >> "$RESULTS_ROOT/failures.log"
}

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

# --- Aggregate frozen-checkpoint AL into a wide CSV ---
python "$EXP_DIR/tools/ingest_event_log.py" \
    --results-root "$RESULTS_ROOT" \
    --checkpoints-root "$CKPT_ROOT" \
    --eval-domains "${EVAL_DOMAINS[@]}" \
    --out "$RESULTS_ROOT/frozen_eval_trajectory_phase6_codetwice.csv"

echo
echo "=============================================="
echo "Snapshot bench wave done (phase6_codetwice)"
echo "  results:  $RESULTS_ROOT"
echo "  csv:      $RESULTS_ROOT/frozen_eval_trajectory_phase6_codetwice.csv"

# Hard-fail if any cells failed — silent missing cells = silent missing trajectory points.
if [[ -f "$RESULTS_ROOT/failures.log" ]]; then
    nfail=$(wc -l < "$RESULTS_ROOT/failures.log")
    echo "  failures: $RESULTS_ROOT/failures.log ($nfail entries)"
    if [[ "$nfail" -gt 0 ]]; then
        echo "FATAL: $nfail bench cell(s) failed; CSV is incomplete." >&2
        echo "       Inspect failures.log + per-cell logs in $EXP_DIR/logs/bench_*.log" >&2
        exit 1
    fi
fi
echo "=============================================="
