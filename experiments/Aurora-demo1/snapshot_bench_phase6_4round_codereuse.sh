#!/bin/bash
#SBATCH --job-name=aurora_snapshot_bench_phase6_4round_codereuse
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# 60h: 150 waves × ~17 min/wave ≈ 42.5h ETA + ~17h headroom. Same per-cell
# timing as codetwice (2.56s/it on Qwen3-4B EAGLE3); 4round just has 3.3×
# more ckpts (~120 vs 36). See README §7.8.7.b for the cell-timing table.
#SBATCH --time=60:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/snapshot_bench_phase6_4round_codereuse_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/snapshot_bench_phase6_4round_codereuse_%j.log

# Phase 6 4round_codereuse: snapshot bench wave.
#
# - Cells = ~120 ckpts × 5 eval domains × 2 reps = 1200, 8-GPU wave-parallel
#   (150 waves; wave time = max cell time).
# - Inputs: iter_xxx/hf/{config.json, model.safetensors} produced by
#   tools/patch_eagle3_hf.py (DCP→HF, see README §7.8.7.a). Do NOT use
#   vendor/aurora/tools/convert_to_hf.py — its no-prune mode drops
#   t2d/d2t and breaks SGLang's vocab-size assertion.
# - Output: results/frozen_eval_trajectory_phase6_4round_codereuse.csv
#   (ckpt × eval × rep wide table, ingested by tools/ingest_event_log.py).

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
for run_dir in "$CKPT_ROOT"/phase6_4round_codereuse_seed*; do
    [[ -d "$run_dir" ]] || continue
    case "$(basename "$run_dir")" in *smoke*) continue ;; esac
    run_tag=$(basename "$run_dir")
    aurora_ckpt_root="$run_dir/checkpoints"
    if [[ ! -d "$aurora_ckpt_root" ]]; then
        echo "WARN: $aurora_ckpt_root missing for $run_tag"
        continue
    fi
    # Fail-fast: every iter_* dir must have hf/ converted (patch_eagle3_hf.py).
    # Without this, a partial DCP→HF conversion silently produces an incomplete
    # bench wave and a truncated frozen_eval_trajectory.csv.
    unconverted=()
    for iter_dir in "$aurora_ckpt_root"/iter_*; do
        [[ -d "$iter_dir" ]] || continue
        [[ -f "$iter_dir/hf/config.json" ]] || unconverted+=("$(basename "$iter_dir")")
    done
    if [[ ${#unconverted[@]} -gt 0 ]]; then
        echo "FATAL: ${#unconverted[@]} ckpt(s) in $run_tag are missing hf/ conversion:" >&2
        printf '  %s\n' "${unconverted[@]}" >&2
        echo "Run: python tools/patch_eagle3_hf.py --run-dir $run_dir" >&2
        exit 1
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
[[ "$NCELLS" -gt 0 ]] || { echo "FATAL: no snapshots under $CKPT_ROOT/phase6_4round_codereuse_seed*/checkpoints"; exit 1; }

bench_one() {
    local gpu="$1" cell="$2"
    local run_tag iter_name eval_d rep iter_dir
    IFS='|' read -r run_tag iter_name eval_d rep iter_dir <<< "$cell"
    local out_dir="$RESULTS_ROOT/$run_tag/${iter_name}__eval-${eval_d}__rep${rep}"
    mkdir -p "$out_dir"
    local n="${EVAL_N[$eval_d]}"
    [[ -n "$n" ]] || { echo "WARN: no EVAL_N for $eval_d" >&2; return 0; }
    echo "GPU=$gpu  run=$run_tag iter=$iter_name onlinesd:${n}:${eval_d} rep=$rep"
    # Per-GPU port isolation (Phase 7 audit, see snapshot_bench_phase7_*.sh
    # comments). Phase 6 didn't hit collisions (Qwen loads in ~10s, Llama
    # ~30s; longer load = bigger collision window). Patched defensively for
    # any re-run.
    CUDA_VISIBLE_DEVICES="$gpu" \
    MASTER_PORT=$((40000 + gpu * 1000)) \
    NCCL_PORT_OVERRIDE=$((50000 + gpu * 100)) \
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
    --out "$RESULTS_ROOT/frozen_eval_trajectory_phase6_4round_codereuse.csv"

echo
echo "=============================================="
echo "Snapshot bench wave done (phase6_4round_codereuse)"
echo "  results:  $RESULTS_ROOT"
echo "  csv:      $RESULTS_ROOT/frozen_eval_trajectory_phase6_4round_codereuse.csv"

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
