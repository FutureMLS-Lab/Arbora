#!/bin/bash
#SBATCH --job-name=mos_bench
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=60:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/mos_bench_%x_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/mos_bench_%x_%j.log

# §6 MoS-Oracle / B2 bench on §4.2 sequential 240K traffic.
#
# For each (variant × domain) cell:
#   Load the relevant frozen draft into SGLang and spec-decode round1/X +
#   round2/X (= 48K reqs per domain). Per-domain AL + trajectory aggregated
#   into one results CSV.
#
# Variants:
#   mos_oracle  → 5 specialist drafts (one per domain), each runs only on its
#                 own domain's 48K. Aggregate = MoS-Oracle 240K mean AL.
#   b2_mix      → 1 frozen pretrained-on-all draft, runs on each domain's 48K
#                 separately, aggregate = B2 240K mean AL (per-domain breakdown
#                 included for fair comparison vs MoS-Oracle).
#
# Pre-req: train_specialist.sh has produced final ckpts for the variant:
#   mos_oracle: experiments/Aurora-demo1/specialist_train_<domain>/epoch_*_step_*/hf/
#   b2_mix:     experiments/Aurora-demo1/specialist_train_b2_mix/epoch_*_step_*/hf/
#
# Walltime: ~5h per variant on 8 H200 (5 domain × 48K reqs ≈ 6h linear / 8 GPU
#           parallel ≈ 1.5h actual cell processing + 30 min server warmup).
#
# Usage:
#   sbatch experiments/Aurora-demo1/bench_mos.sh mos_oracle
#   sbatch experiments/Aurora-demo1/bench_mos.sh b2_mix

set -euo pipefail

VARIANT="${1:?missing arg: mos_oracle | b2_mix}"
case "$VARIANT" in
    mos_oracle|b2_mix) ;;
    *) echo "FATAL: bad variant '$VARIANT'"; exit 1 ;;
esac

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
RESULTS_ROOT="$EXP_DIR/results/mos_bench_${VARIANT}"
SEG_DIR="$REPO_ROOT/cache/dataset/aurora_segments"

DOMAINS=(math code commonsense finance chat)

cd "$REPO_ROOT"
mkdir -p "$RESULTS_ROOT"
rm -f "$RESULTS_ROOT/failures.log"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- Resolve final ckpt per (variant, domain) ---
# mos_oracle: specialist_train_<domain>/epoch_*_step_*/hf  (5 distinct ckpts)
# b2_mix:     specialist_train_b2_mix/epoch_*_step_*/hf    (1 ckpt for all 5 domains)
declare -A DRAFT_DIR

resolve_final_ckpt() {
    # SpecForge train_eagle3.py writes config.json + model.safetensors directly
    # under epoch_<E>_step_<S>/ (no /hf/ subdir, unlike Aurora online ckpts).
    local out_dir="$1"
    [[ -d "$out_dir" ]] || return 1
    local final
    final=$(ls -d "$out_dir"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
    [[ -d "$final" && -f "$final/config.json" && -f "$final/model.safetensors" ]] \
        || return 1
    echo "$final"
}

if [[ "$VARIANT" == "mos_oracle" ]]; then
    for d in "${DOMAINS[@]}"; do
        ck=$(resolve_final_ckpt "$EXP_DIR/specialist_train_${d}") \
            || { echo "FATAL: no final HF ckpt for specialist $d under $EXP_DIR/specialist_train_${d}/" >&2; exit 1; }
        DRAFT_DIR[$d]="$ck"
        echo "[ok] specialist $d → $ck"
    done
else
    ck=$(resolve_final_ckpt "$EXP_DIR/specialist_train_b2_mix") \
        || { echo "FATAL: no final HF ckpt for b2_mix under $EXP_DIR/specialist_train_b2_mix/" >&2; exit 1; }
    for d in "${DOMAINS[@]}"; do
        DRAFT_DIR[$d]="$ck"
    done
    echo "[ok] b2_mix (shared across all domains) → $ck"
fi

# --- Build cell list: (domain × round × rep) ---
# Each cell runs the specialist's frozen draft on round{1,2}/X.jsonl (24K reqs each).
# Output dir: $RESULTS_ROOT/<domain>__<round>__rep<r>/
declare -a CELLS=()
for d in "${DOMAINS[@]}"; do
    for r in 1 2; do
        prompt_file="$SEG_DIR/round${r}/${d}.jsonl"
        [[ -f "$prompt_file" ]] || { echo "FATAL: missing $prompt_file" >&2; exit 1; }
        for rep in 1 2; do
            CELLS+=("$d|round${r}|$rep|$prompt_file|${DRAFT_DIR[$d]}")
        done
    done
done

NCELLS=${#CELLS[@]}
echo "Discovered $NCELLS bench cells (5 domain × 2 round × 2 rep)"

bench_one() {
    local gpu="$1" cell="$2"
    local d round rep prompt_file iter_dir
    IFS='|' read -r d round rep prompt_file iter_dir <<< "$cell"
    local out_dir="$RESULTS_ROOT/${d}__${round}__rep${rep}"
    mkdir -p "$out_dir"
    # Skip cell if results JSON already exists (resume after TIMEOUT).
    if ls "$out_dir"/*_results_*.jsonl >/dev/null 2>&1; then
        echo "GPU=$gpu  SKIP (already done): ${d} ${round} rep=${rep}"
        return 0
    fi
    # Pre-flight ckpt existence assertion. Guards against mid-bench external
    # deletion (cf. 94641 incident 2026-05-12 02:15-02:31 where 12 cells wasted
    # 17min each on missing-config OSError). Fail fast instead.
    if [[ ! -f "$iter_dir/config.json" || ! -f "$iter_dir/model.safetensors" ]]; then
        echo "FATAL gpu=$gpu cell=${d}|${round}|${rep}: ckpt missing — $iter_dir" >&2
        echo "FAIL gpu=$gpu cell=${d}|${round}|${rep}|MISSING_CKPT|$iter_dir" >> "$RESULTS_ROOT/failures.log"
        return 1
    fi
    # Each domain has a fixed N reqs in round{1,2}/X.jsonl (24K). Bench takes
    # the whole jsonl as eval prompts via --benchmark-list.
    local n
    n=$(wc -l < "$prompt_file")
    echo "GPU=$gpu  ${d} ${round} rep=$rep  n=$n  draft=$iter_dir"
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
        --benchmark-list "customjsonl:${n}:${prompt_file}" \
        --output-dir "$out_dir" \
        --name "${VARIANT}__${d}__${round}__rep${rep}" \
        > "$EXP_DIR/logs/mos_bench_${VARIANT}_${d}_${round}_rep${rep}_gpu${gpu}.log" 2>&1 \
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

# --- Aggregate ---
python "$EXP_DIR/tools/aggregate_mos_bench.py" \
    --results-root "$RESULTS_ROOT" \
    --variant "$VARIANT" \
    --out "$RESULTS_ROOT/aggregate.csv"

echo
echo "=============================================="
echo "MoS bench wave done (variant: $VARIANT)"
echo "  results:  $RESULTS_ROOT"
echo "  csv:      $RESULTS_ROOT/aggregate.csv"
if [[ -f "$RESULTS_ROOT/failures.log" ]]; then
    nfail=$(wc -l < "$RESULTS_ROOT/failures.log")
    echo "  failures: $RESULTS_ROOT/failures.log ($nfail entries)"
    if [[ "$nfail" -gt 0 ]]; then
        echo "FATAL: $nfail bench cell(s) failed; CSV is incomplete." >&2
        exit 1
    fi
fi
echo "=============================================="
