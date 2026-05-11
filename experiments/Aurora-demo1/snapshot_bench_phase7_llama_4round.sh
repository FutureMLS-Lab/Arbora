#!/bin/bash
#SBATCH --job-name=aurora_snapshot_bench_phase7_llama_4round
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# Llama 4round bench projection: 1200 cells × ~4.4s/cell (Llama 1.7×) = ~88
# minutes per wave × 150 waves ≈ 53h, exceeds 72h soft cap with no headroom.
# To stay safe, split into 2 sbatch jobs via FILTER_ITER_MIN / FILTER_ITER_MAX
# env vars (see usage below). Each half ~600 cells, ~30h with headroom.
# 36h SLURM cap is enough for one half.
#SBATCH --time=36:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/snapshot_bench_phase7_llama_4round_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/snapshot_bench_phase7_llama_4round_%j.log

# Phase 7 Llama 4round_codereuse: snapshot bench wave (split-capable).
#
# Cells = ~120 ckpts × 5 eval domains × 2 reps = 1200, 8-GPU wave-parallel.
# Llama target = unsloth/Meta-Llama-3.1-8B-Instruct.
# Output CSV: frozen_eval_trajectory_phase7_llama_4round.csv (merged across halves).
#
# Split usage:
#   # Half 1: iter ≤ MID (find MID with: ls iter_*/ | sort -t_ -k2 -n | head -n NCKPTS/2)
#   sbatch --export=ALL,FILTER_ITER_MAX=4500 \
#       experiments/Aurora-demo1/snapshot_bench_phase7_llama_4round.sh
#
#   # Half 2: iter > MID
#   sbatch --export=ALL,FILTER_ITER_MIN=4501 \
#       experiments/Aurora-demo1/snapshot_bench_phase7_llama_4round.sh
#
# After both halves finish, merge CSVs:
#   python -c "import pandas as pd; \
#     a=pd.read_csv('frozen_eval_trajectory_phase7_llama_4round.h1.csv'); \
#     b=pd.read_csv('frozen_eval_trajectory_phase7_llama_4round.h2.csv'); \
#     pd.concat([a,b]).to_csv('frozen_eval_trajectory_phase7_llama_4round.csv', index=False)"

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
CKPT_ROOT="$EXP_DIR/checkpoints"
RESULTS_ROOT="$EXP_DIR/results"
EVAL_DIR="$REPO_ROOT/cache/dataset"

EVAL_DOMAINS=(chat code commonsense finance math)
declare -A EVAL_N=(
    [chat]=200 [code]=364 [commonsense]=400 [finance]=200 [math]=400
)

# Optional iter-range filter for split runs. Default unset = no filter.
FILTER_ITER_MIN="${FILTER_ITER_MIN:-}"
FILTER_ITER_MAX="${FILTER_ITER_MAX:-}"
SPLIT_SUFFIX=""
if [[ -n "$FILTER_ITER_MIN" || -n "$FILTER_ITER_MAX" ]]; then
    SPLIT_SUFFIX=".min${FILTER_ITER_MIN:-0}.max${FILTER_ITER_MAX:-inf}"
    echo "Split filter active: iter in [${FILTER_ITER_MIN:-0}, ${FILTER_ITER_MAX:-∞}]"
fi

cd "$REPO_ROOT"
mkdir -p "$RESULTS_ROOT"
FAIL_LOG="$RESULTS_ROOT/failures_phase7_llama_4round${SPLIT_SUFFIX}.log"
rm -f "$FAIL_LOG"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

for d in "${EVAL_DOMAINS[@]}"; do
    f="$EVAL_DIR/onlinesd_eval_${d}.jsonl"
    [[ -f "$f" ]] || { echo "FATAL: missing eval file $f"; exit 1; }
done

# Extract iter number from "iter_<N>" basename. Returns "" if no match.
iter_num() {
    local name="$1"
    if [[ "$name" =~ ^iter_([0-9]+)$ ]]; then
        echo "${BASH_REMATCH[1]}"
    else
        echo ""
    fi
}

declare -a CELLS=()
for run_dir in "$CKPT_ROOT"/phase7_llama_4round_seed*; do
    [[ -d "$run_dir" ]] || continue
    case "$(basename "$run_dir")" in *smoke*) continue ;; esac
    run_tag=$(basename "$run_dir")
    aurora_ckpt_root="$run_dir/checkpoints"
    if [[ ! -d "$aurora_ckpt_root" ]]; then
        echo "WARN: $aurora_ckpt_root missing for $run_tag"
        continue
    fi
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
        # Apply iter range filter if set.
        # Bash treats "0028001" as octal (leading zero), but "8" is invalid in
        # octal → bash silently returns false → filter no-ops. Use 10#$N to
        # force base 10. Phase 7 bug 9 hit this on 86910 (discovered 1120
        # cells instead of 560).
        if [[ -n "$FILTER_ITER_MIN" || -n "$FILTER_ITER_MAX" ]]; then
            inum=$(iter_num "$iter_name")
            [[ -z "$inum" ]] && continue  # not iter_<N>; skip
            [[ -n "$FILTER_ITER_MIN" && $((10#$inum)) -lt $((10#$FILTER_ITER_MIN)) ]] && continue
            [[ -n "$FILTER_ITER_MAX" && $((10#$inum)) -gt $((10#$FILTER_ITER_MAX)) ]] && continue
        fi
        for eval_d in "${EVAL_DOMAINS[@]}"; do
            for rep in 1 2; do
                CELLS+=("$run_tag|$iter_name|$eval_d|$rep|$iter_dir/hf")
            done
        done
    done
done

NCELLS=${#CELLS[@]}
echo "Discovered $NCELLS bench cells (Llama target, split=$SPLIT_SUFFIX)"
[[ "$NCELLS" -gt 0 ]] || { echo "FATAL: no snapshots match filter under $CKPT_ROOT/phase7_llama_4round_seed*/checkpoints"; exit 1; }

bench_one() {
    local gpu="$1" cell="$2"
    local run_tag iter_name eval_d rep iter_dir
    IFS='|' read -r run_tag iter_name eval_d rep iter_dir <<< "$cell"
    local out_dir="$RESULTS_ROOT/$run_tag/${iter_name}__eval-${eval_d}__rep${rep}"
    mkdir -p "$out_dir"
    local n="${EVAL_N[$eval_d]}"
    [[ -n "$n" ]] || { echo "WARN: no EVAL_N for $eval_d" >&2; return 0; }
    echo "GPU=$gpu  run=$run_tag iter=$iter_name onlinesd:${n}:${eval_d} rep=$rep"
    # Per-GPU port isolation to avoid EADDRINUSE collisions when 8 sglang
    # servers boot in parallel. Phase 7 first bench wave (job 85700) hit this
    # on iter_0000501 code rep2 (port 39841 collision). Two random ports to
    # pin per process:
    #   - MASTER_PORT (torch.distributed rendezvous, inherited via os.environ)
    #   - NCCL_PORT_OVERRIDE → bench_eagle3.py forwards as sglang --nccl-port
    CUDA_VISIBLE_DEVICES="$gpu" \
    MASTER_PORT=$((40000 + gpu * 1000)) \
    NCCL_PORT_OVERRIDE=$((50000 + gpu * 100)) \
    python benchmarks/bench_eagle3.py \
        --model-path unsloth/Meta-Llama-3.1-8B-Instruct \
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
        || echo "FAIL gpu=$gpu cell=$cell" >> "$FAIL_LOG"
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

# Aggregate. If split, write CSV with split suffix; merge done outside.
OUT_CSV="$RESULTS_ROOT/frozen_eval_trajectory_phase7_llama_4round${SPLIT_SUFFIX}.csv"
python "$EXP_DIR/tools/ingest_event_log.py" \
    --results-root "$RESULTS_ROOT" \
    --checkpoints-root "$CKPT_ROOT" \
    --eval-domains "${EVAL_DOMAINS[@]}" \
    --out "$OUT_CSV"

echo
echo "=============================================="
echo "Snapshot bench wave done (phase7_llama_4round${SPLIT_SUFFIX})"
echo "  csv: $OUT_CSV"

if [[ -f "$FAIL_LOG" ]]; then
    nfail=$(wc -l < "$FAIL_LOG")
    echo "  failures: $FAIL_LOG ($nfail entries)"
    if [[ "$nfail" -gt 0 ]]; then
        echo "FATAL: $nfail bench cell(s) failed." >&2
        exit 1
    fi
fi
echo "=============================================="
