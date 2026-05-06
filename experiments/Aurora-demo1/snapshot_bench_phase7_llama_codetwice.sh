#!/bin/bash
#SBATCH --job-name=aurora_snapshot_bench_phase7_llama_codetwice
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# Llama-3.1-8B inference is ~1.7× Qwen3-4B per cell. Phase 6 codetwice took
# 9h09m for 360 cells; Llama equivalent projects to ~16h. 36h cap gives
# generous headroom for SGLang startup overhead + tail variance.
#SBATCH --time=36:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/snapshot_bench_phase7_llama_codetwice_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/snapshot_bench_phase7_llama_codetwice_%j.log

# Phase 7 Llama codetwice: snapshot bench wave.
#
# Mirrors snapshot_bench_phase6_codetwice.sh structure exactly. Differences:
#   - Discovers ckpts from phase7_llama_codetwice_seed*/  (vs phase6_codetwice_seed*)
#   - Loads SGLang with target = unsloth/Meta-Llama-3.1-8B-Instruct
#   - Output CSV: frozen_eval_trajectory_phase7_llama_codetwice.csv
#
# Inputs: iter_xxx/hf/{config.json, model.safetensors} produced by
#   tools/patch_eagle3_hf.py (DCP→HF, see README §7.8.7.a). The HF target id
#   below resolves to the local snapshot via HF_HUB_OFFLINE=1.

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

cd "$REPO_ROOT"
mkdir -p "$RESULTS_ROOT"
rm -f "$RESULTS_ROOT/failures_phase7_llama_codetwice.log"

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

declare -a CELLS=()
for run_dir in "$CKPT_ROOT"/phase7_llama_codetwice_seed*; do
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
        for eval_d in "${EVAL_DOMAINS[@]}"; do
            for rep in 1 2; do
                CELLS+=("$run_tag|$iter_name|$eval_d|$rep|$iter_dir/hf")
            done
        done
    done
done

NCELLS=${#CELLS[@]}
echo "Discovered $NCELLS bench cells (Llama target)"
[[ "$NCELLS" -gt 0 ]] || { echo "FATAL: no snapshots under $CKPT_ROOT/phase7_llama_codetwice_seed*/checkpoints"; exit 1; }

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
        || echo "FAIL gpu=$gpu cell=$cell" >> "$RESULTS_ROOT/failures_phase7_llama_codetwice.log"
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

python "$EXP_DIR/tools/ingest_event_log.py" \
    --results-root "$RESULTS_ROOT" \
    --checkpoints-root "$CKPT_ROOT" \
    --eval-domains "${EVAL_DOMAINS[@]}" \
    --out "$RESULTS_ROOT/frozen_eval_trajectory_phase7_llama_codetwice.csv"

echo
echo "=============================================="
echo "Snapshot bench wave done (phase7_llama_codetwice)"
echo "  results:  $RESULTS_ROOT"
echo "  csv:      $RESULTS_ROOT/frozen_eval_trajectory_phase7_llama_codetwice.csv"

if [[ -f "$RESULTS_ROOT/failures_phase7_llama_codetwice.log" ]]; then
    nfail=$(wc -l < "$RESULTS_ROOT/failures_phase7_llama_codetwice.log")
    echo "  failures: $RESULTS_ROOT/failures_phase7_llama_codetwice.log ($nfail entries)"
    if [[ "$nfail" -gt 0 ]]; then
        echo "FATAL: $nfail bench cell(s) failed; CSV is incomplete." >&2
        exit 1
    fi
fi
echo "=============================================="
