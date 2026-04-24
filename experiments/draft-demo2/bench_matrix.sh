#!/bin/bash
#SBATCH --job-name=bench-draft-demo2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=4:00:00
#SBATCH --output=experiments/draft-demo2/logs/bench_%j.log
#SBATCH --error=experiments/draft-demo2/logs/bench_%j.log

# ============================================================================
# Draft Demo2: 6 × 5 accept-length matrix
# ============================================================================
# Bench each domain's FINAL checkpoint on every onlinesd eval split.
#
#   train (row) \ eval (col) -> chat, code, commonsense, finance, math
#
# Single spec config: 1,3,1,4   (BS=1, steps=3, topk=1, draft_tokens=4)
# Per-domain num_samples: chat=200, code=364, commonsense=400, finance=200, math=400
#
# Parallelism: 6 train domains × 5 eval domains = 30 cells, run 6 domains
# in parallel (one per GPU), each domain does 5 eval benchmarks in one
# bench_eagle3.py invocation (avoiding repeated server launches).
# ============================================================================

set -euo pipefail

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
# gpuh2002 can't resolve hf-mirror.com (no egress DNS on compute node). Force
# offline mode so HF uses local cache — all models were already downloaded to
# ~/.cache/huggingface during training. Also silence datasets online probes.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

ROOT_DIR=$(pwd)
TARGET_MODEL="Qwen/Qwen3-4B"
CKPT_ROOT="./experiments/draft-demo2/checkpoints"
RESULTS_DIR="./experiments/draft-demo2/results/matrix"
LOG_DIR="./experiments/draft-demo2/logs"
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

TRAIN_DOMAINS=(chat code commonsense finance math mixed mix_no_math)
# onlinesd:<num>:<domain> — num matches the eval-split size in the plan.
BENCH_LIST=(
    "onlinesd:200:chat"
    "onlinesd:364:code"
    "onlinesd:400:commonsense"
    "onlinesd:200:finance"
    "onlinesd:400:math"
)
SPEC_CFG="1,3,1,4"

# Find final ckpt for a given training domain.
# SpecForge writes checkpoints as epoch_<e>_step_<s>/ (scripts/train_eagle3.py),
# so glob exactly that pattern and sort with `sort -V` (handles any digit widths
# and any underscores in parent paths).
find_final_ckpt() {
    local domain="$1"
    local root="${CKPT_ROOT}/${domain}"
    local last=""
    for d in $(ls -d "$root"/epoch_*_step_* 2>/dev/null | sort -V); do
        [[ -f "$d/config.json" ]] && last="$d"
    done
    echo "$last"
}

bench_one_domain() {
    local GPU_ID=$1
    local TRAIN_DOMAIN=$2
    local CKPT_DIR=$3
    local PORT=$((31000 + GPU_ID))

    local TAG="train_${TRAIN_DOMAIN}"
    echo "[GPU${GPU_ID}] start  ${TAG} (ckpt=$(basename ${CKPT_DIR})) port=${PORT} @ $(date '+%H:%M:%S')"

    CUDA_VISIBLE_DEVICES=${GPU_ID} \
    python "${ROOT_DIR}/benchmarks/bench_eagle3.py" \
        --model-path "${TARGET_MODEL}" \
        --speculative-draft-model-path "${CKPT_DIR}" \
        --speculative-algorithm EAGLE3 \
        --speculative-num-steps 3 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 4 \
        --dtype bfloat16 \
        --port ${PORT} \
        --tp-size 1 \
        --config-list "${SPEC_CFG}" \
        --benchmark-list "${BENCH_LIST[@]}" \
        --output-dir "${RESULTS_DIR}" \
        --name "${TAG}" \
        > "${LOG_DIR}/bench_${TAG}.log" 2>&1

    local rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "[GPU${GPU_ID}] done   ${TAG} @ $(date '+%H:%M:%S')"
    else
        echo "[GPU${GPU_ID}] FAIL   ${TAG} (rc=${rc}) @ $(date '+%H:%M:%S')"
    fi
}

echo "================================================================"
echo " draft-demo2 bench matrix | 6 × 5 = 30 cells"
echo " spec cfg: ${SPEC_CFG}"
echo " results : ${RESULTS_DIR}"
echo " start   : $(date)"
echo "================================================================"

# Build (domain, ckpt) pairs; skip any missing final ckpt.
PAIRS=()
for d in "${TRAIN_DOMAINS[@]}"; do
    ckpt=$(find_final_ckpt "$d")
    if [[ -z "$ckpt" ]]; then
        echo "[warn] no final ckpt for domain '$d' under ${CKPT_ROOT}/${d}, skip"
        continue
    fi
    PAIRS+=("${d}|${ckpt}")
done

# Dispatch 1 GPU per (domain, ckpt) pair (up to 8 GPUs; we have 6 domains).
PIDS=()
idx=0
for pair in "${PAIRS[@]}"; do
    d="${pair%%|*}"
    c="${pair##*|}"
    bench_one_domain ${idx} "${d}" "${c}" &
    PIDS+=($!)
    idx=$((idx + 1))
done

for pid in "${PIDS[@]}"; do
    wait "$pid" || true
done

echo "================================================================"
echo " bench matrix done | $(date)"
ls -lh "${RESULTS_DIR}"/*.jsonl 2>/dev/null || true
echo "================================================================"
