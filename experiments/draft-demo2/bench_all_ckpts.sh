#!/bin/bash
#SBATCH --job-name=bench-draft-demo2-allck
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=8:00:00
#SBATCH --output=experiments/draft-demo2/logs/bench_allck_%j.log
#SBATCH --error=experiments/draft-demo2/logs/bench_allck_%j.log

# ============================================================================
# Bench ALL checkpoints (epoch 0..5 × 6 domains × 5 eval) = 180 cells.
# Convergence curve: accept_length vs training step, per (train_domain, eval).
# Writes under results/matrix-all/train_<d>_epoch_<e>_results_<ts>.jsonl.
# Distinct output dir so bench_matrix.sh's 30-cell matrix is untouched.
# ============================================================================

set -euo pipefail

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

ROOT_DIR=$(pwd)
TARGET_MODEL="Qwen/Qwen3-4B"
CKPT_ROOT="./experiments/draft-demo2/checkpoints"
RESULTS_DIR="./experiments/draft-demo2/results/matrix-all"
LOG_DIR="./experiments/draft-demo2/logs"
mkdir -p "$RESULTS_DIR" "$LOG_DIR"
# Truncate failure manifest at start — otherwise historical failures from
# previous runs accumulate and pollute this-run statistics.
: > "${LOG_DIR}/bench_all_ckpts_failures.log"

TRAIN_DOMAINS=(chat code commonsense finance math mixed mix_no_math)
BENCH_LIST=(
    "onlinesd:200:chat"
    "onlinesd:364:code"
    "onlinesd:400:commonsense"
    "onlinesd:200:finance"
    "onlinesd:400:math"
)
SPEC_CFG="1,3,1,4"
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

# Build full list of (train_domain, ckpt_path, epoch_tag) triples.
JOBS=()
for d in "${TRAIN_DOMAINS[@]}"; do
    for c in $(ls -d "${CKPT_ROOT}/${d}"/epoch_*_step_* 2>/dev/null | sort -V); do
        [[ -f "$c/config.json" ]] || continue
        epoch_tag=$(basename "$c")    # e.g. epoch_3_step_9375
        JOBS+=("${d}|${c}|${epoch_tag}")
    done
done
echo "================================================================"
echo " bench all ckpts | ${#JOBS[@]} (domain, ckpt) pairs × 5 eval = $(( ${#JOBS[@]} * 5 )) cells"
echo " GPUs=${NUM_GPUS}  results=${RESULTS_DIR}  start=$(date)"
echo "================================================================"

bench_one() {
    local GPU_ID=$1
    local TRAIN=$2
    local CKPT=$3
    local TAG=$4
    local PORT=$((31000 + GPU_ID))
    local NAME="train_${TRAIN}_${TAG}"

    # Skip if already benched
    if ls "${RESULTS_DIR}/${NAME}_results_"*.jsonl 1>/dev/null 2>&1; then
        echo "[GPU${GPU_ID}] skip ${NAME} (exists)"
        return 0
    fi

    echo "[GPU${GPU_ID}] start ${NAME} port=${PORT} @ $(date '+%H:%M:%S')"
    # [F4 codex fix] Use `if python ... ; then ... else ... fi` so that
    # under `set -e` in the parent script we still record failed cells
    # rather than exiting the whole wave on the first bad ckpt.
    if CUDA_VISIBLE_DEVICES=${GPU_ID} \
        python "${ROOT_DIR}/benchmarks/bench_eagle3.py" \
            --model-path "${TARGET_MODEL}" \
            --speculative-draft-model-path "${CKPT}" \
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
            --name "${NAME}" \
            > "${LOG_DIR}/bench_${NAME}.log" 2>&1
    then
        echo "[GPU${GPU_ID}] done  ${NAME} @ $(date '+%H:%M:%S')"
    else
        rc=$?
        echo "[GPU${GPU_ID}] FAIL  ${NAME} (rc=${rc}) — see ${LOG_DIR}/bench_${NAME}.log"
        # Append to a single failure manifest so users can see all failed
        # cells at once at end of run.
        echo "${NAME}  rc=${rc}  $(date '+%Y-%m-%d %H:%M:%S')" \
            >> "${LOG_DIR}/bench_all_ckpts_failures.log"
    fi
}

# Dispatch in waves of NUM_GPUS
i=0
wave=0
while [[ $i -lt ${#JOBS[@]} ]]; do
    wave=$((wave + 1))
    echo "── wave $wave  $(date '+%H:%M:%S') ──"
    PIDS=()
    for g in $(seq 0 $((NUM_GPUS - 1))); do
        idx=$((i + g))
        [[ $idx -ge ${#JOBS[@]} ]] && break
        IFS='|' read -r T C TAG <<< "${JOBS[$idx]}"
        bench_one "$g" "$T" "$C" "$TAG" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || true; done
    i=$((i + NUM_GPUS))
done

echo "================================================================"
echo " bench all ckpts done | $(date)"
n_expected=${#JOBS[@]}
n_done=$(ls ${RESULTS_DIR}/*.jsonl 2>/dev/null | wc -l)
n_failed=$(wc -l < "${LOG_DIR}/bench_all_ckpts_failures.log" 2>/dev/null || echo 0)
echo "expected=${n_expected}  done=${n_done}  failed=${n_failed}"
if [[ ${n_failed} -gt 0 ]]; then
    echo ""
    echo "--- FAILED cells ---"
    cat "${LOG_DIR}/bench_all_ckpts_failures.log"
fi
echo "================================================================"
