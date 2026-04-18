#!/bin/bash
#SBATCH --job-name=bench-draft-demo1
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=16:00:00
#SBATCH --output=experiments/draft-demo1/logs/bench_%j.log
#SBATCH --error=experiments/draft-demo1/logs/bench_%j.log

# ============================================================================
# Benchmark draft-demo1
# ============================================================================
# Test different draft token counts to show speculative decoding tradeoff:
#   1,0,0,0  = target-only baseline (只跑一次，结果与 checkpoint 无关)
#   1,3,1,4  = 4 draft tokens (标准)
#   1,5,1,6  = 6 draft tokens
#   1,7,1,8  = 8 draft tokens
#
# ~9 checkpoints, 8 GPU parallel
# ============================================================================

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

OUTPUT_DIR="./outputs/qwen3-4b-eagle3-draft-demo1-v2"
RESULTS_DIR="./experiments/draft-demo1/results"
TARGET_MODEL="Qwen/Qwen3-4B"
EXP_NAME="draft-demo1"

ROOT_DIR="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

echo "================================================================"
echo " Bench All Checkpoints: $EXP_NAME"
echo " Checkpoints: $OUTPUT_DIR"
echo " Results:     $RESULTS_DIR"
echo " GPUs:        $NUM_GPUS"
echo " Start:       $(date)"
echo "================================================================"

mkdir -p $RESULTS_DIR

# Copy bench data
cp -f ${ROOT_DIR}/mtbench.jsonl ${ROOT_DIR}/benchmarks/mtbench.jsonl 2>/dev/null
cp -f ${ROOT_DIR}/cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

# Collect valid checkpoints
CHECKPOINTS=()
for CKPT_DIR in $(ls -d ${OUTPUT_DIR}/epoch_* 2>/dev/null | sort -t_ -k4,4n); do
    CKPT_NAME=$(basename $CKPT_DIR)
    if [ ! -f "$CKPT_DIR/config.json" ]; then
        echo "Skip $CKPT_NAME (no config.json)"
        continue
    fi
    if ls ${RESULTS_DIR}/${CKPT_NAME}_results_*.jsonl 1>/dev/null 2>&1; then
        echo "Skip $CKPT_NAME (already benched)"
        continue
    fi
    CHECKPOINTS+=("$CKPT_DIR")
done

TOTAL=${#CHECKPOINTS[@]}
echo "Checkpoints to bench: $TOTAL"
echo ""

if [ $TOTAL -eq 0 ]; then
    echo "Nothing to bench."
    ls -lh $RESULTS_DIR/*.jsonl 2>/dev/null
    exit 0
fi

# ── Step 1: Run baseline (1,0,0,0) once on first checkpoint ──
# Baseline result is independent of draft checkpoint (target-only, no draft loaded)
BASELINE_CKPT="${CHECKPOINTS[0]}"
BASELINE_NAME=$(basename $BASELINE_CKPT)
echo "── Baseline: running 1,0,0,0 on $BASELINE_NAME (GPU 0) ──"

CUDA_VISIBLE_DEVICES=0 \
python ${ROOT_DIR}/benchmarks/bench_eagle3.py \
    --model-path $TARGET_MODEL \
    --speculative-draft-model-path $BASELINE_CKPT \
    --speculative-algorithm EAGLE3 \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 \
    --port 31000 \
    --tp-size 1 \
    --config-list "1,0,0,0" \
    --benchmark-list mtbench gsm8k math500 \
    --output-dir $RESULTS_DIR \
    --name baseline \
    > ${RESULTS_DIR}/baseline_bench.log 2>&1

echo "── Baseline done ──"

# ── Step 2: Run speculative configs on all checkpoints (8 GPU parallel) ──
bench_one() {
    local GPU_ID=$1
    local CKPT_DIR=$2
    local PORT=$((31000 + GPU_ID))
    local CKPT_NAME=$(basename $CKPT_DIR)

    echo "[GPU$GPU_ID] Start $CKPT_NAME (port $PORT) $(date '+%H:%M:%S')"

    CUDA_VISIBLE_DEVICES=$GPU_ID \
    python ${ROOT_DIR}/benchmarks/bench_eagle3.py \
        --model-path $TARGET_MODEL \
        --speculative-draft-model-path $CKPT_DIR \
        --speculative-algorithm EAGLE3 \
        --speculative-num-steps 3 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 4 \
        --dtype bfloat16 \
        --port $PORT \
        --tp-size 1 \
        --config-list "1,3,1,4" "1,5,1,6" "1,7,1,8" \
        --benchmark-list mtbench gsm8k math500 \
        --output-dir $RESULTS_DIR \
        --name $CKPT_NAME \
        > ${RESULTS_DIR}/${CKPT_NAME}_bench.log 2>&1

    if [ $? -eq 0 ]; then
        echo "[GPU$GPU_ID] Done $CKPT_NAME $(date '+%H:%M:%S')"
    else
        echo "[GPU$GPU_ID] FAILED $CKPT_NAME $(date '+%H:%M:%S')"
    fi
}

# Dispatch in waves
DONE=0
WAVE=0
while [ $DONE -lt $TOTAL ]; do
    WAVE=$((WAVE + 1))
    WAVE_SIZE=$(( TOTAL - DONE < NUM_GPUS ? TOTAL - DONE : NUM_GPUS ))

    echo "── Wave $WAVE: ckpt $((DONE+1))-$((DONE+WAVE_SIZE)) / $TOTAL  $(date '+%H:%M:%S') ──"

    PIDS=()
    for SLOT in $(seq 0 $((WAVE_SIZE - 1))); do
        bench_one $SLOT "${CHECKPOINTS[$((DONE + SLOT))]}" &
        PIDS+=($!)
    done

    for PID in "${PIDS[@]}"; do
        wait $PID
    done

    DONE=$((DONE + WAVE_SIZE))
done

echo ""
echo "================================================================"
echo " All benchmarks complete: $(date)"
echo " Results: $RESULTS_DIR"
echo " Total: $TOTAL checkpoints + 1 baseline"
echo "================================================================"
ls -lh $RESULTS_DIR/*.jsonl 2>/dev/null
