#!/bin/bash
# ============================================================================
# Bench All Checkpoints - 4 GPU Parallel, Single SLURM Job
# ============================================================================
# Usage: source this from experiment-specific bench_all.sh after setting:
#   OUTPUT_DIR    - path to training output (contains epoch_* dirs)
#   RESULTS_DIR   - path to save bench results
#   TARGET_MODEL  - target model path
#   EXP_NAME      - experiment name for logging
# ============================================================================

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

# ── Bench one checkpoint on one GPU ──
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
        --config-list "4,3,1,4" \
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

# ── Dispatch in waves of NUM_GPUS ──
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
echo " Total: $TOTAL checkpoints"
echo "================================================================"
ls -lh $RESULTS_DIR/*.jsonl 2>/dev/null
