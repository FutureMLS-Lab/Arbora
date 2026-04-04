#!/bin/bash
# ============================================================================
# Bench All Checkpoints - Parallel across GPUs
# ============================================================================
# Usage: source this from experiment-specific bench_all.sh after setting:
#   OUTPUT_DIR    - path to training output (contains epoch_* dirs)
#   RESULTS_DIR   - where to save bench results
#   TARGET_MODEL  - target model path
#   EXP_NAME      - experiment name for logging
#   ROOT_DIR      - project root
#
# Each GPU benchmarks different checkpoints in parallel.
# GPU 0 → port 30000, GPU 1 → port 30001, ...
# ============================================================================

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

echo "================================================================"
echo " Bench All Checkpoints (Parallel): $EXP_NAME"
echo " Output dir: $OUTPUT_DIR"
echo " Results dir: $RESULTS_DIR"
echo " GPUs available: $NUM_GPUS"
echo " Start: $(date)"
echo "================================================================"

mkdir -p $RESULTS_DIR

# Copy benchmark data to expected locations
cp -f ${ROOT_DIR}/mtbench.jsonl ${ROOT_DIR}/benchmarks/mtbench.jsonl 2>/dev/null
cp -f ${ROOT_DIR}/cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

# Collect valid checkpoints (sorted by step)
CHECKPOINTS=()
for CKPT_DIR in $(ls -d ${OUTPUT_DIR}/epoch_* 2>/dev/null | sort -t_ -k4,4n); do
    CKPT_NAME=$(basename $CKPT_DIR)
    # Skip if no config.json
    if [ ! -f "$CKPT_DIR/config.json" ]; then
        echo "Skipping $CKPT_NAME (no config.json)"
        continue
    fi
    # Skip if already benched
    if ls ${RESULTS_DIR}/${CKPT_NAME}_results_*.jsonl 1>/dev/null 2>&1; then
        echo "Skipping $CKPT_NAME (already benched)"
        continue
    fi
    CHECKPOINTS+=("$CKPT_DIR")
done

TOTAL=${#CHECKPOINTS[@]}
echo "Checkpoints to bench: $TOTAL"

if [ $TOTAL -eq 0 ]; then
    echo "Nothing to bench. Done."
    exit 0
fi

# ── Function: bench one checkpoint on one GPU ──
bench_one() {
    local GPU_ID=$1
    local CKPT_DIR=$2
    local PORT=$((30000 + GPU_ID))
    local CKPT_NAME=$(basename $CKPT_DIR)

    echo "[GPU $GPU_ID] Starting: $CKPT_NAME (port $PORT)"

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
        2>&1 | sed "s/^/[GPU $GPU_ID] /"

    echo "[GPU $GPU_ID] Done: $CKPT_NAME"
}

# ── Dispatch checkpoints to GPUs in waves ──
IDX=0
while [ $IDX -lt $TOTAL ]; do
    PIDS=()
    WAVE_SIZE=$(( TOTAL - IDX < NUM_GPUS ? TOTAL - IDX : NUM_GPUS ))

    echo ""
    echo "================================================================"
    echo " Wave: checkpoints $((IDX+1))-$((IDX+WAVE_SIZE)) / $TOTAL"
    echo " Time: $(date)"
    echo "================================================================"

    for GPU_ID in $(seq 0 $((WAVE_SIZE - 1))); do
        CKPT_IDX=$((IDX + GPU_ID))
        bench_one $GPU_ID "${CHECKPOINTS[$CKPT_IDX]}" &
        PIDS+=($!)
    done

    # Wait for all GPUs in this wave to finish
    for PID in "${PIDS[@]}"; do
        wait $PID
    done

    IDX=$((IDX + WAVE_SIZE))
done

echo ""
echo "================================================================"
echo " All benchmarks complete: $(date)"
echo " Results in: $RESULTS_DIR"
echo " Total checkpoints benched: $TOTAL"
echo "================================================================"
ls -lh $RESULTS_DIR/
