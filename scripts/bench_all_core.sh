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
# Automatically detects available GPUs. Each GPU benchmarks one checkpoint
# at a time. Dispatches in waves until all checkpoints are done.
# ============================================================================

# Detect GPUs available to this job (respects SLURM allocation)
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    IFS=',' read -ra GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
else
    GPU_LIST=($(seq 0 $(($(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) - 1))))
fi
NUM_GPUS=${#GPU_LIST[@]}

echo "================================================================"
echo " Bench All Checkpoints (Parallel): $EXP_NAME"
echo " Output dir:  $OUTPUT_DIR"
echo " Results dir: $RESULTS_DIR"
echo " GPUs:        $NUM_GPUS (${GPU_LIST[*]})"
echo " Start:       $(date)"
echo "================================================================"

mkdir -p $RESULTS_DIR

# Copy benchmark data to expected locations
cp -f ${ROOT_DIR}/mtbench.jsonl ${ROOT_DIR}/benchmarks/mtbench.jsonl 2>/dev/null
cp -f ${ROOT_DIR}/cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

# Collect valid checkpoints (sorted by step)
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
    ls -lh $RESULTS_DIR/ 2>/dev/null
    exit 0
fi

# ── Bench one checkpoint on one GPU ──
bench_one() {
    local REAL_GPU=$1     # actual GPU id (e.g., 0, 2, 5)
    local SLOT=$2         # logical slot for port assignment
    local CKPT_DIR=$3
    local PORT=$((30000 + SLOT))
    local CKPT_NAME=$(basename $CKPT_DIR)
    local LOG_PREFIX="[GPU${REAL_GPU}:${CKPT_NAME}]"

    echo "$LOG_PREFIX Start (port $PORT) $(date '+%H:%M:%S')"

    # Each process sees only its assigned GPU as cuda:0
    CUDA_VISIBLE_DEVICES=$REAL_GPU \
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

    local EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "$LOG_PREFIX Done $(date '+%H:%M:%S')"
    else
        echo "$LOG_PREFIX FAILED (exit $EXIT_CODE) $(date '+%H:%M:%S')"
    fi
    return $EXIT_CODE
}

# ── Dispatch in waves ──
DONE=0
WAVE=0
while [ $DONE -lt $TOTAL ]; do
    WAVE=$((WAVE + 1))
    WAVE_SIZE=$(( TOTAL - DONE < NUM_GPUS ? TOTAL - DONE : NUM_GPUS ))

    echo "── Wave $WAVE: checkpoints $((DONE+1))-$((DONE+WAVE_SIZE)) / $TOTAL  $(date '+%H:%M:%S') ──"

    PIDS=()
    for SLOT in $(seq 0 $((WAVE_SIZE - 1))); do
        CKPT_IDX=$((DONE + SLOT))
        REAL_GPU=${GPU_LIST[$SLOT]}
        bench_one $REAL_GPU $SLOT "${CHECKPOINTS[$CKPT_IDX]}" &
        PIDS+=($!)
    done

    # Wait for all in this wave
    FAIL=0
    for PID in "${PIDS[@]}"; do
        wait $PID || FAIL=$((FAIL + 1))
    done

    if [ $FAIL -gt 0 ]; then
        echo "── Wave $WAVE: $FAIL/$WAVE_SIZE failed ──"
    fi

    DONE=$((DONE + WAVE_SIZE))
done

echo ""
echo "================================================================"
echo " All benchmarks complete: $(date)"
echo " Results: $RESULTS_DIR"
echo " Total: $TOTAL checkpoints"
echo "================================================================"
echo ""
echo "Results files:"
ls -lh $RESULTS_DIR/*.jsonl 2>/dev/null
echo ""
echo "Per-checkpoint logs:"
ls -lh $RESULTS_DIR/*_bench.log 2>/dev/null
