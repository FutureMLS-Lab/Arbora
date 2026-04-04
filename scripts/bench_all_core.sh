#!/bin/bash
# ============================================================================
# Bench All Checkpoints - Reusable Core
# ============================================================================
# Usage: source this from experiment-specific bench_all.sh after setting:
#   OUTPUT_DIR    - path to training output (contains epoch_* dirs)
#   RESULTS_DIR   - where to save bench results
#   TARGET_MODEL  - target model path
#   EXP_NAME      - experiment name for logging
# ============================================================================

echo "================================================================"
echo " Bench All Checkpoints: $EXP_NAME"
echo " Output dir: $OUTPUT_DIR"
echo " Results dir: $RESULTS_DIR"
echo " Start: $(date)"
echo "================================================================"

mkdir -p $RESULTS_DIR

# Copy benchmark data to expected locations
cp -f ${ROOT_DIR}/mtbench.jsonl ${ROOT_DIR}/benchmarks/mtbench.jsonl 2>/dev/null
cp -f ${ROOT_DIR}/cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

# Sort checkpoints by step number
CHECKPOINTS=$(ls -d ${OUTPUT_DIR}/epoch_* 2>/dev/null | sort -t_ -k4,4n)
TOTAL=$(echo "$CHECKPOINTS" | wc -l)
COUNT=0

for CKPT_DIR in $CHECKPOINTS; do
    CKPT_NAME=$(basename $CKPT_DIR)
    COUNT=$((COUNT + 1))

    # Skip if no config.json (incomplete checkpoint)
    if [ ! -f "$CKPT_DIR/config.json" ]; then
        echo "[$COUNT/$TOTAL] Skipping $CKPT_NAME (no config.json)"
        continue
    fi

    # Skip if already benched
    if ls ${RESULTS_DIR}/${CKPT_NAME}_results_*.jsonl 1>/dev/null 2>&1; then
        echo "[$COUNT/$TOTAL] Skipping $CKPT_NAME (already benched)"
        continue
    fi

    echo ""
    echo "================================================================"
    echo " [$COUNT/$TOTAL] Benchmarking: $CKPT_NAME"
    echo " Time: $(date)"
    echo "================================================================"

    cd ${ROOT_DIR}/benchmarks
    python bench_eagle3.py \
        --model-path $TARGET_MODEL \
        --speculative-draft-model-path $CKPT_DIR \
        --speculative-algorithm EAGLE3 \
        --speculative-num-steps 3 \
        --speculative-eagle-topk 1 \
        --speculative-num-draft-tokens 4 \
        --dtype bfloat16 \
        --port 30000 \
        --tp-size 1 \
        --config-list "4,3,1,4" \
        --benchmark-list mtbench gsm8k math500 \
        --output-dir $RESULTS_DIR \
        --name $CKPT_NAME
    cd ${ROOT_DIR}

    echo "[$COUNT/$TOTAL] Done: $CKPT_NAME"
done

echo ""
echo "================================================================"
echo " All benchmarks complete: $(date)"
echo " Results in: $RESULTS_DIR"
echo "================================================================"
ls -lh $RESULTS_DIR/
