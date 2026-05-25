#!/bin/bash
# Frozen 5×5 cross-domain eval of the Stage-3 routed checkpoint.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-0.6B}"
DRAFT_CFG="${DRAFT_CFG:-$REPO_ROOT/configs/qwen3-0.6b-routed-eagle3.json}"
EVAL_DIR="${EVAL_DIR:-$REPO_ROOT/experiments/Aurora-demo1/cache/routed_eagle3/aurora_segments_eval}"
STAGE3_CKPT_DIR="${STAGE3_CKPT_DIR:-$REPO_ROOT/experiments/Aurora-demo1/checkpoints/routed_eagle3_stage3}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/experiments/Aurora-demo1/figures/routed_eagle3_eval}"
MAX_LEN="${MAX_LEN:-256}"
MAX_SAMPLES="${MAX_SAMPLES:-32}"

LATEST_STEP_DIR=$(ls -d "$STAGE3_CKPT_DIR"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
if [[ -z "$LATEST_STEP_DIR" ]]; then
    echo "FATAL: no Stage-3 checkpoint under $STAGE3_CKPT_DIR" >&2
    exit 1
fi
DRAFT_CKPT="$LATEST_STEP_DIR/training_state.pt"

cd "$REPO_ROOT"

PY="${PY:-}"
if [[ -z "$PY" ]] && [[ -x /home/charlie/miniconda3/envs/specforge/bin/python ]]; then
    PY=/home/charlie/miniconda3/envs/specforge/bin/python
fi
PY="${PY:-python}"

"$PY" scripts/bench_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$DRAFT_CFG" \
    --draft-ckpt "$DRAFT_CKPT" \
    --eval-dir "$EVAL_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --max-length "$MAX_LEN" \
    --max-samples-per-domain "$MAX_SAMPLES"
