#!/bin/bash
# Stage 1 — train shared_attn on 120K shuffled offline data.
#
# In Stage 1 only `shared_attn` (+ embed/fc/norms/lm_head) is trainable. The
# routed MLPs and router head are present in the model but frozen and bypassed
# in the forward path, so the EAGLE3 draft loss trains attention end-to-end.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-0.6B}"
DRAFT_CFG="${DRAFT_CFG:-$REPO_ROOT/configs/qwen3-0.6b-routed-eagle3.json}"
TRAIN_DATA="${TRAIN_DATA:-$REPO_ROOT/experiments/Aurora-demo1/cache/routed_eagle3/aurora_baseline_round1_shuffled.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/experiments/Aurora-demo1/checkpoints/routed_eagle3_stage1}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LEN="${MAX_LEN:-256}"
MAX_STEPS="${MAX_STEPS:-150}"
LR="${LR:-1e-4}"
WANDB_RUN="${WANDB_RUN:-routed_eagle3_stage1}"
WANDB_PROJECT="${WANDB_PROJECT:-domain-shift-forgetting}"

cd "$REPO_ROOT"

# Pick python: explicit $PY env wins, else specforge conda env, else default.
PY="${PY:-}"
if [[ -z "$PY" ]] && [[ -x /home/charlie/miniconda3/envs/specforge/bin/python ]]; then
    PY=/home/charlie/miniconda3/envs/specforge/bin/python
fi
PY="${PY:-python}"

echo "==== Stage 1 (attention-only) ===="
echo "  python:  $PY"
echo "  target:  $TARGET_MODEL"
echo "  draft:   $DRAFT_CFG"
echo "  data:    $TRAIN_DATA"
echo "  out:     $OUTPUT_DIR"
echo "=================================="

"$PY" scripts/train_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$DRAFT_CFG" \
    --training-stage 1 \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LEN" \
    --max-num-steps "$MAX_STEPS" \
    --learning-rate "$LR" \
    --max-grad-norm 1.0 \
    --log-interval 20 \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-run-name "$WANDB_RUN"
