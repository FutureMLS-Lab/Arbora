#!/bin/bash
# Stage 3 — train shared_attn + 5 domain_mlps with EAGLE3 draft loss; router frozen.
#
# Loads the Stage-2 checkpoint (so router_head is trained), then freezes the
# router and trains attention + the 5 per-domain MLPs. The forward path routes
# each sample through `domain_mlps[router_logits.argmax()]` (hard routing).

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-0.6B}"
DRAFT_CFG="${DRAFT_CFG:-$REPO_ROOT/configs/qwen3-0.6b-routed-eagle3.json}"
DOMAINS_ROOT="${DOMAINS_ROOT:-$REPO_ROOT/experiments/Aurora-demo1/cache/routed_eagle3/aurora_segments_train}"
STAGE2_CKPT_DIR="${STAGE2_CKPT_DIR:-$REPO_ROOT/experiments/Aurora-demo1/checkpoints/routed_eagle3_stage2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/experiments/Aurora-demo1/checkpoints/routed_eagle3_stage3}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LEN="${MAX_LEN:-256}"
MAX_STEPS="${MAX_STEPS:-300}"
LR="${LR:-1e-4}"
WANDB_RUN="${WANDB_RUN:-routed_eagle3_stage3}"
WANDB_PROJECT="${WANDB_PROJECT:-domain-shift-forgetting}"

LATEST_STEP_DIR=$(ls -d "$STAGE2_CKPT_DIR"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
if [[ -z "$LATEST_STEP_DIR" ]]; then
    echo "FATAL: no Stage-2 checkpoint under $STAGE2_CKPT_DIR" >&2
    exit 1
fi
INIT_CKPT="$LATEST_STEP_DIR/training_state.pt"

cd "$REPO_ROOT"

PY="${PY:-}"
if [[ -z "$PY" ]] && [[ -x /home/charlie/miniconda3/envs/specforge/bin/python ]]; then
    PY=/home/charlie/miniconda3/envs/specforge/bin/python
fi
PY="${PY:-python}"

echo "==== Stage 3 (attn + per-domain MLPs) ===="
echo "  python:  $PY"
echo "  init:    $INIT_CKPT"
echo "  domains: $DOMAINS_ROOT"
echo "  out:     $OUTPUT_DIR"
echo "=========================================="

"$PY" scripts/train_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$DRAFT_CFG" \
    --training-stage 3 \
    --domains-root "$DOMAINS_ROOT" \
    --init-from-ckpt "$INIT_CKPT" \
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
