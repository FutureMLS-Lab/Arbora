#!/bin/bash
# End-to-end fair comparison: train routed 3-stage AND baseline LlamaForCausalLMEagle3
# on the SAME data with the SAME total step budget, then run the side-by-side eval.
#
# Knobs (env-overridable):
#   STAGE1_STEPS, STAGE2_STEPS, STAGE3_STEPS — routed per-stage budgets
#   The baseline runs for (STAGE1_STEPS + STAGE2_STEPS + STAGE3_STEPS) total steps so
#   that both models see the same number of optimizer updates on the same data pool.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-0.6B}"
ROUTED_CFG="${ROUTED_CFG:-$REPO_ROOT/configs/qwen3-0.6b-routed-eagle3.json}"
BASELINE_CFG="${BASELINE_CFG:-$REPO_ROOT/configs/qwen3-0.6b-baseline-eagle3.json}"

# Use the real-data set we built (5K samples; 1K per domain)
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/experiments/Aurora-demo1/cache/routed_eagle3_real}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_ROOT/aurora_baseline_round1_shuffled.jsonl}"
DOMAINS_ROOT="${DOMAINS_ROOT:-$DATA_ROOT/aurora_segments_train}"
EVAL_DIR="${EVAL_DIR:-$DATA_ROOT/aurora_segments_eval}"

CKPT_BASE="${CKPT_BASE:-$REPO_ROOT/experiments/Aurora-demo1/checkpoints}"
ROUTED_S1_DIR="$CKPT_BASE/routed_eagle3_stage1"
ROUTED_S2_DIR="$CKPT_BASE/routed_eagle3_stage2"
ROUTED_S3_DIR="$CKPT_BASE/routed_eagle3_stage3"
BASELINE_DIR="$CKPT_BASE/baseline_eagle3"
EVAL_OUT="${EVAL_OUT:-$REPO_ROOT/experiments/Aurora-demo1/figures/routed_vs_baseline_eval}"

STAGE1_STEPS="${STAGE1_STEPS:-1500}"
STAGE2_STEPS="${STAGE2_STEPS:-1000}"
STAGE3_STEPS="${STAGE3_STEPS:-1500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_LEN="${MAX_LEN:-512}"
WANDB_PROJECT="${WANDB_PROJECT:-domain-shift-forgetting}"

BASELINE_STEPS="${BASELINE_STEPS:-$((STAGE1_STEPS + STAGE2_STEPS + STAGE3_STEPS))}"

# Epoch counts must be large enough that the inner step counter (max_num_steps)
# is the binding constraint, not the outer epoch loop. Default to a generous
# fallback derived from steps. 5000 rows / bs=2 = 2500 batches per epoch; round up.
EPOCHS_ROUTED="${EPOCHS_ROUTED:-$(( (STAGE3_STEPS + 2499) / 2500 + 1 ))}"
EPOCHS_BASELINE="${EPOCHS_BASELINE:-$(( (BASELINE_STEPS + 2499) / 2500 + 1 ))}"

# Pick python: explicit $PY env wins, else specforge conda env, else default.
PY="${PY:-}"
if [[ -z "$PY" ]] && [[ -x /home/charlie/miniconda3/envs/specforge/bin/python ]]; then
    PY=/home/charlie/miniconda3/envs/specforge/bin/python
fi
PY="${PY:-python}"

cd "$REPO_ROOT"

echo "===================================================================="
echo "Routed vs Baseline — fair comparison run"
echo "  target:        $TARGET_MODEL"
echo "  train data:    $TRAIN_DATA"
echo "  domains:       $DOMAINS_ROOT"
echo "  eval:          $EVAL_DIR"
echo "  routed budget: S1=$STAGE1_STEPS  S2=$STAGE2_STEPS  S3=$STAGE3_STEPS  (total=$BASELINE_STEPS)"
echo "  baseline:      $BASELINE_STEPS steps"
echo "===================================================================="

# --- 1. Routed Stage 1 ---
echo "==== STAGE 1 (routed) ===="
"$PY" scripts/train_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$ROUTED_CFG" \
    --training-stage 1 \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$ROUTED_S1_DIR" \
    --num-epochs "$EPOCHS_ROUTED" --batch-size "$BATCH_SIZE" --max-length "$MAX_LEN" \
    --max-num-steps "$STAGE1_STEPS" --learning-rate 1e-4 \
    --log-interval 50 \
    --wandb-project "$WANDB_PROJECT" --wandb-run-name "routed_eagle3_stage1"

S1_CKPT=$(ls -d "$ROUTED_S1_DIR"/epoch_*_step_* | sort -V | tail -1)/training_state.pt

# --- 2. Routed Stage 2 ---
echo "==== STAGE 2 (routed) ===="
"$PY" scripts/train_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$ROUTED_CFG" \
    --training-stage 2 \
    --domains-root "$DOMAINS_ROOT" \
    --init-from-ckpt "$S1_CKPT" \
    --output-dir "$ROUTED_S2_DIR" \
    --num-epochs "$EPOCHS_ROUTED" --batch-size "$BATCH_SIZE" --max-length "$MAX_LEN" \
    --max-num-steps "$STAGE2_STEPS" --learning-rate 5e-4 \
    --log-interval 50 \
    --wandb-project "$WANDB_PROJECT" --wandb-run-name "routed_eagle3_stage2"

S2_CKPT=$(ls -d "$ROUTED_S2_DIR"/epoch_*_step_* | sort -V | tail -1)/training_state.pt

# --- 3. Routed Stage 3 ---
echo "==== STAGE 3 (routed) ===="
"$PY" scripts/train_routed.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$ROUTED_CFG" \
    --training-stage 3 \
    --domains-root "$DOMAINS_ROOT" \
    --init-from-ckpt "$S2_CKPT" \
    --output-dir "$ROUTED_S3_DIR" \
    --num-epochs "$EPOCHS_ROUTED" --batch-size "$BATCH_SIZE" --max-length "$MAX_LEN" \
    --max-num-steps "$STAGE3_STEPS" --learning-rate 1e-4 \
    --log-interval 50 \
    --wandb-project "$WANDB_PROJECT" --wandb-run-name "routed_eagle3_stage3"

S3_CKPT=$(ls -d "$ROUTED_S3_DIR"/epoch_*_step_* | sort -V | tail -1)/training_state.pt

# --- 4. Baseline (same data + same total token budget) ---
echo "==== BASELINE ===="
"$PY" scripts/train_baseline.py \
    --target-model-path "$TARGET_MODEL" \
    --draft-model-config "$BASELINE_CFG" \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$BASELINE_DIR" \
    --num-epochs "$EPOCHS_BASELINE" --batch-size "$BATCH_SIZE" --max-length "$MAX_LEN" \
    --max-num-steps "$BASELINE_STEPS" --learning-rate 1e-4 \
    --log-interval 50 \
    --wandb-project "$WANDB_PROJECT" --wandb-run-name "baseline_eagle3"

B_CKPT=$(ls -d "$BASELINE_DIR"/epoch_*_step_* | sort -V | tail -1)/training_state.pt

# --- 5. Side-by-side eval ---
echo "==== EVAL ===="
"$PY" scripts/compare_routed_vs_baseline.py \
    --target-model-path "$TARGET_MODEL" \
    --routed-config "$ROUTED_CFG" \
    --baseline-config "$BASELINE_CFG" \
    --routed-ckpt "$S3_CKPT" \
    --baseline-ckpt "$B_CKPT" \
    --eval-dir "$EVAL_DIR" \
    --output-dir "$EVAL_OUT" \
    --max-length "$MAX_LEN" --max-samples-per-domain 64

echo
echo "==== summary.txt ===="
cat "$EVAL_OUT/summary.txt"
