#!/bin/bash
#SBATCH --job-name=aurora_ablate_accumulate
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=24:00:00
# Note (2026-05-08): with draft_accumulation_steps=8, each "Training: Xstep"
# log line covers 8 micro-batches → ~13s/step on Qwen 4B (vs ~1s/step at
# accumulate=1). 6 segs × 24K reqs × 32 reqs/opt-step = 750 opt-steps/seg
# × 13s ≈ 2.7h/seg. 6 segs ≈ 16h total. 12h was insufficient — bumped
# to 24h. First job (90274) used 12h limit and was expected to time out
# at seg 4/5; data still useful for headline drop comparison (segs 0-2).
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_ablate_accumulate_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_ablate_accumulate_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Reviewer roadmap §5.8.4 Variant B: gradient-accumulation engineering ablation.
#
# Hypothesis: forgetting magnitude survives changes in engineering hyperparams.
# Variant A (control) = existing Phase 6 codetwice with draft_accumulation_steps=1
# (per-step weight update, default Aurora behavior).
# Variant B (this run) = same setup but draft_accumulation_steps=8, so each
# weight update integrates 8 micro-batches → effectively per-batch update.
#
# If A and B produce similar isolation drop magnitude (Fig 15 ratio ±50%),
# forgetting is NOT a "Aurora's per-step update is buggy" engineering artifact.
#
# Comparable to phase6_codetwice_seed42 (control, already in repo):
#   sequential drop_btw = +0.022 (within-noise)
#   isolation drop ratio for codetwice vs 4round = 18×
#
# Setup matches Phase 6 codetwice exactly:
#   - Qwen3-4B target, EAGLE3 draft, random init (no DRAFT_MODEL preload)
#   - 6 segments: math → code → code → commonsense → finance → chat
#   - 24K reqs/segment = 144K total
#   - seed=42, save_interval=500
#   - ONLY DIFF: draft_accumulation_steps=8 instead of 1
#
# Walltime estimate: same as Phase 6 codetwice (~6h Qwen, ~10h Llama equivalents).
# accumulation_steps=8 doesn't slow training itself — the dispatch_batch_size
# is unchanged, just the optimizer.step() frequency is reduced 8×.
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_ablate_accumulate.sh smoke 42
#   sbatch experiments/Aurora-demo1/run_aurora_ablate_accumulate.sh full 42

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-ablate_accumulate8_codetwice}"

# Same TRAFFIC_SEQ as Phase 6 codetwice for direct A/B comparison.
TRAFFIC_SEQ="round1/math round1/code round1/code round1/commonsense round1/finance round1/chat"

if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

# THE KEY ABLATION KNOB: gradient accumulation = 8 micro-batches per
# optimizer.step(). Aurora reads this as training.draft_accumulation_steps
# from config. We pass it via AURORA_EXTRA_OVERRIDES so _run_aurora_core.sh
# adds it to the Hydra-style override list.
export AURORA_EXTRA_OVERRIDES="training.draft_accumulation_steps=8"

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
