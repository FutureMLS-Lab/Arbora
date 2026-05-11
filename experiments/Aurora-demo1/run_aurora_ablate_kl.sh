#!/bin/bash
#SBATCH --job-name=aurora_ablate_l2reg
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_ablate_l2reg_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_ablate_l2reg_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Reviewer roadmap §5.8.4 Variant C: L2 weight decay regularization.
# (Renamed from "+KL anchor" — L2-to-zero via AdamW weight_decay is the
# minimum-viable regularizer that captures the engineering-defense intent.
# Snapshot-frozen-ref + KL forward-pass design in KL_REGULARIZATION_DESIGN.md
# was deferred — adds 80 LOC + 30-50% compute. L2 anchor is 5 LOC + 0
# compute overhead.)
#
# Trainer-side change (commit pending):
#   - aurora/config/train_config.py: + `weight_decay: float = 0.0` field
#   - aurora/training/eagle3_trainer.py: pass weight_decay to BF16Optimizer
#     (which already supports it via AdamW)
#
# This run sets training.weight_decay=0.01, which adds AdamW weight decay
# anchored to zero — a mild "don't let weights drift too far" regularizer.
#
# Same TRAFFIC_SEQ + setup as Phase 6 codetwice + Variant B (ablate_accumulate8):
#   - Qwen3-4B target, EAGLE3 draft, random init
#   - 6 segments: math → code → code → commonsense → finance → chat
#   - 24K reqs/segment = 144K total
#   - seed=42, save_interval=500
#
# Compare drop_btw against Variant A (control +0.022) and Variant B
# (+0.028 / accumulate=8). If Variant C drop reduced (e.g., +0.005-0.015),
# weight decay is a viable cheap mitigation.
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_ablate_kl.sh smoke 42
#   sbatch experiments/Aurora-demo1/run_aurora_ablate_kl.sh full 42

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-ablate_l2reg_codetwice}"

# Same TRAFFIC_SEQ as Phase 6 codetwice / Variant B for direct A/B/C comparison.
TRAFFIC_SEQ="round1/math round1/code round1/code round1/commonsense round1/finance round1/chat"

if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

# THE KEY ABLATION KNOB: AdamW weight decay = 0.01.
# Aurora's BF16Optimizer routes this to torch.optim.AdamW(weight_decay=...).
# Trainer config field added by trainer-side patch (commit pending).
# Lambda choice rationale: 0.01 is a standard AdamW default; smaller (0.001)
# would be too weak, larger (0.1) would prevent learning entirely.
export AURORA_EXTRA_OVERRIDES="training.weight_decay=0.01"

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
