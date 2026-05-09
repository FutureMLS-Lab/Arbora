#!/bin/bash
#SBATCH --job-name=aurora_phase8_replay_reservoir
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase8_replay_reservoir_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase8_replay_reservoir_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 8 Variant B'-Reservoir: production-realistic replay-mitigation.
#
# Same 15-segment TRAFFIC_SEQ as Variant A (run_aurora_replay.sh), but
# replay slot content differs:
#   - Variant A: stratified per-domain held-out (assumes domain labels)
#   - Variant B'-Reservoir: uniform random sample from concat-of-seen-segs
#                          (NO domain labels needed → production-realistic)
#
# Each replay slot is sized as 1% of the cumulative-seen pool (default
# --size-ratio 0.01 in tools/build_replay_segments_reservoir.py):
# 240 / 480 / 720 / 960 / 1200 reqs after math / code / cs / fin / chat.
# Total replay budget: 3.6K reqs (vs Variant A's 6K). Slightly cheaper,
# much more realistic for unlabeled-stream production.
#
# Direct comparison target: Phase 6 sequential 81622 (no replay) AND
# Phase 8 Variant A 89372 (stratified replay) → 3-way mitigation paper §5.7
# table.
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_replay_reservoir.sh full 42

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase8_replay_reservoir}"

# Same 15-segment TRAFFIC_SEQ as Variant A; only segment dir differs.
TRAFFIC_SEQ="round1/math round1/replay_after_math \
             round1/code round1/replay_after_code \
             round1/commonsense round1/replay_after_commonsense \
             round1/finance round1/replay_after_finance \
             round1/chat round1/replay_after_chat \
             round2/math round2/code round2/commonsense round2/finance round2/chat"

if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

# Replay slots are fixed 1000 reqs each (smaller than PER_SEGMENT=24000),
# so opt into short-segment handling.
export AURORA_ALLOW_SHORT_SEGS=1

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# Reservoir variant uses its own segments dir (built by
# tools/build_replay_segments_reservoir.py).
export AURORA_SEGMENTS_DIR="${AURORA_SEGMENTS_DIR:-$REPO_ROOT/cache/dataset/aurora_segments_replay_reservoir}"

# Default Qwen3-4B target (no TARGET=llama3.1-8b).

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
