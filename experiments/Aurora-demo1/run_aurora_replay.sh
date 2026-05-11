#!/bin/bash
#SBATCH --job-name=aurora_phase8_replay
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase8_replay_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase8_replay_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 8: Replay-mitigation traffic shape (RQ3 algorithmic intervention).
#
# Schedule = sequential 10 segs + 5 inserted mini-replay slots after each
# round-1 domain. See README §11 for full design.
#
# TRAFFIC_SEQ (15 segments):
#   round1: math, replay_after_math, code, replay_after_code,
#           commonsense, replay_after_commonsense, finance,
#           replay_after_finance, chat, replay_after_chat
#   round2: math, code, commonsense, finance, chat
#
# Replay segments draw from each domain's pool [48K:50K] held-out tail
# (zero overlap with round1+round2 segments). 400 reqs per prior domain
# per replay slot. Built by tools/build_replay_segments.py.
#
# Total reqs: 240K (10×24K base) + 6K replay = 246K (~10h on Qwen3-4B / H200).
#
# Direct comparison target: Phase 6 sequential job 81622 (Qwen3-4B / seed=42 /
# 240K reqs / 9.58h). ONLY difference = +5 replay slots → mitigation Δ.
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_replay.sh full 42

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase8_replay}"

# 15-segment TRAFFIC_SEQ. Order matches README §11.1.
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

# Replay segments have variable sizes (400 / 800 / 1200 / 1600 / 2000 reqs),
# smaller than base segments' PER_SEGMENT=24000. Set AURORA_ALLOW_SHORT_SEGS=1
# so _run_aurora_core.sh's seg_lines guard accepts them and overrides
# NUM_SAMPLES per segment to send all available reqs (not 24K).
# This is opt-in backward-compat; Phase 6/7 don't set it and behave identically.
export AURORA_ALLOW_SHORT_SEGS=1

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# Phase 8 uses default Qwen3-4B target (no TARGET=llama3.1-8b).
# AURORA_SEGMENTS_DIR points to replay-mitigation segments, NOT default.
export AURORA_SEGMENTS_DIR="${AURORA_SEGMENTS_DIR:-$REPO_ROOT/cache/dataset/aurora_segments_replay}"

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
