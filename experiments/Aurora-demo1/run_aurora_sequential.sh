#!/bin/bash
#SBATCH --job-name=aurora_sequential
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_sequential_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_sequential_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 3: ONE Aurora online run with sequential domain traffic.
#
# Init draft:  RANDOM (Aurora scratch mode; AL starts at ~1.0 like the
#              reference figure)
# Traffic:     2 rounds of math → code → commonsense → finance → chat
#              = 10 segments × 24K requests = 240K serving requests
# Per-segment: 24K serving requests (NUM_SAMPLES=24K to send_requests.sh)
# Trainer:     stays alive across all 10 segments; per-step training is
#              driven by SGLang's accept/reject callback
# Snapshots:   save_interval=500 → ~50 snapshots in the run
# Per-request AL trace: SGLang --log-requests-level 2 (patched in by core wrapper)
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42     # 1h smoke
#   sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42      # ~5h full
#   sbatch --nodelist=gpuh2002 experiments/Aurora-demo1/run_aurora_sequential.sh full 1337
#   sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_sequential.sh full 42  # rerun w/ archive
#
# Smoke override:
#   - Per-segment cut to 1000 requests (~10 min per segment, ~1h total)

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-sequential}"

# Traffic sequence: 2 rounds × 5 domains, math→code→commonsense→finance→chat repeated.
# Each "round{R}/{domain}" maps to cache/dataset/aurora_segments/round{R}/{domain}.jsonl.
TRAFFIC_SEQ="round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round2/code round2/commonsense round2/finance round2/chat"

if [[ "$MODE" == "smoke" ]]; then
    PER_SEGMENT=1000
else
    PER_SEGMENT=24000
fi

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
