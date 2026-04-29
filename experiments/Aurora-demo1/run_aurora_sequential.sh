#!/bin/bash
#SBATCH --job-name=aurora_sequential
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
# CPU/Mem default to a coexistence-friendly footprint (72 CPUs / 1200G RAM,
# matching README §7.0.1 / §7.4 precedent). Aurora actually uses ~20–30 CPU
# threads under steady state — 72 is generous. Override only when the node
# is known-empty:
#   sbatch --cpus-per-task=192 --mem=1900G ...   # full-node, only when alone
# Reason for the default: shared partitions where other CPU-only jobs (e.g.
# DFT band calculations) leave 72 CPU + plenty of RAM. The earlier 192/1900G
# default left every Phase 4 PD with reason=Resources for ~3 days waiting
# for the other user's TimeLimit.
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_sequential_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_sequential_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 3: ONE Aurora online run with sequential domain traffic.
#
# Init draft:  RANDOM (Aurora scratch mode; AL starts at ~1.0 like the
#              reference figure)
# Traffic:     2 rounds of math → code → commonsense → finance → chat
#              = 10 segments × $PER_SEGMENT requests
# Per-segment: NUM_SAMPLES=$PER_SEGMENT to send_requests.sh
# Trainer:     stays alive across all 10 segments; per-step training is
#              driven by SGLang's accept/reject callback
# Snapshots:   save_interval default 500 (full) / 100 (smoke); override via
#              SAVE_INTERVAL env var (Phase 4 ablation uses 20 for the
#              extreme PER_SEGMENT=1000 run so each 125-step segment still
#              gets ~6 ckpts).
# Per-request AL trace: SGLang --log-requests-level 2 (patched in by core wrapper)
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42     # 1h smoke
#   sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42      # ~16h full
#   sbatch --nodelist=gpuh2002 experiments/Aurora-demo1/run_aurora_sequential.sh full 1337
#   sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_sequential.sh full 42  # rerun w/ archive
#
# Phase 4 (per-segment sweep, fixed bs=8, seed=42):
#   sbatch --export=ALL,RUN_NAME=phase4_extreme_seed42,PER_SEGMENT=1000,SAVE_INTERVAL=20 \
#       experiments/Aurora-demo1/run_aurora_sequential.sh full 42
#   sbatch --export=ALL,RUN_NAME=phase4_mid_seed42,PER_SEGMENT=8000,SAVE_INTERVAL=100 \
#       experiments/Aurora-demo1/run_aurora_sequential.sh full 42
#
# Defaults if PER_SEGMENT unset:
#   - smoke: 1000 requests/segment (~10 min/segment, ~1h total)
#   - full:  24000 requests/segment (~1.5h/segment, ~16h total)

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-sequential}"

# Traffic sequence: 2 rounds × 5 domains, math→code→commonsense→finance→chat repeated.
# Each "round{R}/{domain}" maps to cache/dataset/aurora_segments/round{R}/{domain}.jsonl.
TRAFFIC_SEQ="round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round2/code round2/commonsense round2/finance round2/chat"

# PER_SEGMENT and SAVE_INTERVAL are env-overridable. The MODE default only
# kicks in when the env var is unset, so Phase 4 can pin both via
# `--export=ALL,PER_SEGMENT=1000,SAVE_INTERVAL=20 ...` while keeping MODE=full
# (so the run_tag stays clean — no `_smoke_<jobid>` suffix).
if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
