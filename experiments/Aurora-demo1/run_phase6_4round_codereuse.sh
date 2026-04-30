#!/bin/bash
#SBATCH --job-name=aurora_phase6_4round_codereuse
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
# DFT band calculations) leave 72 CPU + plenty of RAM.
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase6_4round_codereuse_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase6_4round_codereuse_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 6: ONE Aurora online run with 4-round, code-anchored traffic shape.
#
# Init draft:  RANDOM (Aurora scratch mode; AL starts at ~1.0 like the
#              reference figure)
# Traffic:     20 segments = 4 rounds × 5 segments/round.
#              EVERY round's `code` slot reads round1/code.jsonl
#              (code is locked as a fixed "anchor"). The other four
#              domains alternate between round1/* and round2/*
#              prompts — round-3 / round-4 replay the round-1 / round-2
#              prompt paths exactly. Tests whether anchoring code
#              produces forgetting characteristics distinct from the
#              standard sequential run.
# Per-segment: NUM_SAMPLES=$PER_SEGMENT to send_requests.sh
# Trainer:     stays alive across all 20 segments
# Snapshots:   save_interval default 500 (full) / 100 (smoke); override via
#              SAVE_INTERVAL env var.
# Per-request AL trace: SGLang --log-requests-level 2 (patched in by core wrapper)
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh smoke 42  # ~1-2h smoke
#   sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 42   # ~30h full
#
# CAVEAT (code domain): code prompts are identical across all 4 exposures,
# so post-hoc gains in `peak_code_R{r}` for r > 1 reflect saturation /
# over-fit on the SAME prompts, not generalization to fresh code data.
# The forgetting_metrics_4round.py output flags this in a separate section.
#
# Defaults if PER_SEGMENT unset:
#   - smoke: 1000 requests/segment (~10 min/segment, ~3-4h total)
#   - full:  24000 requests/segment (~1.5h/segment, ~30h total)

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase6_4round_codereuse}"

# Traffic sequence: 4 rounds × 5 segments. All four `code` slots map to
# round1/code.jsonl (code is the anchor). math/commonsense/finance/chat
# alternate between round1/* and round2/* — round-3/round-4 replay
# round-1/round-2 paths. Total 20 segments × $PER_SEGMENT requests.
TRAFFIC_SEQ="round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round1/code round2/commonsense round2/finance round2/chat \
             round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round1/code round2/commonsense round2/finance round2/chat"

# PER_SEGMENT and SAVE_INTERVAL are env-overridable. The MODE default only
# kicks in when the env var is unset.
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
