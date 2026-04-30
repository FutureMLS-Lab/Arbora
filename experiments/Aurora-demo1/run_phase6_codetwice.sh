#!/bin/bash
#SBATCH --job-name=aurora_phase6_codetwice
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
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase6_codetwice_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase6_codetwice_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 6: ONE Aurora online run with code-double-exposure traffic shape.
#
# Init draft:  RANDOM (Aurora scratch mode; AL starts at ~1.0 like the
#              reference figure)
# Traffic:     6 segments — math → code → code → commonsense → finance → chat
#              The two `code` segments BOTH read from round1/code.jsonl
#              (same prompts back-to-back), to test whether immediate code
#              re-exposure after math gives stronger forgetting protection
#              for the downstream commonsense/finance/chat segments compared
#              to the standard sequential run.
# Per-segment: NUM_SAMPLES=$PER_SEGMENT to send_requests.sh
# Trainer:     stays alive across all 6 segments; per-step training is
#              driven by SGLang's accept/reject callback
# Snapshots:   save_interval default 500 (full) / 100 (smoke); override via
#              SAVE_INTERVAL env var.
# Per-request AL trace: SGLang --log-requests-level 2 (patched in by core wrapper)
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh smoke 42  # ~1h smoke
#   sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 42   # ~9-10h full
#   sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_phase6_codetwice.sh full 42  # rerun w/ archive
#
# Defaults if PER_SEGMENT unset:
#   - smoke: 1000 requests/segment (~10 min/segment, ~1h total)
#   - full:  24000 requests/segment (~1.5h/segment, ~9-10h total)

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase6_codetwice}"

# Traffic sequence: 6 segments, code segment appears twice back-to-back.
# Both `code` slots map to cache/dataset/aurora_segments/round1/code.jsonl —
# same prompts presented twice in a row.
TRAFFIC_SEQ="round1/math round1/code round1/code round1/commonsense round1/finance round1/chat"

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
