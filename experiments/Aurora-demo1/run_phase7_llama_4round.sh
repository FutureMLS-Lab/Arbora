#!/bin/bash
#SBATCH --job-name=aurora_phase7_llama_4round
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase7_llama_4round_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase7_llama_4round_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 7 (Llama-3.1-8B target) — 4-round code-anchored traffic shape replicate
# of run_phase6_4round_codereuse.sh. Same 20-segment 4-round × 5-domain
# TRAFFIC_SEQ with code locked as fixed anchor across all 4 rounds.
#
# Walltime projection (Llama ~1.7× Qwen):
#   - smoke: 20 × 1K = 20K reqs, ~1.5-2h
#   - full:  20 × 24K = 480K reqs, ~31-33h **borderline** for 72h cap.
#     Use auto_resubmit.sh as safety net:
#       nohup bash experiments/Aurora-demo1/tools/auto_resubmit.sh \
#         experiments/Aurora-demo1/run_phase7_llama_4round.sh full 42 \
#         > /tmp/auto_resubmit_phase7_llama_4round.log 2>&1 &
#       disown
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_phase7_llama_4round.sh smoke 42
#   sbatch experiments/Aurora-demo1/run_phase7_llama_4round.sh full 42
#
# CAVEAT (code domain): code prompts are identical across all 4 exposures,
# so post-hoc gains in `peak_code_R{r}` for r > 1 reflect saturation /
# over-fit on the SAME prompts, not generalization to fresh code data.

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase7_llama_4round}"

# Same 20-segment 4-round shape as Phase 6 4round_codereuse. All four `code`
# slots map to round1/code.jsonl (anchor); other domains alternate
# round1/* and round2/*.
TRAFFIC_SEQ="round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round1/code round2/commonsense round2/finance round2/chat \
             round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round1/code round2/commonsense round2/finance round2/chat"

if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

# Phase 7: select Llama-3.1-8B target.
export TARGET=llama3.1-8b

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
