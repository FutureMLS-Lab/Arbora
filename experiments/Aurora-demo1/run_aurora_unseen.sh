#!/bin/bash
#SBATCH --job-name=aurora_unseen
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_unseen_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_unseen_%j.log

# Phase 3: Run-Unseen — init draft = chat (never saw math), traffic = math.
# Tests cold-start AL ramp-up.
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_aurora_unseen.sh smoke 42
#   sbatch experiments/Aurora-demo1/run_aurora_unseen.sh full 42
#   sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/run_aurora_unseen.sh full 1337

set -euo pipefail

MODE="${1:-full}"            # smoke | full
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="unseen"
INIT_DRAFT_KEY="chat"

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
export RUN_NAME INIT_DRAFT_KEY MODE SEED
run_aurora_core "$REPO_ROOT"
