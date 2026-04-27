#!/bin/bash
#SBATCH --job-name=aurora_included
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_included_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_included_%j.log

# Phase 4: Run-Included — init draft = mixed (saw 10K math), traffic = math.
# Tests warm-start AL trajectory.

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="included"
INIT_DRAFT_KEY="mixed"

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
export RUN_NAME INIT_DRAFT_KEY MODE SEED
run_aurora_core "$REPO_ROOT"
