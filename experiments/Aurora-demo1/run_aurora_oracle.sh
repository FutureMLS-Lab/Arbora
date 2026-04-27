#!/bin/bash
#SBATCH --job-name=aurora_oracle
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_oracle_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_oracle_%j.log

# Phase 5: Run-Oracle — init draft = math specialist, traffic = math.
# Tests whether online RL pushes a domain-specialist higher (or hurts).

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="oracle"
INIT_DRAFT_KEY="math"

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
export RUN_NAME INIT_DRAFT_KEY MODE SEED
run_aurora_core "$REPO_ROOT"
