#!/bin/bash
#SBATCH --job-name=aurora_phase7_llama_seq
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/aurora_phase7_llama_seq_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/aurora_phase7_llama_seq_%j.log
#SBATCH --chdir=/data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 7 (Llama-3.1-8B target) — sequential traffic shape replicate of Phase 3.
#
# Same 10-segment 2-round × 5-domain TRAFFIC_SEQ as Phase 6 sequential, but
# with TARGET=llama3.1-8b → _run_aurora_core.sh resolves to
# vendor/aurora/examples/llama3.1-8b-external-with-draft/ + unsloth Llama-3.1-8B
# HF snapshot. Llama EAGLE3 draft scratch random-init (matches Phase 6 protocol).
#
# Estimated walltime (Llama ~1.7× Qwen):
#   - smoke: 10 × 1K = 10K reqs, ~25-35 min
#   - full:  10 × 24K = 240K reqs, ~16-18h (single sbatch fits 3-day cap easily)
#
# Usage:
#   sbatch experiments/Aurora-demo1/run_phase7_llama_sequential.sh smoke 42
#   sbatch experiments/Aurora-demo1/run_phase7_llama_sequential.sh full 42

set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
RUN_NAME="${RUN_NAME:-phase7_llama_sequential}"

# Same 10-segment sequential traffic as Phase 3 / Phase 6. Reuses
# cache/dataset/aurora_segments/round{R}/{domain}.jsonl (data is target-agnostic;
# tokenization happens at trainer time using Llama tokenizer).
TRAFFIC_SEQ="round1/math round1/code round1/commonsense round1/finance round1/chat \
             round2/math round2/code round2/commonsense round2/finance round2/chat"

if [[ -z "${PER_SEGMENT:-}" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        PER_SEGMENT=1000
    else
        PER_SEGMENT=24000
    fi
fi

# Phase 7: select Llama-3.1-8B target (default qwen3-4b in core script preserves
# Phase 6 byte-compat).
export TARGET=llama3.1-8b

export RUN_NAME MODE SEED TRAFFIC_SEQ PER_SEGMENT
[[ -n "${SAVE_INTERVAL:-}" ]] && export SAVE_INTERVAL

# shellcheck disable=SC1091
source "$REPO_ROOT/experiments/Aurora-demo1/_run_aurora_core.sh"
run_aurora_core "$REPO_ROOT"
