#!/bin/bash
#SBATCH --job-name=prep-vocab-demo2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=1:00:00
#SBATCH --output=experiments/draft-demo2/logs/prep_vocab_%j.log
#SBATCH --error=experiments/draft-demo2/logs/prep_vocab_%j.log

# ============================================================================
# [F5 helper] Pre-compute shared vocab_mapping on mixed data, then copy to
# each of the 6 per-domain cache_key paths. CPU-heavy (tokenization) but
# specforge imports need CUDA init via yunchang — that's why it runs via
# sbatch on a GPU node rather than on the login node.
#
# Takes ~15-30 min wall (tokenize 50K with num_proc=64 + mapping gen).
# Usage:  sbatch experiments/draft-demo2/prepare_shared_vocab_mapping.sh
# Can override node: sbatch -w gpuh2001 ... (default lets SLURM pick)
# ============================================================================

set -euo pipefail

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
mkdir -p experiments/draft-demo2/logs

python experiments/draft-demo2/prepare_shared_vocab_mapping.py "$@"
