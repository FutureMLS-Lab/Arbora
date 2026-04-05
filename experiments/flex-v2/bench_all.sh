#!/bin/bash
#SBATCH --job-name=bench-flex-v2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=88
#SBATCH --mem=900G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/flex-v2/logs/bench_%j.log
#SBATCH --error=experiments/flex-v2/logs/bench_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

OUTPUT_DIR="./outputs/qwen3-4b-eagle3-flex-v2"
RESULTS_DIR="./experiments/flex-v2/results"
TARGET_MODEL="Qwen/Qwen3-4B"
EXP_NAME="flex-v2"

source scripts/bench_all_core.sh
