#!/bin/bash
#SBATCH --job-name=bench-flash-v2-maxlen2048
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=88
#SBATCH --mem=900G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/flash-v2-maxlen2048/logs/bench_%j.log
#SBATCH --error=experiments/flash-v2-maxlen2048/logs/bench_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

OUTPUT_DIR="./outputs/flash-v2-maxlen2048"
RESULTS_DIR="./experiments/flash-v2-maxlen2048/results"
TARGET_MODEL="Qwen/Qwen3-4B"
EXP_NAME="flash-v2-maxlen2048"

source scripts/bench_all_core.sh
