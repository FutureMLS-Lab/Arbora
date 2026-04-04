#!/bin/bash
#SBATCH --job-name=bench-flash-v2-maxlen2048
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:8
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=experiments/flash-v2-maxlen2048/logs/bench_%j.log
#SBATCH --error=experiments/flash-v2-maxlen2048/logs/bench_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

ROOT_DIR="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
cd $ROOT_DIR

OUTPUT_DIR="./outputs/flash-v2-maxlen2048"
RESULTS_DIR="./experiments/flash-v2-maxlen2048/results"
TARGET_MODEL="Qwen/Qwen3-4B"
EXP_NAME="flash-v2-maxlen2048"

source scripts/bench_all_core.sh
