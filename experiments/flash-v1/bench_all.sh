#!/bin/bash
#SBATCH --job-name=bench-flash-v1
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=experiments/flash-v1/logs/bench_%j.log
#SBATCH --error=experiments/flash-v1/logs/bench_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

ROOT_DIR="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
cd $ROOT_DIR

OUTPUT_DIR="./outputs/qwen3-4b-eagle3-sharegpt"
RESULTS_DIR="./experiments/flash-v1/results"
TARGET_MODEL="Qwen/Qwen3-4B"
EXP_NAME="flash-v1"

source scripts/bench_all_core.sh
