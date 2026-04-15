#!/bin/bash
# ============================================================================
# draft-demo1: 一键生成全部实验结果
# ============================================================================
# Usage: bash experiments/draft-demo1/run_analysis.sh <train_jobid>
# Example: bash experiments/draft-demo1/run_analysis.sh 68314
# ============================================================================

set -e
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

TRAIN_JOBID=${1:?"Usage: $0 <train_jobid>"}
EXP_DIR="experiments/draft-demo1"
TRAIN_LOG="${EXP_DIR}/logs/train_${TRAIN_JOBID}.log"
RESULTS_DIR="${EXP_DIR}/results"
FIGURES_DIR="${EXP_DIR}/figures"

mkdir -p $FIGURES_DIR

echo "================================================================"
echo " draft-demo1 Analysis"
echo " Train log: $TRAIN_LOG"
echo " Results:   $RESULTS_DIR"
echo " Figures:   $FIGURES_DIR"
echo "================================================================"

# 1. 训练曲线 (平均 acc/loss)
echo ""
echo "── Step 1: Training curves ──"
python ${EXP_DIR}/parse_train_acc.py $TRAIN_LOG -o $FIGURES_DIR

# 2. Benchmark 可视化 (accept_length, throughput, speedup, tradeoff)
echo ""
echo "── Step 2: Benchmark visualizations ──"
python ${EXP_DIR}/visualize_results.py $RESULTS_DIR -o $FIGURES_DIR

# 3. Benchmark 对比表
echo ""
echo "── Step 3: Benchmark comparison table ──"
python ${EXP_DIR}/compare_results.py $RESULTS_DIR

# 4. 列出所有产出
echo ""
echo "── All figures ──"
ls -lh $FIGURES_DIR/
