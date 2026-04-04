# SpecForge - Qwen3-4B EAGLE3 Training Guide

> Train speculative decoding draft models (EAGLE3) for Qwen3-4B on 8x H200 cluster.

## Overview

[SpecForge](https://github.com/sgl-project/SpecForge) is the SGLang team's framework for training speculative decoding models. This repo contains scripts and configs for training an **EAGLE3 draft model** for **Qwen3-4B** on the H200 GPU 集群。

**What is EAGLE3?** A speculative decoding approach where a lightweight draft model predicts upcoming tokens, and the target model verifies them in parallel. This can achieve up to **3-4x inference speedup** without changing output quality.

### Key Constraint: GPU 节点无外网

本集群 GPU 节点（gpuh2001/gpuh2002）**没有互联网访问**。所有下载操作必须在 login 节点完成：
- HuggingFace 模型/数据下载：`export HF_ENDPOINT=https://hf-mirror.com`
- GitHub 访问：用镜像 `https://ghfast.top/`

---

## Current Status

| Job ID | 实验 | 类型 | Node | 状态 |
|--------|------|------|------|------|
| 58720 | flex v1 | train | gpuh2001 | ✅ 完成 (loss=0.43, acc=90%) |
| 58728 | flash v1 | train | gpuh2002 | ✅ 完成 (loss=0.64, acc=74%) |
| 58795 | flex v1 | bench | gpuh2001 | ✅ 完成 (accept_len ~2.5) |
| 58791 | flash v2 | train | gpuh2002 | ✅ 完成 |
| 58822 | flex v2 | train | gpuh2001 | ⏳ running |
| 58979 | flash v2 | bench | gpuh2002 | ⏳ running (4 GPU 并行) |
| 58980 | flash-v2-lr1e4 | train | gpuh2001 | 🕐 排队 (等 58822) |
| 58981 | flash-v2-maxlen2048 | train | gpuh2002 | 🕐 排队 (等 58979) |

---

## Experiments

### Experiment Setup

| Item | Value |
|------|-------|
| Target Model | `Qwen/Qwen3-4B`（~8GB BF16） |
| Draft Model | EAGLE3, 1-layer LlamaForCausalLMEagle3 |
| Draft Config | `configs/qwen3-4b-eagle3.json`（hidden=2560, heads=32, kv_heads=8） |
| Dataset | ShareGPT（120K conversations, 735MB） |
| Training Mode | Online（target model generates hidden states on the fly） |
| Hardware | NVIDIA H200 141GB HBM3e |
| Chat Template | `qwen` |
| Optimizer | BF16Optimizer, cosine annealing warmup |

### Phase 1: Exploratory Training

初步探索，发现有效 batch size 对效果有显著影响。

| Version | GPUs | BS (eff) | Epochs | LR | Attention | Loss | Acc | 耗时 |
|---------|------|----------|--------|-----|-----------|------|-----|------|
| flex v1 | 7 | 2 (14) | 10 | 1e-4 | flex | **0.43** | **90%** | 9.5h |
| flash v1 | 8 | 2 (16) | 10 | 1e-4 | flash | 0.64 | 74% | 8.9h |

**发现**: flex v1 效果更好，但多个变量不同（GPU 数、BS、attention），无法归因。

**Benchmark (flex v1, epoch_9_step_86200, config 4,3,1,4):**

| Benchmark | Accept Length | Throughput (tok/s) | Accuracy |
|-----------|-------------|-------------------|----------|
| MT-Bench | 2.51 | 1495 | N/A |
| GSM8K | 2.64 | 1337 | 86.4% |
| MATH-500 | 2.20 | 1380 | 36.0% |

### Phase 2: Controlled Comparison

固定所有参数，仅改变 attention backend。

| Version | GPUs | BS (eff) | Epochs | LR | Attention | Loss | Acc | 耗时 |
|---------|------|----------|--------|-----|-----------|------|-----|------|
| flash v2 | 8 | 1 (8) | 15 | 5e-5 | **flash** | TBD | TBD | ~27h |
| flex v2 | 8 | 1 (8) | 15 | 5e-5 | **flex** | TBD | TBD | ~27h |

### Phase 3: Ablation (baseline = flash v2)

每组仅改变一个变量。

| 实验 | 控制变量 | Baseline | 实验值 | 预计耗时 |
|------|---------|----------|--------|---------|
| flash-v2-maxlen2048 | max_length | 4096 | **2048** | ~16h |
| flash-v2-lr1e4 | LR | 5e-5 | **1e-4** | ~27h |

**固定参数**: 8 GPU, BS=1 (eff=8), 15 epochs, warmup=0.015, grad_clip=0.5, save_interval=15000

### 超参数影响

| 参数 | 对时间 | 对效果 | 建议 |
|------|-------|-------|------|
| `--batch-size` | BS 大 → 快 | BS 大 → 更新少 → 可能欠拟合 | 1-2 |
| `--num-epochs` | 线性增加 | 过多会过拟合 | 10-15 |
| `--learning-rate` | 无 | 过大不稳定，过小收敛慢 | BS=8 用 5e-5，BS=14-16 用 1e-4 |
| `--max-length` | 越长越慢 | 越长学长上下文能力越好 | 4096 |

**核心公式**: `总步数 = (数据集样本数 / (GPU数 × BS)) × epochs`

---

## 1. Environment Setup

### Server Info

| Item | Value |
|------|-----|
| Login Node | **login002** |
| User | `chuyi2024` |
| SLURM Account | `hmt03` |
| Working Dir | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |
| GPU Nodes | `gpuh2001` / `gpuh2002`（8x H200, partition `h200`） |

### Setup Steps

```bash
conda activate specforge
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
export HF_ENDPOINT=https://hf-mirror.com

# 1. PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. 依赖 + SpecForge
pip install "sglang[all]==0.5.9" transformers==4.57.1 datasets accelerate pydantic wandb \
    tensorboard tqdm psutil numpy ninja packaging qwen-vl-utils==0.0.11 \
    openai-harmony yunchang setuptools pre-commit matplotlib
pip install -v . --no-deps
python scripts/check_deps.py

# 3. Flash Attention（login 下载 + GPU 编译）
git clone https://ghfast.top/https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention
cd cache/flash-attention
git -c url."https://ghfast.top/https://github.com".insteadOf="https://github.com" submodule update --init csrc/cutlass
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/build_flash_attn.sh

# 4. 数据 + 模型
python scripts/prepare_data.py --dataset sharegpt
huggingface-cli download Qwen/Qwen3-4B
python scripts/download_bench_data.py
mkdir -p cache/bench_data && cp /tmp/test.jsonl cache/bench_data/gsm8k_test.jsonl
```

## 2. Training

每个实验的脚本在 `experiments/<name>/train.sh`：

```bash
# 提交训练
sbatch experiments/<name>/train.sh

# 查看进度
squeue -u chuyi2024
tail -f experiments/<name>/logs/train_<jobid>.log

# 查看每 epoch 结果
grep "Training Epoch.*100%" experiments/<name>/logs/train_<jobid>.log
```

## 3. Benchmark & Analysis

### 提交 Bench（4 卡并行，单 SLURM job）

```bash
sbatch experiments/<name>/bench_all.sh
tail -f experiments/<name>/logs/bench_<jobid>.log
```

一个 SLURM job 申请 4 张 GPU，每张卡同时 bench 一个 checkpoint，分波次处理直到全部完成。

- 已 bench 的 checkpoint 自动跳过（断点续跑）
- 结果: `experiments/<name>/results/<checkpoint>_results_*.jsonl`
- 日志: `experiments/<name>/results/<checkpoint>_bench.log`
- 所有 bench 统一在 gpuh2002 上运行

### 查看结果

```bash
# 文本对比表
python scripts/compare_results.py experiments/<name>/results/

# 可视化（生成 figures/ 目录）
python scripts/visualize_results.py experiments/<name>/results/

# 多实验对比
python scripts/visualize_results.py \
    experiments/flash-v2/results/ \
    experiments/flex-v2/results/ \
    experiments/flash-v2-lr1e4/results/ \
    experiments/flash-v2-maxlen2048/results/ \
    -o experiments/comparison_figures/
```

### 输出图表

| 文件 | 内容 |
|------|------|
| `accept_length.png` | Accept length vs training step（3 个 benchmark） |
| `throughput.png` | Throughput vs training step |
| `accuracy.png` | Accuracy vs training step（GSM8K, MATH-500） |
| `summary.png` | 2x3 汇总，最佳 checkpoint 自动标注 |
| `summary_table.txt` | 文本对比表 |

### 指标解读

| Metric | 含义 | 目标 |
|--------|------|------|
| **Accept length** | 每次验证平均接受 token 数 ≈ 加速比 | >2.0 好，>3.0 优秀 |
| **Throughput** | token/s | 越高越好 |
| **Accuracy** | 任务正确率 | 不应因 speculative decoding 下降 |

## 4. Project Structure

```
experiments/                        # 每个实验独立目录
├── <name>/
│   ├── train.sh                   # 训练脚本
│   ├── bench_all.sh               # Bench SLURM 脚本（4 GPU 并行，source bench_all_core.sh）
│   ├── logs/                      # SLURM 日志
│   ├── results/                   # Bench 结果 + 每 checkpoint 日志
│   └── figures/                   # 可视化图表

outputs/                            # 训练 checkpoint
scripts/
├── train_eagle3.py                # SpecForge 训练入口
├── bench_all_core.sh              # Bench 并行核心逻辑（4 GPU 分波次处理）
├── compare_results.py             # 文本对比
├── visualize_results.py           # 可视化
├── check_deps.py                  # 依赖检查
├── download_bench_data.py         # Bench 数据预下载
└── prepare_data.py                # 训练数据准备

jobs/                               # 环境工具
├── build_flash_attn.sh
└── check_cuda.sh
configs/
└── qwen3-4b-eagle3.json
```

## 5. Common Commands

```bash
squeue -u chuyi2024                 # 任务状态
scancel <jobid>                     # 取消
tail -f experiments/<name>/logs/*   # 日志
bash gpustat.sh                     # GPU 状态（从 speculative-decoding/ 目录）
```
