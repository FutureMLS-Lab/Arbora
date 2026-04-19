# SpecForge - Qwen3-4B EAGLE3 Training Guide

> Train speculative decoding draft models (EAGLE3) for Qwen3-4B on 8x H200 cluster.

## Overview

[SpecForge](https://github.com/sgl-project/SpecForge) is the SGLang team's framework for training speculative decoding models. This repo trains an **EAGLE3 draft model** for **Qwen3-4B** on H200 GPU 集群。

**EAGLE3**: 轻量级 draft model 预测 upcoming tokens，target model 并行验证，实现 **2-3x 推理加速**，输出质量不变。

### Key Constraint: GPU 节点无外网

GPU 节点（gpuh2001/gpuh2002）**没有互联网**。所有下载在 login 节点完成：
- HuggingFace: `export HF_ENDPOINT=https://hf-mirror.com`
- GitHub: 镜像 `https://ghfast.top/`

---

## Experiments

### Setup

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

### Phase 1: Exploratory

初步探索，发现有效 batch size 对效果有显著影响。

| Version | GPUs | BS (eff) | Epochs | LR | Attention | Loss | Acc | 耗时 |
|---------|------|----------|--------|-----|-----------|------|-----|------|
| flex v1 | 7 | 2 (14) | 10 | 1e-4 | flex | **0.43** | **90%** | 9.5h |
| flash v1 | 8 | 2 (16) | 10 | 1e-4 | flash | 0.64 | 74% | 8.9h |

**发现**: flex v1 效果更好，但多变量不同（GPU 数、BS、attention），无法归因。

**Benchmark (flex v1, epoch_9_step_86200, config 4,3,1,4):**

| Benchmark | Accept Length | Throughput (tok/s) | Accuracy |
|-----------|-------------|-------------------|----------|
| MT-Bench | 2.51 | 1495 | N/A |
| GSM8K | 2.64 | 1337 | 86.4% |
| MATH-500 | 2.20 | 1380 | 36.0% |

### Phase 2: Attention Backend Comparison

固定所有参数，仅改变 attention backend，测量训练速度和模型质量差异。

**训练配置**: 8 GPU, BS=1 (eff=8), 15 epochs, LR=5e-5, max_length=4096

**训练速度对比（纯训练时间，排除模型加载）：**

| 指标 | Flash v2 (flash_attn) | Flex v2 (flex_attention) | 差异 |
|------|----------|---------|------|
| 每 15000 步 | 90.9 min | 91.2 min | +0.3 min |
| 每步耗时 | 0.363 s | 0.365 s | +0.002 s |
| 纯训练总时间 | 21h 13min | 21h 17min | **+4 min (0.3%)** |

**模型质量对比（最佳 checkpoint: epoch_5_step_90000）：**

| Benchmark | Flash v2 Accept Len | Flex v2 Accept Len | 差异 |
|-----------|--------------------|--------------------|------|
| MT-Bench | 2.522 | 2.536 | +0.014 |
| GSM8K | 2.648 | 2.651 | +0.003 |
| MATH-500 | 2.210 | 2.212 | +0.002 |
| **平均** | **2.460** | **2.466** | **+0.006 (0.2%)** |

| Benchmark | Flash v2 Accuracy | Flex v2 Accuracy | 差异 |
|-----------|------------------|-----------------|------|
| GSM8K | 85.9% | 85.7% | -0.2% |
| MATH-500 | 34.8% | 35.6% | +0.8% |

**结论**: flash_attn 和 flex_attention 在 Qwen3-4B 上**训练速度和模型质量完全一致**。
- 训练速度差异 0.3%，模型质量差异 0.2%，均在误差范围内
- 两者最佳 checkpoint 均出现在 epoch 5 (step 90000)，之后 accept length 开始缓慢下降
- 原因：4B 模型 attention 计算仅占总 FLOPs 的一小部分，FFN 矩阵乘法是瓶颈。flash_attn 的优势需在更大模型（30B+）或更长序列（8192+）时才能体现

**训练曲线关键发现**：
- Accept length 在 epoch 0→5 快速上升，epoch 5 达到峰值后缓慢下降
- 这表明 **6 个 epoch（~90000 步）已足够**，继续训练反而导致轻微过拟合
- GSM8K accuracy 在所有 checkpoint 上保持稳定（~86%），不受 speculative decoding 影响

### Phase 3: Draft Demo1 (流程验证)

修复之前实验的问题（过拟合、无正则化、benchmark 无 baseline），快速验证完整流程。

详细实验计划: [`experiments/draft-demo1/EXPERIMENT_PLAN.md`](experiments/draft-demo1/EXPERIMENT_PLAN.md)

| 参数 | 值 | vs flash-v2 |
|------|-----|-------------|
| GPU | 8 × H200 (gpuh2001) | 同 |
| BS / effective BS | 2 / **16** | 1 / 8 |
| LR | **1e-4** | 5e-5 |
| Epochs | **6** | 15 |
| Weight decay | **0.01** | 0.0 |
| Save interval | **5000** | 15000 |
| Bench configs | **`1,0,0,0` + `1,3,1,4`** | `4,3,1,4` only |
| 预计耗时 | **~5-6h** | ~21h |

```bash
# 训练
sbatch experiments/draft-demo1/train.sh
squeue -u chuyi2024
tail -f experiments/draft-demo1/logs/train_<jobid>.log

# 训练完成后 benchmark
sbatch experiments/draft-demo1/bench_all.sh
tail -f experiments/draft-demo1/logs/bench_<jobid>.log

# 分析结果
python experiments/draft-demo1/analysis/compare_results.py experiments/draft-demo1/results/
python experiments/draft-demo1/analysis/visualize_results.py experiments/draft-demo1/results/
```

**核心公式**: `总步数 = (数据集样本数 / (GPU数 × BS)) × epochs`

---

## 1. Environment Setup

| Item | Value |
|------|-----|
| Login Node | **login002** |
| User | `chuyi2024` |
| SLURM Account | `hmt03` |
| Working Dir | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |
| GPU Nodes | `gpuh2001` / `gpuh2002`（8x H200, partition `h200`） |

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

```bash
sbatch experiments/<name>/train.sh
squeue -u chuyi2024
tail -f experiments/<name>/logs/train_<jobid>.log
grep "Training Epoch.*100%" experiments/<name>/logs/train_<jobid>.log
```

## 3. Benchmark & Analysis

### 提交 Bench（4 卡并行，单 SLURM job）

```bash
sbatch experiments/<name>/bench_all.sh
tail -f experiments/<name>/logs/bench_<jobid>.log
```

4 张 GPU 同时 bench 不同 checkpoint，分波次处理。已 bench 的自动跳过（断点续跑）。Bench 在训练同节点上运行。

**资源分配**：训练 8 GPU + 192 CPU + 1900G mem（锁定全部节点资源防止被挤占），bench 4 GPU + 64 CPU + 512G mem。

### 查看结果

```bash
# 文本对比表
python scripts/compare_results.py experiments/<name>/results/

# 可视化
python scripts/visualize_results.py experiments/<name>/results/

# 多实验对比
python scripts/visualize_results.py \
    experiments/flash-v2/results/ \
    experiments/flex-v2/results/ \
    experiments/flash-v2-lr1e4/results/ \
    experiments/flash-v2-maxlen2048/results/ \
    -o experiments/comparison_figures/
```

### 输出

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
│   ├── bench_all.sh               # Bench SLURM 脚本（4 GPU 并行）
│   ├── logs/                      # SLURM 日志
│   ├── results/                   # Bench 结果 + 每 checkpoint 日志
│   └── figures/                   # 可视化图表

outputs/                            # 训练 checkpoint
scripts/
├── train_eagle3.py                # SpecForge 训练入口
├── bench_all_core.sh              # Bench 并行核心逻辑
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
