# SpecForge - Qwen3-4B EAGLE3 Training Guide

> Train speculative decoding draft models (EAGLE3) for Qwen3-4B on 8x H200 cluster.

## Overview

[SpecForge](https://github.com/sgl-project/SpecForge) is the SGLang team's framework for training speculative decoding models. This repo contains scripts and configs for training an **EAGLE3 draft model** for **Qwen3-4B** on the H200 GPU 集群。

**What is EAGLE3?** A speculative decoding approach where a lightweight draft model predicts upcoming tokens, and the target model verifies them in parallel. This can achieve up to **3-4x inference speedup** without changing output quality.

### Key Constraint: GPU 节点无外网

本集群 GPU 节点（gpuh2001/gpuh2002）**没有互联网访问**。所有下载操作必须在 login 节点完成，包括：
- PyTorch/依赖安装
- HuggingFace 模型下载（需设置 `export HF_ENDPOINT=https://hf-mirror.com`）
- Flash Attention 源码下载
- Benchmark 测试数据下载
- GitHub 访问需用镜像 `https://ghfast.top/`

### Experiment Overview

#### Job Tracker

| Job ID | 实验 | Node | Script | 状态 |
|--------|------|------|--------|------|
| 58720 | flex v1 | gpuh2001 | `train_qwen3_4b_flex.sh` | ✅ 完成 |
| 58728 | flash v1 | gpuh2002 | `train_qwen3_4b_eagle3.sh` (v1) | ✅ 完成 |
| 58795 | bench (flex v1) | gpuh2001 | `bench_eagle3.sh` | ✅ 完成 |
| 58791 | flash v2 | gpuh2002 | `train_qwen3_4b_eagle3.sh` | ⏳ running |
| 58822 | flex v2 | gpuh2001 | `train_qwen3_4b_flex_v2.sh` | ⏳ running |
| TBD | flash-v2-maxlen2048 | gpuh2001 | `experiments/flash-v2-maxlen2048/train.sh` | 待提交 |
| TBD | flash-v2-lr1e4 | gpuh2002 | `experiments/flash-v2-lr1e4/train.sh` | 待提交 |

#### Phase 1: Exploratory Training

初步探索训练参数空间，发现有效 batch size 对训练效果有显著影响。

| Version | Node | GPUs | BS (eff) | Epochs | LR | Attention | Loss | Acc | 耗时 |
|---------|------|------|----------|--------|-----|-----------|------|-----|------|
| flex v1 | gpuh2001 | 7 | 2 (14) | 10 | 1e-4 | flex | **0.43** | **90%** | 9.5h |
| flash v1 | gpuh2002 | 8 | 2 (16) | 10 | 1e-4 | flash | 0.64 | 74% | 8.9h |

**发现**: flex v1 效果显著更好，但多个变量不同（GPU 数、BS、attention backend），无法归因。

#### Phase 2: Controlled Comparison (v2)

固定所有参数，仅改变 attention backend，消除 Phase 1 中的混杂变量。

| Version | Node | GPUs | BS (eff) | Epochs | LR | Attention | Loss | Acc | 耗时 |
|---------|------|------|----------|--------|-----|-----------|------|-----|------|
| flash v2 | gpuh2002 | 8 | 1 (8) | 15 | 5e-5 | **flash** | TBD | TBD | ~27h |
| flex v2 | gpuh2001 | 8 | 1 (8) | 15 | 5e-5 | **flex** | TBD | TBD | ~27h |

**控制变量**: 唯一差异为 attention backend (flash_attn 2.8.4 vs flex_attention)。

#### Phase 3: Ablation Experiments

以 flash v2 为 baseline，每组仅改变一个变量，验证关键超参数的独立影响。

| 实验 | 控制变量 | Baseline (flash v2) | 实验值 | Node | 预计耗时 |
|------|---------|-------------------|--------|------|---------|
| **flash-v2-maxlen2048** | Max Length | 4096 | **2048** | gpuh2001 | ~16h |
| **flash-v2-lr1e4** | Learning Rate | 5e-5 | **1e-4** | gpuh2002 | ~27h |

**Ablation 固定参数（与 flash v2 完全一致）：**
- Target Model: `Qwen/Qwen3-4B` | Draft Config: `configs/qwen3-4b-eagle3.json`
- GPUs: 8x H200 (TP=1, DP=8) | BS: 1 per GPU (eff=8) | Epochs: 15
- Warmup: 0.015 | Grad Clip: 0.5 | Chat Template: `qwen` | Save Interval: 15000

**flash-v2-lr1e4 (LR Ablation) 设计逻辑：**
- Phase 1 中 flex v1 (LR=1e-4) 大幅优于 flash v1 (LR=1e-4)，但无法确定是 LR 还是 BS 的贡献
- Phase 2 已将 BS 统一为 8，flash-v2-lr1e4 在此基础上对比 LR=1e-4 vs 5e-5
- 若 flash-v2-lr1e4 > flash v2 → 小 batch + 大 LR 是更优组合
- 若 flash-v2-lr1e4 < flash v2 → 小 batch 需要配合小 LR 才稳定

**flash-v2-maxlen2048 (Sequence Length Ablation) 设计逻辑：**
- max_length 从 4096 减半到 2048，每步处理 token 数减少，训练加速约 40-50%
- 总训练时间预计从 ~27h 降到 ~16h
- 若 accept length 差异 <5% → 可用短序列大幅节省训练成本
- 若 accept length 明显下降 → 长上下文信息对 draft model 预测至关重要

### Experiment Setup

| Item | Value |
|------|-------|
| Target Model | `Qwen/Qwen3-4B`（HuggingFace, ~8GB BF16） |
| Draft Model | EAGLE3, 1-layer LlamaForCausalLMEagle3 |
| Draft Config | `configs/qwen3-4b-eagle3.json`（hidden=2560, heads=32, kv_heads=8） |
| Training Dataset | ShareGPT（120K conversations, 735MB） |
| Training Mode | Online（target model generates hidden states on the fly） |
| Hardware | NVIDIA H200 141GB HBM3e |
| Chat Template | `qwen`（`<\|im_start\|>` / `<\|im_end\|>` format） |
| Optimizer | BF16Optimizer, cosine annealing warmup |
| Max Sequence Length | 4096 |
| Warmup Ratio | 0.015 |
| Gradient Clipping | 0.5 |
| Parallelism | TP=1, DP=7 or 8（4B model fits on single GPU） |
| Attention Backend | flex_attention（v1） / flash_attn 2.8.4（v2） |

### Benchmark Results (flex v1 checkpoint)

**Benchmark 环境**: 1x H200, SGLang 0.5.9, EAGLE3 speculative decoding  
**Draft Model**: `outputs/qwen3-4b-eagle3-flex/epoch_9_step_86200`（loss=0.43, acc=90%）

| Benchmark | Config (steps, topk, draft_tokens) | Accept Length | Throughput (token/s) | Accuracy |
|-----------|----------------------------------|---------------|---------------------|----------|
| **MT-Bench** | 3, 1, 4 | **2.51** | 1495 | N/A* |
| | 5, 1, 6 | **2.52** | 1508 | N/A* |
| | 7, 1, 8 | **2.51** | 1515 | N/A* |
| **GSM8K** | 3, 1, 4 | **2.64** | 1337 | 86.4% |
| | 5, 1, 6 | **2.63** | 1337 | 86.1% |
| | 7, 1, 8 | **2.63** | 1340 | 86.4% |
| **MATH-500** | 3, 1, 4 | **2.20** | 1380 | 36.0% |
| | 5, 1, 6 | **2.20** | 1384 | 32.4% |
| | 7, 1, 8 | **2.20** | 1390 | 33.2% |

*\* MT-Bench 是开放式对话评测，无标准答案，原版需 GPT-4 打分，此处仅测 accept length 和 throughput。*

**结果分析：**
- **Accept length 平均 ~2.5**，推理加速约 **2.5x**
- GSM8K 任务 accept length 最高（2.64），draft model 对数学推理的预测最准
- Accuracy 不受 speculative decoding 影响（数学上等价于原模型输出）
- 三组 config (3/5/7 steps) 差异很小，`(3,1,4)` 已足够好
- 单卡 H200 throughput **~1300-1500 token/s**

---

## 1. Server Info

| Item | Value |
|------|-----|
| Login Node | **login002**（login001 SLURM 异常，不要用） |
| SSH Host | `gpupcy2`（经 login001 跳转到 login002） |
| User | `chuyi2024` |
| SLURM Account | `hmt03`（所有 sbatch 必须加 `--account=hmt03`） |
| Working Dir | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |
| GPU Nodes | `gpuh2001` / `gpuh2002`（8x H200 each, 192 CPU, 1953G mem, partition `h200`） |

## 2. SSH Config

### Windows SSH Config

Location: `C:\Users\wyz16\.ssh\config`

```
Host gpupcy
    HostName 159.226.208.68
    User chuyi2024
    Port 61288
    ServerAliveInterval 60
    ServerAliveCountMax 10
    TCPKeepAlive yes
    ProxyCommand "C:\Program Files\Git\mingw64\bin\connect.exe" -S 127.0.0.1:7897 %h %p
    IdentityFile ~/.ssh/id_ed25519

Host gpupcy2
    HostName login002
    User chuyi2024
    ProxyJump gpupcy
    ServerAliveInterval 60
    ServerAliveCountMax 10
    TCPKeepAlive yes
    IdentityFile ~/.ssh/id_ed25519
```

### Connection

- **Cursor Remote SSH**: select `gpupcy2`, connects directly to login002
- **PowerShell**: `ssh gpupcy2`
- **Prerequisite**: Clash proxy (`127.0.0.1:7897`) must be running on Windows

Password-free login already configured (ed25519 public key in `authorized_keys`).

## 3. Environment Setup

### Conda

| Item | Value |
|------|-----|
| Conda Path | `/data/home/chuyi2024/miniconda3` |
| Env Name | `specforge` |
| Python | 3.11.13 |

### Step 1: PyTorch Installation

```bash
tmux new -s install
conda activate specforge
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

下载量较大，建议在 tmux 中运行防止断连。Reconnect: `tmux attach -t install`

### Step 2: SpecForge + 依赖安装

```bash
conda activate specforge
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 装依赖（跳过 torch 系列，已在 Step 1 装好）
pip install "sglang[all]==0.5.9" transformers==4.57.1 datasets accelerate pydantic wandb \
    tensorboard tqdm psutil numpy ninja packaging qwen-vl-utils==0.0.11 \
    openai-harmony yunchang setuptools pre-commit

# 装 specforge 本身（--no-deps 避免覆盖 PyTorch）
pip install -v . --no-deps

# 验证依赖
python scripts/check_deps.py
# 应显示: All dependencies OK!
```

> **注意**: `pyproject.toml` 声明了 `torch==2.9.1` 等依赖。不加 `--no-deps` 会覆盖 Step 1 的 PyTorch。

### Step 3: Flash Attention（login 下载 + GPU 编译）

GPU 节点无外网，需两步操作：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge

# 3a. 在 login 节点 clone 源码（用镜像）
git clone https://ghfast.top/https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention

# 3b. 下载 cutlass 子模块（flash-attn 编译依赖）
cd cache/flash-attention
git -c url."https://ghfast.top/https://github.com".insteadOf="https://github.com" submodule update --init csrc/cutlass
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 3c. 提交到 GPU 节点编译（约 40-60 分钟）
sbatch jobs/build_flash_attn.sh
# 查看编译日志: tail -f jobs/flash_attn_build_<jobid>.log
# 看到 "Successfully installed flash_attn-x.x.x" 即成功
```

> **注意**: `pip download flash-attn --no-binary :all:` 方式在 login 节点会失败（需要 torch），必须用 git clone。

## 4. Data & Model Preparation

**所有下载步骤必须在 login 节点执行**（有网络）。需设置 HF 镜像：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge
export HF_ENDPOINT=https://hf-mirror.com
```

### 4a. 下载训练数据

```bash
python scripts/prepare_data.py --dataset sharegpt
# 输出: cache/dataset/sharegpt_train.jsonl (735MB, 120K conversations)
```

### 4b. 预下载 Target Model

```bash
# 建议在 tmux 中运行（模型约 8GB，下载可能断连）
huggingface-cli download Qwen/Qwen3-4B
# 断了重跑同一命令即可（支持断点续传）
# 模型缓存到 ~/.cache/huggingface/hub/，GPU 节点共享文件系统可直接读取
```

### 4c. 预下载 Benchmark 测试数据

```bash
python scripts/download_bench_data.py
# 下载 mtbench, gsm8k, math500 三个测试集
```

## 5. Training

### 方案 A: Flash Attention v2（推荐，需先完成 Step 3）

在 gpuh2002 上训练，8 卡 DP，小 batch + 多 epoch：

```bash
sbatch jobs/train_qwen3_4b_eagle3.sh
# 日志: tail -f jobs/train_qwen3_4b_eagle3_<jobid>.log
```

| Parameter | Value |
|-----------|-------|
| Node | gpuh2002 (8x H200) |
| Batch Size | 1 per GPU (effective = 8) |
| Epochs | 15 |
| Learning Rate | 5e-5 |
| Max Length | 4096 |
| Save Interval | 15000 steps |
| Output | `outputs/qwen3-4b-eagle3-flash-v2/` |
| 预计耗时 | ~27 小时 |

### 方案 B: Flex Attention（无需 flash-attn）

在 gpuh2001 上训练，7 卡 DP：

```bash
sbatch jobs/train_qwen3_4b_flex.sh
# 日志: tail -f jobs/train_qwen3_4b_flex_<jobid>.log
```

| Parameter | Value |
|-----------|-------|
| Node | gpuh2001 (7x H200) |
| Batch Size | 2 per GPU (effective = 14) |
| Epochs | 10 |
| Learning Rate | 1e-4 |
| Output | `outputs/qwen3-4b-eagle3-flex/` |
| 预计耗时 | ~9.5 小时 |

### 超参数对训练时间和效果的影响

| 参数 | 对训练时间的影响 | 对训练效果的影响 | 调参建议 |
|------|----------------|----------------|---------|
| `--batch-size` | BS 越大 → 步数越少 → 训练越快 | BS 过大 → 更新次数少 → 可能欠拟合 | 4B 模型建议 1-2，不要超过 4 |
| `--num-epochs` | 线性增加训练时间 | 更多 epoch → loss 更低，但过多会过拟合 | 10-15 为宜 |
| `--learning-rate` | 无直接影响 | LR 过大 → 训练不稳定；过小 → 收敛慢 | BS=8 用 5e-5，BS=14-16 用 1e-4 |
| `--max-length` | 越长 → 每步越慢，显存占用越大 | 越长 → 模型学习长上下文能力更好 | 4096（默认，H200 显存足够） |
| `--warmup-ratio` | 无直接影响 | 前 1.5% 步线性升温，防止初期梯度爆炸 | 0.015（默认即可） |
| `--max-grad-norm` | 无直接影响 | 梯度裁剪，防止梯度爆炸 | 0.5（默认即可） |
| `--save-interval` | 无直接影响（但保存时会短暂暂停） | 不影响效果，只影响磁盘占用 | 总步数/15 左右 |
| GPU 数量 (DP) | 更多卡 → 有效 BS 更大 → 步数更少 | 同 batch-size 的影响 | 需平衡速度和效果 |

**核心公式：**
```
每 epoch 步数 = 数据集样本数 / (GPU数 × batch_size)
总步数 = 每 epoch 步数 × num_epochs
训练时间 ≈ 总步数 / 速度(it/s)
```

**实测数据（sharegpt 120K 样本）：**

| 配置 | 每 epoch 步数 | 总步数 | 速度 | 总耗时 | 最终效果 |
|------|-------------|-------|------|-------|---------|
| 7卡×BS2, 10ep | 8,620 | 86,200 | 2.5 it/s | 9.5h | loss=0.43, acc=90% |
| 8卡×BS2, 10ep | 7,542 | 75,420 | 2.4 it/s | 8.9h | loss=0.64, acc=74% |
| 8卡×BS1, 15ep | 15,085 | 226,275 | 2.3 it/s | ~27h | TBD |

### Common Parameters（两个方案共享）

| Parameter | Value | Description |
|-----------|-------|-------------|
| `--target-model-path` | `Qwen/Qwen3-4B` | HuggingFace model ID |
| `--draft-model-config` | `configs/qwen3-4b-eagle3.json` | Draft model config (hidden=2560, 1 layer) |
| `--chat-template` | `qwen` | `<\|im_start\|>` format（`specforge/data/template.py` 中注册） |
| `--embedding-key` | `model.embed_tokens.weight` | Target embedding weight key |
| `--tp-size` | 1 | 4B 模型无需 tensor parallelism |
| `--target-model-backend` | `sglang` | SGLang 后端 |
| `--report-to` | `none` | GPU 节点无网络，无法用 wandb |

### Training Monitoring

```bash
squeue -u chuyi2024                           # 查看任务状态
tail -f jobs/train_qwen3_4b_*_<jobid>.log     # 实时查看日志
scancel <jobid>                               # 取消任务
```

日志中关注：`loss`（越低越好）、`acc`（越高越好）、`it/s`（训练速度）

## 6. Post-Training: Benchmark & Analysis

### 6a. 预下载测试数据（login 节点，仅需一次）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_bench_data.py
# 还需手动拷贝 gsm8k 到共享目录（/tmp 不跨节点）
mkdir -p cache/bench_data
cp /tmp/test.jsonl cache/bench_data/gsm8k_test.jsonl
```

### 6b. Bench 所有 Checkpoint

每个实验训练完成后，提交 bench_all 遍历该实验的所有 checkpoint：

```bash
# 以 flash-v2 为例
sbatch experiments/flash-v2/bench_all.sh

# 查看进度
tail -f experiments/flash-v2/logs/bench_<jobid>.log
```

bench_all 会自动：
1. 遍历 `outputs/<experiment>/epoch_*` 下所有 checkpoint
2. 对每个 checkpoint 启动 SGLang server → bench mtbench/gsm8k/math500 → 保存结果 → 关闭 server
3. 已 bench 的 checkpoint 自动跳过（支持断点续跑）
4. 结果保存到 `experiments/<name>/results/<checkpoint>_results_<timestamp>.jsonl`

### 6c. 查看结果对比表

```bash
# 单个实验：查看所有 checkpoint 的指标对比
python scripts/compare_results.py experiments/flash-v2/results/

# 多个实验对比
python scripts/compare_results.py experiments/flash-v2/results/ experiments/flex-v2/results/
```

### 6d. 可视化

生成训练过程中各指标随 checkpoint 变化的曲线图：

```bash
# 单个实验可视化
python scripts/visualize_results.py experiments/flash-v2/results/

# 多实验对比（曲线叠加在同一图中）
python scripts/visualize_results.py \
    experiments/flash-v2/results/ \
    experiments/flex-v2/results/ \
    experiments/flash-v2-lr1e4/results/ \
    -o experiments/comparison_figures/
```

输出图表（保存到 `experiments/<name>/figures/`）：

| 文件 | 内容 |
|------|------|
| `accept_length.png` | Accept length vs training step（核心指标，3 个 benchmark 子图） |
| `throughput.png` | Throughput vs training step |
| `accuracy.png` | Accuracy vs training step（GSM8K, MATH-500） |
| `summary.png` | 所有指标 2x3 汇总图 |
| `summary_table.txt` | 文本对比表，标注最佳 checkpoint |

图表特性：
- 最佳 checkpoint 自动标注（数值 + step）
- 多实验对比时用不同颜色区分
- 横轴自动格式化为 `15k`, `60k` 等

### 6e. Benchmark 指标解读

| Metric | 含义 | 目标 |
|--------|------|------|
| **Accept length** | 每次验证平均接受的 token 数，≈ 推理加速比 | >2.0 好，>3.0 优秀 |
| **Output throughput** | 每秒生成 token 数（token/s）| 越高越好 |
| **Accuracy** | 任务正确率（GSM8K/MATH-500）| 不应因 speculative decoding 下降 |

## 7. Project Structure

```
experiments/                        # 每个实验独立目录
├── flex-v1/
│   ├── train.sh                   # SLURM 训练脚本
│   ├── bench_all.sh               # SLURM bench 所有 checkpoint
│   ├── logs/                      # SLURM 日志 (train_*.log, bench_*.log)
│   ├── results/                   # bench 结果 (epoch_*_results_*.jsonl)
│   └── figures/                   # 可视化图表 (*.png, summary_table.txt)
├── flash-v1/                      # 同结构
├── flash-v2/
├── flex-v2/
├── flash-v2-lr1e4/
└── flash-v2-maxlen2048/

outputs/                            # 训练 checkpoint（不动）
├── qwen3-4b-eagle3-flex/
├── qwen3-4b-eagle3-sharegpt/
├── qwen3-4b-eagle3-flash-v2/
├── qwen3-4b-eagle3-flex-v2/
├── flash-v2-lr1e4/
└── flash-v2-maxlen2048/

scripts/                            # 工具脚本
├── train_eagle3.py                # SpecForge 训练入口
├── bench_all_core.sh              # bench 遍历核心逻辑（被 bench_all.sh source）
├── compare_results.py             # 文本对比表
├── visualize_results.py           # 可视化图表
├── check_deps.py                  # 依赖检查
├── download_bench_data.py         # bench 数据预下载
└── prepare_data.py                # 训练数据准备

jobs/                               # 环境工具脚本
├── build_flash_attn.sh
└── check_cuda.sh

configs/
└── qwen3-4b-eagle3.json           # Draft model config
```
├── jobs/                           # SLURM 脚本
│   ├── train_qwen3_4b_eagle3.sh   # Flash v2: 8卡, BS=1, 15ep, gpuh2002
│   ├── train_qwen3_4b_flex.sh     # Flex v1:  7卡, BS=2, 10ep, gpuh2001
│   ├── train_eagle3.sh            # 单卡测试
│   ├── bench_eagle3.sh            # Benchmark (gpuh2001)
│   ├── build_flash_attn.sh        # Flash Attention 编译
│   └── check_cuda.sh              # 环境检查
├── outputs/
│   ├── qwen3-4b-eagle3-flex/      # Flex 训练输出 (loss=0.43, acc=90%)
│   ├── qwen3-4b-eagle3-sharegpt/  # Flash v1 输出 (loss=0.64, acc=74%)
│   └── qwen3-4b-eagle3-flash-v2/  # Flash v2 输出 (training...)
├── cache/
│   ├── dataset/sharegpt_train.jsonl
│   └── flash-attention/            # Flash Attention 源码
└── specforge/                      # SpecForge 源码
```

## 8. SLURM Reference

所有脚本从 SpecForge 根目录提交：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/<script>.sh
```

Common commands:

```bash
squeue -u chuyi2024                     # 查看任务
scancel <jobid>                         # 取消任务
tail -f jobs/xxx_<jobid>.log            # 实时日志
cd /data/home/chuyi2024/rw/speculative-decoding && bash gpustat.sh  # GPU 状态
```

## 9. Complete Step-by-Step Commands

在 `login002` 上按顺序执行：

```bash
# ── 0. 进入项目目录 ──
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge
export HF_ENDPOINT=https://hf-mirror.com

# ── 1. 安装 PyTorch ──
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# ── 2. 安装依赖 + SpecForge ──
pip install "sglang[all]==0.5.9" transformers==4.57.1 datasets accelerate pydantic wandb \
    tensorboard tqdm psutil numpy ninja packaging qwen-vl-utils==0.0.11 \
    openai-harmony yunchang setuptools pre-commit
pip install -v . --no-deps
python scripts/check_deps.py   # 验证: All dependencies OK!

# ── 3. 编译 Flash Attention ──
git clone https://ghfast.top/https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention
cd cache/flash-attention
git -c url."https://ghfast.top/https://github.com".insteadOf="https://github.com" submodule update --init csrc/cutlass
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/build_flash_attn.sh   # 约 40-60 分钟

# ── 4. 准备数据 ──
python scripts/prepare_data.py --dataset sharegpt

# ── 5. 下载模型 ──
huggingface-cli download Qwen/Qwen3-4B   # 约 8GB，断了重跑

# ── 6. 下载 Benchmark 数据 ──
python scripts/download_bench_data.py

# ── 7. 提交训练 ──
sbatch jobs/train_qwen3_4b_eagle3.sh      # Flash v2, gpuh2002
# 或
sbatch jobs/train_qwen3_4b_flex.sh        # Flex, gpuh2001

# ── 8. 查看训练进度 ──
squeue -u chuyi2024
tail -f jobs/train_qwen3_4b_eagle3_<jobid>.log

# ── 9. 训练完成后提交 Benchmark ──
sbatch jobs/bench_eagle3.sh
tail -f jobs/bench_eagle3_<jobid>.log
```

## 10. Checklist

1. [x] SSH 免密 + login002 直连
2. [x] Conda 环境（Python 3.11）
3. [x] CUDA 环境（nvcc 12.8, GCC 11.5）
4. [x] PyTorch 安装（torch 2.9.1+cu128）
5. [x] SpecForge + 依赖安装（check_deps.py 全绿）
6. [x] Flash Attention 编译（flash_attn 2.8.4）
7. [x] 训练数据准备（sharegpt_train.jsonl, 735MB）
8. [x] 模型下载（Qwen/Qwen3-4B, 缓存到 ~/.cache/huggingface/）
9. [x] Benchmark 数据下载（mtbench, gsm8k, math500）
10. [x] Flex v1 训练完成（loss=0.43, acc=90%）
11. [x] Flash v1 训练完成（loss=0.64, acc=74%）
12. [ ] Flash v2 训练（进行中）
13. [ ] Benchmark 评测
