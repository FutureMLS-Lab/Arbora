# SpecForge - Qwen3-4B EAGLE3 Training Guide

> Train speculative decoding draft models (EAGLE3) for Qwen3-4B, optimized for 8x H200 cluster.

## Overview

[SpecForge](https://github.com/sgl-project/SpecForge) is the SGLang team's framework for training speculative decoding models. This repo contains scripts and configs for training an **EAGLE3 draft model** for **Qwen3-4B** on the `gpuh2002` 8x H200 node.

**What is EAGLE3?** A speculative decoding approach where a lightweight draft model predicts upcoming tokens, and the target model verifies them in parallel. This can achieve up to **3-4x inference speedup** without changing output quality.

### Training Strategy: 8x H200

| Item | Value |
|------|-------|
| Target Model | `Qwen/Qwen3-4B` (~8GB BF16) |
| Draft Model | EAGLE3 (1-layer LlamaForCausalLMEagle3, config: `configs/qwen3-4b-eagle3.json`) |
| Draft Model Config | hidden_size=2560, num_heads=32, num_kv_heads=8, 1 layer |
| GPUs | 8x NVIDIA H200 (141GB HBM3e each) |
| Parallelism | **TP=1, DP=8** |
| Effective Batch Size | 8 GPUs x 2 per-GPU = **16** |
| Training Mode | Online (target model generates hidden states on the fly) |
| Chat Template | `qwen` (uses `<\|im_start\|>` / `<\|im_end\|>` format) |

**Why TP=1, DP=8?** Qwen3-4B is only ~8GB in BF16, fitting easily on a single H200. No tensor parallelism needed. Using all 8 GPUs for data parallelism maximizes throughput.

---

## 1. Server Info

| Item | Value |
|------|-----|
| Login Node | **login002** (login001 SLURM status broken, do not use) |
| SSH Host | `gpupcy2` (jumps through login001 to login002) |
| User | `chuyi2024` |
| SLURM Account | `hmt03` (all sbatch must include `--account=hmt03`) |
| Working Dir | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |
| GPU Node | `gpuh2002` (8x H200, 192 CPU, 1953G mem, partition `h200`) |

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

Server has slow international downloads (~40-80 kB/s). Use tmux to prevent disconnection:

```bash
tmux new -s install
conda activate specforge
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --no-deps
pip install sympy networkx jinja2 filelock "typing-extensions>=4.10" "fsspec>=0.8.5"
```

`--no-deps` skips nvidia-cudnn/nvidia-cuda-nvrtc (server already has `/usr/local/cuda-12.8`).

Reconnect: `tmux attach -t install`

### Step 2: SpecForge Installation

```bash
conda activate specforge
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 先装依赖 (跳过 torch 系列，已在 Step 1 装好)
pip install "sglang==0.5.9" transformers==4.57.1 datasets accelerate pydantic wandb \
    tensorboard tqdm psutil numpy ninja packaging qwen-vl-utils==0.0.11 \
    openai-harmony yunchang setuptools pre-commit

# 再装 specforge 本身 (--no-deps 避免重复拉 torch)
pip install -v . --no-deps
```

> **注意**: `pyproject.toml` 中声明了 `torch==2.9.1` 等依赖，如果不加 `--no-deps`，pip 会尝试重新下载 PyTorch 并可能覆盖 Step 1 手动安装的版本。

### Step 3: Flash Attention (two-step: download on login, build on GPU)

GPU 节点无外网访问，需要先在 login 节点下载源码，再提交到 GPU 节点编译。

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge

# Step 3a: 在 login 节点下载源码 (二选一)
# Option A: pip download
mkdir -p cache/pip_downloads
pip download flash-attn --no-binary :all: --no-deps -d ./cache/pip_downloads

# Option B: git clone (如果 pip download 太慢)
git clone https://github.com/Dao-AILab/flash-attention.git ./cache/flash-attention

# Step 3b: 提交到 GPU 节点编译 (自动检测上面哪种方式的源码)
sbatch jobs/build_flash_attn.sh
# Check build log: cat jobs/flash_attn_build_<jobid>.log
```

### Step 4: Verify Environment

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/check_cuda.sh
# Check log: cat jobs/check_cuda_<jobid>.log
# Should show: torch, cuda, flash_attn versions
```

## 4. Data & Model Preparation

All download steps must run on **login node** (has internet). GPU nodes have NO internet.

### 4a. Download Training Data

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge

# Prepare ShareGPT dataset (120K conversations)
python scripts/prepare_data.py --dataset sharegpt
```

Output: `cache/dataset/sharegpt_train.jsonl`

### 4b. Pre-download Target Model

GPU 节点无法下载模型，必须在 login 节点提前缓存：

```bash
# On login node - pre-download Qwen3-4B to HuggingFace cache
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
print('Downloading tokenizer...')
AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
print('Downloading model...')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B', torch_dtype='auto')
print('Done! Model cached.')
"
```

> **Tip**: 模型较大(~8GB)，建议在 tmux 中下载: `tmux new -s download`  
> 模型会缓存到 `~/.cache/huggingface/hub/`，GPU 节点共享同一文件系统，训练时直接读取。

**Optional**: regenerate data through the target model for higher quality:

```bash
# Start SGLang server (needs GPU, run in a SLURM interactive job or srun)
srun --account=hmt03 --partition=h200 --nodelist=gpuh2002 --gres=gpu:1 --time=04:00:00 --pty bash
conda activate specforge
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

python3 -m sglang.launch_server --model Qwen/Qwen3-4B --port 30000 &
sleep 60

python scripts/regenerate_train_data.py \
    --server-address localhost:30000 \
    --input-file-path ./cache/dataset/sharegpt_train.jsonl \
    --output-file-path ./cache/dataset/sharegpt_qwen3-4b_regen.jsonl
```

## 5. Training

### Quick Start: Full 8x H200 Training

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/train_qwen3_4b_eagle3.sh
```

This submits the optimized training job:
- **8 GPUs**, DP=8, TP=1
- batch_size=2 per GPU (effective batch size = 16)
- 10 epochs, lr=1e-4, max_length=4096
- wandb logging enabled
- Checkpoints saved every 5000 steps to `outputs/qwen3-4b-eagle3-sharegpt/`

### Alternative: Single-GPU Test Run

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/train_eagle3.sh
```

Uses 1 GPU, 2 epochs, max_length=2048 for quick verification.

### Alternative: Manual Launch via Example Script

```bash
# On a GPU node (srun or inside a SLURM job):
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Single GPU test
bash examples/run_qwen3_4b_eagle3_online.sh 1 1

# 8 GPU full training
bash examples/run_qwen3_4b_eagle3_online.sh 8 1
```

### Key Hyperparameters

| Parameter | Value in Script | Description |
|-----------|----------------|-------------|
| `--target-model-path` | `Qwen/Qwen3-4B` | HuggingFace model ID (verified exists) |
| `--draft-model-config` | `configs/qwen3-4b-eagle3.json` | Draft model architecture config |
| `--chat-template` | `qwen` | Uses `<\|im_start\|>` format (registered in `specforge/data/template.py`) |
| `--embedding-key` | `model.embed_tokens.weight` | Target model embedding weight key |
| `--num-epochs` | 10 | Training epochs |
| `--batch-size` | 2 | Per-GPU batch size (effective = 16 with DP=8) |
| `--learning-rate` | 1e-4 | Initial learning rate (cosine annealing) |
| `--max-length` | 4096 | Max sequence length |
| `--warmup-ratio` | 0.015 | LR warmup ratio |
| `--max-grad-norm` | 0.5 | Gradient clipping norm |
| `--ttt-length` | 7 (default) | Test-Time Training speculative length |
| `--tp-size` | 1 | No tensor parallelism for 4B model |
| `--target-model-backend` | `sglang` | SGLang backend for target model inference |
| `--save-interval` | 5000 | Checkpoint save interval (steps) |
| `--report-to` | `wandb` | Experiment tracking |

### Training Monitoring

```bash
# Check job status
squeue -u chuyi2024

# View training log in real time
tail -f jobs/train_qwen3_4b_eagle3_<jobid>.log

# Cancel job
scancel <jobid>
```

Wandb dashboard: training loss, learning rate, and throughput are logged automatically when `--report-to wandb` is set.

## 6. Post-Training: Benchmark

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/bench_eagle3.sh
# Check log: cat jobs/bench_eagle3_<jobid>.log
```

The benchmark script:
1. Starts an SGLang server with the trained draft model
2. Runs benchmarks (mtbench, gsm8k, math500)
3. Reports acceptance rate and speedup

To manually launch the SGLang server with speculative decoding:

```bash
python3 -m sglang.launch_server \
    --model Qwen/Qwen3-4B \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path ./outputs/qwen3-4b-eagle3-sharegpt \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4
```

## 7. Project Structure

```
SpecForge/
├── scripts/                        # Training & data scripts
│   ├── train_eagle3.py             # EAGLE3 online training entry point
│   ├── train_dflash.py             # DFlash training entry point
│   ├── prepare_data.py             # Dataset preparation
│   ├── prepare_hidden_states.py    # Offline hidden states generation
│   └── regenerate_train_data.py    # Data regeneration via target model
├── configs/
│   ├── qwen3-4b-eagle3.json       # ← Our draft model config
│   ├── qwen3-8b-eagle3.json
│   └── ...
├── examples/
│   ├── run_qwen3_4b_eagle3_online.sh  # ← Our example script
│   └── ...
├── jobs/                           # SLURM job scripts
│   ├── train_qwen3_4b_eagle3.sh   # ← 8x H200 full training
│   ├── train_eagle3.sh            # ← 1x GPU test training
│   ├── bench_eagle3.sh            # Benchmark
│   ├── build_flash_attn.sh        # Flash Attention build
│   └── check_cuda.sh              # Environment check
├── specforge/                      # Source code
│   ├── modeling/
│   │   ├── target/custom_backend/
│   │   │   ├── qwen3.py           # Qwen3 target model (TP support)
│   │   │   └── qwen3_moe.py       # Qwen3 MoE target model
│   │   └── draft/
│   │       └── llama3_eagle.py     # EAGLE3 draft model
│   ├── data/
│   │   └── template.py            # Chat templates (qwen, qwen3-instruct, etc.)
│   ├── core/eagle3.py             # OnlineEagle3Model wrapper
│   └── ...
├── cache/dataset/                  # Prepared datasets
└── outputs/                        # Training checkpoints
```

## 8. SLURM Reference

All SLURM scripts must be submitted from the SpecForge root directory:

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
sbatch jobs/<script>.sh
```

SLURM header template for `gpuh2002` (8x H200):

```bash
#!/bin/bash
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --output=jobs/xxx_%j.log
#SBATCH --error=jobs/xxx_%j.log

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

Common commands:

```bash
squeue -u chuyi2024                     # Check job status
scancel <jobid>                         # Cancel job
cat jobs/xxx_<jobid>.log                # View output
tail -f jobs/xxx_<jobid>.log            # Follow output in real time
cd /data/home/chuyi2024/rw/speculative-decoding && bash gpustat.sh  # Check GPU availability
```

## 9. Complete Step-by-Step Commands

Copy-paste these commands in order on `login002`:

```bash
# ── 0. Go to project directory ──
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate specforge

# ── 1. Check environment (submit to GPU node) ──
sbatch jobs/check_cuda.sh
# Wait ~1 min, then: cat jobs/check_cuda_<jobid>.log

# ── 2. Build Flash Attention ──
# 2a. Download source on login node (GPU nodes have no internet)
mkdir -p cache/pip_downloads
pip download flash-attn --no-binary :all: --no-deps -d ./cache/pip_downloads
# 2b. Submit build to GPU node
sbatch jobs/build_flash_attn.sh
# Wait ~30 min, then: cat jobs/flash_attn_build_<jobid>.log

# ── 3. Prepare training data (runs on login node, needs internet) ──
python scripts/prepare_data.py --dataset sharegpt
# Creates: cache/dataset/sharegpt_train.jsonl

# ── 4. Pre-download model (runs on login node, needs internet) ──
# GPU nodes share the same filesystem, so cached models are available everywhere
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B', torch_dtype='auto')
print('Done!')
"

# ── 5a. [Recommended] Full training on 8x H200 ──
sbatch jobs/train_qwen3_4b_eagle3.sh
# Monitor: tail -f jobs/train_qwen3_4b_eagle3_<jobid>.log

# ── 5b. [Optional] Single-GPU test run first ──
sbatch jobs/train_eagle3.sh
# Monitor: tail -f jobs/train_eagle3_<jobid>.log

# ── 6. Benchmark (after training completes) ──
sbatch jobs/bench_eagle3.sh
# Results: cat jobs/bench_eagle3_<jobid>.log
```

## 10. Checklist

1. [x] SSH password-free + login002 direct connection
2. [x] Conda environment (Python 3.11)
3. [x] CUDA environment confirmed (nvcc 12.8, GCC 11.5)
4. [ ] PyTorch installation (`pip install torch ...`, see Step 1)
5. [ ] SpecForge installation (`pip install -v . --no-deps`, see Step 2)
6. [ ] Flash Attention build (`sbatch jobs/build_flash_attn.sh`)
7. [ ] Environment verification (`sbatch jobs/check_cuda.sh`)
8. [ ] Data preparation (`python scripts/prepare_data.py --dataset sharegpt`)
9. [ ] Training (`sbatch jobs/train_qwen3_4b_eagle3.sh`)
10. [ ] Benchmark (`sbatch jobs/bench_eagle3.sh`)
