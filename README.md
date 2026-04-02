# SpecForge - Qwen3-4B EAGLE3 Training Guide

> Train speculative decoding draft models (EAGLE3) for Qwen3-4B, optimized for 8x H200 cluster.

## Overview

[SpecForge](https://github.com/sgl-project/SpecForge) is the SGLang team's framework for training speculative decoding models. This repo contains scripts and configs for training an **EAGLE3 draft model** for **Qwen3-4B** on the `gpuh2002` 8x H200 node.

**What is EAGLE3?** A speculative decoding approach where a lightweight draft model predicts upcoming tokens, and the target model verifies them in parallel. This can achieve up to **3-4x inference speedup** without changing output quality.

### Training Strategy: 8x H200

| Item | Value |
|------|-------|
| Target Model | `Qwen/Qwen3-4B` (~8GB BF16) |
| Draft Model | EAGLE3 (1-layer LlamaForCausalLMEagle3) |
| GPUs | 8x NVIDIA H200 (141GB HBM3e each) |
| Parallelism | **TP=1, DP=8** |
| Effective Batch Size | 8 GPUs x 2 per-GPU = **16** |
| Training Mode | Online (target model generates hidden states on the fly) |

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

### PyTorch Installation

Server has slow international downloads (~40-80 kB/s). Use tmux to prevent disconnection:

```bash
tmux new -s install
conda activate specforge
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --no-deps
pip install sympy networkx jinja2 filelock "typing-extensions>=4.10" "fsspec>=0.8.5"
```

`--no-deps` skips nvidia-cudnn/nvidia-cuda-nvrtc (server already has `/usr/local/cuda-12.8`).

Reconnect: `tmux attach -t install`

### SpecForge Installation

```bash
conda activate specforge
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
pip install -v . --prerelease=allow
```

### Flash Attention (GPU node)

```bash
sbatch jobs/build_flash_attn.sh
```

## 4. Data Preparation

```bash
# Prepare ShareGPT dataset (120K conversations)
python scripts/prepare_data.py --dataset sharegpt
```

Output: `cache/dataset/sharegpt_train.jsonl`

For higher quality, regenerate data through the target model:

```bash
# Start SGLang server (on a GPU node)
python3 -m sglang.launch_server --model Qwen/Qwen3-4B --port 30000

# Regenerate
python scripts/regenerate_train_data.py \
    --server-address localhost:30000 \
    --input-file-path ./cache/dataset/sharegpt_train.jsonl \
    --output-file-path ./cache/dataset/sharegpt_qwen3-4b_regen.jsonl
```

## 5. Training

### Quick Start (8x H200)

```bash
sbatch jobs/train_qwen3_4b_eagle3.sh
```

This submits the full training job with:
- 8 GPUs, DP=8, TP=1
- batch_size=2 per GPU (effective=16)
- 10 epochs, lr=1e-4, max_length=4096
- wandb logging enabled

### Manual Launch (for debugging)

```bash
# Single GPU test
bash examples/run_qwen3_4b_eagle3_online.sh 1 1

# 8 GPU full training
bash examples/run_qwen3_4b_eagle3_online.sh 8 1
```

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--num-epochs` | 10 | Training epochs |
| `--batch-size` | 1-2 | Per-GPU batch size |
| `--learning-rate` | 1e-4 | Initial learning rate |
| `--max-length` | 4096 | Max sequence length |
| `--warmup-ratio` | 0.015 | LR warmup ratio |
| `--max-grad-norm` | 0.5 | Gradient clipping norm |
| `--ttt-length` | 7 | Test-Time Training length |
| `--tp-size` | 1 | Tensor parallelism (1 for 4B model) |
| `--chat-template` | qwen | Chat template (`qwen` for Qwen3-4B) |
| `--save-interval` | 5000 | Checkpoint save interval |

### Training Monitoring

```bash
# Check job status
squeue -u chuyi2024

# View training log
tail -f jobs/train_qwen3_4b_eagle3_<jobid>.log

# Cancel job
scancel <jobid>
```

Wandb dashboard: training loss, learning rate, and throughput are logged automatically.

## 6. Post-Training: Benchmark

After training, benchmark the draft model with SGLang:

```bash
python3 -m sglang.launch_server \
    --model Qwen/Qwen3-4B \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path ./outputs/qwen3-4b-eagle3-sharegpt \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4
```

Or submit via SLURM:

```bash
sbatch jobs/bench_eagle3.sh
```

## 7. Project Structure

```
SpecForge/
├── scripts/                # Training & data preparation scripts
│   ├── train_eagle3.py     # EAGLE3 online training entry point
│   ├── train_dflash.py     # DFlash training entry point
│   ├── prepare_data.py     # Dataset preparation
│   └── regenerate_train_data.py
├── configs/                # Draft model configs
│   ├── qwen3-4b-eagle3.json    # <-- Our config
│   ├── qwen3-8b-eagle3.json
│   └── ...
├── examples/               # Example training scripts
│   ├── run_qwen3_4b_eagle3_online.sh  # <-- Our example
│   └── ...
├── jobs/                   # SLURM job scripts
│   ├── train_qwen3_4b_eagle3.sh  # <-- Our 8x H200 job
│   ├── build_flash_attn.sh
│   ├── bench_eagle3.sh
│   └── check_cuda.sh
├── specforge/              # Source code
│   ├── modeling/           # Model implementations (Qwen3 supported)
│   ├── data/               # Data processing & chat templates
│   ├── core/               # EAGLE3 & DFlash training wrappers
│   └── ...
├── cache/dataset/          # Prepared datasets
└── outputs/                # Training checkpoints
```

## 8. SLURM Reference

All submission scripts must include:

```bash
#!/bin/bash
#SBATCH --account=hmt03
#SBATCH --partition=h200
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
sbatch jobs/xxx.sh          # Submit
squeue -u chuyi2024         # Check status
scancel <jobid>             # Cancel
cat jobs/xxx_<jobid>.log    # View output
bash gpustat.sh             # Check GPU availability (from parent dir)
```

## 9. Checklist

1. [x] SSH password-free + login002 direct connection
2. [x] Conda environment (Python 3.11)
3. [x] CUDA environment confirmed (nvcc 12.8, GCC 11.5)
4. [ ] PyTorch installation (tmux download)
5. [ ] SpecForge installation (`pip install -v .`)
6. [ ] Flash Attention build (`sbatch jobs/build_flash_attn.sh`)
7. [ ] Data preparation (`python scripts/prepare_data.py --dataset sharegpt`)
8. [ ] Training (`sbatch jobs/train_qwen3_4b_eagle3.sh`)
9. [ ] Benchmark (`sbatch jobs/bench_eagle3.sh`)
