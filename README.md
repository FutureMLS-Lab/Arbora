# SpecForge 环境配置文档

## 1. 服务器信息

| 项目 | 值 |
|------|-----|
| 登录节点 | **login002**（login001 的 SLURM 状态异常，不要用） |
| SSH Host | `gpupcy2`（经 login001 跳转到 login002） |
| 用户名 | `chuyi2024` |
| SLURM Account | `hmt03`（所有 sbatch 必须加 `--account=hmt03`） |
| 工作目录 | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |

## 2. SSH 配置

### Windows SSH Config

文件位置：`C:\Users\wyz16\.ssh\config`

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

### 连接方式

- **Cursor Remote SSH**：选择 `gpupcy2`，直接连 login002
- **PowerShell**：`ssh gpupcy2`
- **前提**：Windows 上 Clash 代理（`127.0.0.1:7897`）需要开着

### 免密登录

已配置。公钥（`~/.ssh/id_ed25519.pub`）已添加到服务器 `~/.ssh/authorized_keys`。

## 3. Conda 环境

| 项目 | 值 |
|------|-----|
| Conda 路径 | `/data/home/chuyi2024/miniconda3` |
| 环境名 | `specforge` |
| 环境路径 | `/data/home/chuyi2024/miniconda3/envs/specforge` |
| Python | 3.11.13 |

## 4. PyTorch 安装

服务器下载国外源较慢（~40-80 kB/s）。推荐用 tmux 防断连后台下载：

```bash
tmux new -s install
conda activate specforge
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --no-deps
pip install sympy networkx jinja2 filelock "typing-extensions>=4.10" "fsspec>=0.8.5"
```

`--no-deps` 跳过 nvidia-cudnn / nvidia-cuda-nvrtc 等大包（服务器 `/usr/local/cuda-12.8` 已有），大幅减少下载量。

断连后重新查看：`tmux attach -t install`

## 5. SLURM 脚本模板

所有提交脚本必须包含：

```bash
#!/bin/bash
#SBATCH --account=hmt03
#SBATCH --partition=h200          # 按需改分区
#SBATCH --gres=gpu:1              # 按需改 GPU 数量
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --output=jobs/xxx_%j.log
#SBATCH --error=jobs/xxx_%j.log

# ── 环境初始化（固定写法）──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# ── 以下写具体任务 ──
```

### 常用命令

```bash
sbatch jobs/xxx.sh          # 提交
squeue -u chuyi2024         # 查看状态
scancel <jobid>             # 取消
cat jobs/xxx_<jobid>.log    # 查看输出
```

## 6. 项目目录结构

```
speculative-decoding/
├── gpustat.sh                  # 集群 GPU 状态查看工具（bash gpustat.sh）
└── SpecForge/
    ├── scripts/                # SpecForge 自带训练/数据脚本
    ├── configs/                # Draft model 配置
    ├── examples/               # 官方示例训练脚本
    ├── specforge/              # SpecForge 源码
    ├── cache/dataset/          # prepare_data.py 生成的数据
    ├── outputs/                # 训练输出（checkpoint）
    └── jobs/                   # SLURM 提交脚本
        ├── check_cuda.sh
        ├── build_flash_attn.sh
        ├── train_eagle3.sh
        └── bench_eagle3.sh
```

## 7. 集群状态查看

```bash
cd /data/home/chuyi2024/rw/speculative-decoding
bash gpustat.sh
```

显示所有 GPU 节点的占用/空闲数、运行中的 job、排队情况。

## 8. 待完成步骤

1. [x] SSH 免密 + login002 直连
2. [x] Conda 环境创建（Python 3.11）
3. [x] CUDA 环境确认（nvcc 12.8, GCC 11.5）
4. [ ] PyTorch 安装（tmux 下载中）
5. [ ] SpecForge 安装（`pip install -v .`）
6. [ ] Flash Attention 编译（`sbatch jobs/build_flash_attn.sh`）
7. [ ] 数据准备（`python scripts/prepare_data.py --dataset sharegpt`）
8. [ ] 检查 SpecForge 的 Qwen3 config 和 chat template
9. [ ] 训练（`sbatch jobs/train_eagle3.sh`）
10. [ ] Benchmark（`sbatch jobs/bench_eagle3.sh`）