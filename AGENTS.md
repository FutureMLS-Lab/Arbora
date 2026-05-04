# AGENTS.md — 集群实验工程与 AI Agent 操作通用手册

本文件是本仓库面向 AI agent（Claude Code / Codex / Cursor）的 **canonical 文档**。
**新 session 进来必读 §0**；其它各部分按需查。

- **§0**（**Quick start**）：项目边界、双向 git 工作流、Claude 权限分级、SSH 操作手册、当前项目状态、关键文档索引。新 session 起步只看这一节就够开始干活。`§0.1 / §0.2` 是 project-specific（每次接入新项目要更新）；`§0.3–§0.7` 是 cross-project 通用模板（新项目直接复用）。
- **Part A（§1–§3）**：hmt03 集群基础设施模板（SLURM 头部、conda、CUDA、NCCL、目录约定）。**完全跨项目通用**，新项目直接复用。
- **Part B（§4–§12）**：以 **SpecForge / Aurora-demo1** 为已落地实例的训练 / bench / 评估 / α_k 命令、事故表、文件速查。**项目特有**——接入新项目时这部分要重写，但目录组织、wave 分发、preflight+smoke 等**模式**可以照搬。Aurora-demo1 自身的 phase 表 + 命令在 `experiments/Aurora-demo1/README.md`（1968 行），本文件 Part B 主要落 SpecForge draft-demo1/demo2 的命令模板。
- **Part C（§13）**：AI Agent 操作纪律（长内容走工具参数、子代理收口、retry 换策略等）。**完全跨项目通用，一字不改**。
- **Part D（§14）**：新项目接入流程模板 + 占位 stub。

---

# §0 — Quick start （Claude / Codex / Cursor 必读）

## §0.1 当前项目状态  *[PROJECT-SPECIFIC, 2026-05-04]*

- **论文**：Domain-shift Forgetting in Online Speculative Decoding，**EMNLP submission**（师兄 2026-05-02 confirm 走 EMNLP）
- **主实验目录**：`experiments/Aurora-demo1/`
- **主图（headline）**：`experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png` — codetwice (drop +0.022) vs 4round (drop +0.388) = **18× isolation drop ratio**，cross-seed 16.5×
- **完成度**：seed=42 全套 ✅；seed=43 cross-seed replicate **3/4** ✅（codetwice / 4round / sequential）；shuffled seed=43 **正在重跑**（job 84833，gpuh2001，~10h 预计）
- **当前主要工作**：写论文 / 整理 figure 索引 / 等 shuffled seed=43 完了补图 / debug 分析脚本
- **不要做**：动训练 pipeline 核心逻辑（`specforge/core/`、`scripts/train_eagle3.py`、`_run_aurora_core.sh`）——已冻结，cross-seed reproducibility 靠它们没改。**收尾期不接受"顺便重构"**。

> ⚠️ **Aurora 命名歧义**：本项目里 Aurora = `togethercomputer/aurora`（online speculator training framework，arXiv:2602.06932），**不是** §14.2 那个 Microsoft Aurora（Earth System foundation model）。后者是从未真正接入的占位章节，可以无视。

## §0.2 关键文档索引  *[PROJECT-SPECIFIC]*

| 文档 | 用途 | 何时读 |
|---|---|---|
| `experiments/Aurora-demo1/Outline.md` | paper 大纲 + 量化结果 + 完整 figure 索引 | 关于 paper 论点 / 数字 / 图位置——**真相之源** |
| `experiments/Aurora-demo1/README.md` | phase 跟踪表 + 命令历史 + 事故记录（1968 行 ≈ 65k token，**必须 offset/limit 分段读**——先读顶 50 行的"当前进度"表） | 涉及 Aurora-demo1 跑过什么 / 怎么跑 / 踩过什么坑 |
| 本文件 §1–§14 | 集群基础设施 + SpecForge 命令 + agent 纪律 | SLURM / sbatch / NCCL / 离线模式 / agent 元规则 |
| `experiments/draft-demo2/README.md` | 6×5 cross-domain matrix（forgetting paper §5.1 prerequisite） | vocab-coverage / mix_no_math ablation / Outline Fig 1-2 |
| `README.md`（仓库根） | SpecForge 上游 phase 1-3 历史（flash-v1/v2、flex-v2、draft-demo1） | 仅作 reference，paper 不直接引用 |
| `CODEX_REVIEW_PROMPT.md`（仓库根） | 喂 codex 跑代码 review 时的 prompt | 仅在 user 明确要 codex review 时更新 |

> Outline.md / Aurora-demo1 README.md 数字若不一致——**以 Outline.md 为准**。

## §0.3 工作流：远程执行 + 本地编辑（双向 git 同步）  *[REUSABLE]*

这是一个**远程执行的研究项目**：本地工作区**不跑任何东西**。

| 端 | 作用 |
|---|---|
| **本地（Windows）** | 编辑代码 / 读 markdown / 和 Claude 讨论 / 本地 commit |
| **远程服务器**（SSH alias `gpupcy2` = `login002`，仓库根 `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`） | 跑训练 / bench / 分析 / 出图，所有依赖、数据、ckpt、log、`vendor/` 都只在这里 |
| **GitHub branch**（`claude/phase6-experiment-handoff-vhQTe`） | 双向通道：代码本地→服务器，结果服务器→本地 |

**两条同步通道**（双向 git，没有 rsync / scp / 别的）：

```
代码：    本地编辑 → git commit → git push  ─────►  服务器 git pull → 在那边跑
结果：    服务器 SSH 跑 viz → git add figures/ + summary.txt → git commit → git push  ─────►  本地 git pull → 看图
```

`results/*.csv` / `checkpoints/` / `logs/` / `vendor/` 在 `.gitignore` 里——**永远不进 git**。同步靠 `figures/<run>/*.png` + `figures/<run>/summary.txt`（viz 脚本自己写出来含数字表，所以图 + summary 一起就够）。

**本地 vs 服务器目录差异**：

| 目录 | 本地 | 服务器 |
|---|---|---|
| `specforge/` / `scripts/` / `benchmarks/` / `experiments/<exp>/*.{sh,py}` | ✅ 完整 | ✅ 完整 |
| `experiments/<exp>/figures/` | ✅ tracked | ✅ tracked （结果同步通道）|
| `experiments/<exp>/{results,checkpoints,logs}/` | ❌ 空 | ✅ gitignored，server-only |
| `experiments/Aurora-demo1/vendor/aurora/` | ❌ 空 | ✅ `setup_aurora.sh` 在登录节点 clone，pin `AURORA_COMMIT`（当前 `cd7d0de`）。**plain git clone，不是 submodule**——升级 vendor 重跑 setup |
| `cache/` | ❌ 空 | ✅ HF cache + datasets jsonl + bench_data |

## §0.4 Claude 权限分级  *[REUSABLE]*

| 档 | 类型 | 例子 | 是否需问 |
|---|---|---|---|
| 1 | 本地：read / Edit / Write | 改 .py / .md / .sh | **不问，直接做** |
| 2 | 本地：`git add` / `commit` / **`push`** | 提交本地编辑 | **不问，直接做** |
| 3 | SSH 只读 | `squeue`、`sacct`、`tail`、`cat`、`ls`、`grep`、`git log/status` | **不问，直接做** |
| 4 | SSH 跑分析 / 可视化脚本 | `python analysis/*.py`、`scripts/visualize_results.py`、`tools/parse_sglang_log.py`、`tools/ingest_event_log.py` | **不问，直接做** |
| 5 | SSH 跑只读 .py 工具 | `tools/track_sequential_job.py`、`tools/monitor_aurora_run.py`、`tools/doctor_aurora_demo1.py`（只 print rm 建议不真删） | **不问，直接做** |
| 6 | SSH 服务器侧 `git add figures/* && git commit && git push` | 提交跑出来的图 | **不问，直接做** |
| 7 | 跑训练 / bench / `sbatch` / `scancel` / 起后台进程 / 起 `python train_*.py` | 任何会消耗 GPU 时长的事 | ❌ **绝对不做，user 自己来** |
| 8 | 删文件（`rm` / `git rm` / 服务器或本地）| 任何破坏性操作 | ⚠️ **先问 user** |

**Push 策略**：档 2 和档 6 都是 commit-then-push。**绝不只 commit 不 push**——本地 commit 服务器拉不到等于没改，服务器 commit 本地拉不到看不到图。例外：user 明说"先看看不要 push"。

## §0.5 SSH 操作手册  *[REUSABLE，命令实例 PROJECT-SPECIFIC]*

```bash
# 一进门看 job 状态
ssh gpupcy2 "squeue -u chuyi2024 -o '%.12i %.30j %.8T %.10M %.10L %.6D %R'"
ssh gpupcy2 "sacct -u chuyi2024 -X --starttime=now-36hours --format=JobID,JobName%30,State,Elapsed,ExitCode,NodeList | tail -30"

# 一进门看 git 同步状态
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git status -sb && git log --oneline -3"

# 看某个 run 的进度（traffic_timeline_live.csv 是 segment-by-segment 进度）
ssh gpupcy2 "cat /data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/results/<run_tag>/traffic_timeline_live.csv"
ssh gpupcy2 "tail -60 /data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/logs/aurora_<run_tag>_<jobid>.log"

# 跑分析脚本（specforge env，Claude 手跑必须显式 conda activate）
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && source /data/home/chuyi2024/miniconda3/etc/profile.d/conda.sh && conda activate specforge && python experiments/Aurora-demo1/analysis/<script>.py <args>'

# 提交服务器侧跑出来的 figure（注意 results/ 是 gitignored，只 add figures/）
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git add experiments/<exp>/figures/<run_tag>/ && git commit -m 'figs(<run_tag>): ...' && git push"
```

跑长命令（>2 分钟）时给 Bash 工具显式传 `timeout`（最大 600000 ms），或者用 `nohup ... &` + `tail -f` 模式。

## §0.6 GPU 节点离线模式（关键约束）  *[REUSABLE]*

GPU 节点（`gpuh2001`/`gpuh2002`）**没有外网**，登录节点（`gpupcy2`/`login002`）有。所以：

- HF / pip / `git clone` 必须在**登录节点**做（`HF_ENDPOINT=https://hf-mirror.com`）
- sbatch 脚本头里**必须**有 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`
- 提交 sbatch 前模型 / 数据 cache 必须已经预热到 `~/.cache/huggingface` 或 `./cache/`
- Claude SSH 默认进的是登录节点；**不要主动 srun 进 GPU 节点**——除非 user 让，且只读

详细 cluster 规则见下方 Part A（§1–§3）。

## §0.7 环境配置  *[REUSABLE 模板，包名 PROJECT-SPECIFIC]*

本仓库**两个独立 conda env**，用错会 `ModuleNotFoundError`。每个 env 一项目一份，避免依赖污染：

| env | 用途 | 创建方式 | 锚定文件 |
|---|---|---|---|
| **`specforge`** | SpecForge 主库 / `benchmarks/bench_eagle3.py` / 所有 analysis & 出图脚本 / cluster 上 git / sbatch / squeue / sacct | 手动 pip install（见下方流程）| `pyproject.toml` + `requirements.txt` (pin 锁) |
| **`aurora`** | Aurora 训练 (`run_aurora_*.sh` 内部 activate) / `vendor/aurora/tools/convert_to_hf.py` 跑 DCP→HF convert | `bash experiments/Aurora-demo1/setup_aurora.sh`（一键登录节点跑） | `experiments/Aurora-demo1/vendor/aurora/{environment.yml, pyproject.toml}`（vendor 上游 pin） |

**判断规则**：脚本入口 import `aurora.*` 或 `_sglang` → `aurora` env；其它 → `specforge` env。

### §0.7.1 SpecForge env 一次性安装（登录节点，需要外网）

```bash
# 1. 创 env
conda create -n specforge python=3.11 -y
conda activate specforge

# 2. PyTorch（NVIDIA CUDA 12.8 wheel）
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# 3. 主依赖（所有 pin 在 requirements.txt）
pip install -r requirements.txt

# 4. SpecForge 本仓库（不带 deps，避免和 requirements.txt 冲突）
pip install -v . --no-deps

# 5. 校验
python scripts/check_deps.py

# 6. （可选）flash-attn — 需 GPU 节点编译，登录节点没 GPU，必须 sbatch
sbatch jobs/build_flash_attn.sh
```

### §0.7.2 Aurora env 一次性安装（登录节点）

```bash
# setup_aurora.sh 自动做：
#   (a) git clone https://github.com/togethercomputer/aurora.git → vendor/aurora（pin AURORA_COMMIT）
#   (b) git clone https://github.com/sgl-project/sglang.git → vendor/aurora/_sglang（fork）
#   (c) conda env create -n aurora -f vendor/aurora/environment.yml（python=3.12 + uv）
#   (d) uv pip install -e vendor/aurora（dependencies 从 vendor 的 pyproject.toml 取）
#   (e) HF cache 复用 specforge 已下好的 Qwen3-4B
bash experiments/Aurora-demo1/setup_aurora.sh
```

`aurora` env 里 `pip list` 会看到 `aurora==0.0.1` editable install 指向 `vendor/aurora/`——**不要直接 `pip install -r` 任何东西到 aurora env**，所有改动经 `setup_aurora.sh` 走，跨机器才能复现。

### §0.7.3 GPU 节点（无外网）激活模板

```bash
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge       # 或 aurora
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

详细 NCCL / 离线 / 端口规则见 Part A §3。

## §0.8 Commit message 约定  *[REUSABLE]*

格式：`<type>(<scope>): <subject>`——subject 用祈使现在时，整行 ≤ 72 chars。

| type | 用途 |
|---|---|
| `feat` | 新功能 / 新内容（新实验、新分析脚本、新 figure 套件、新 traffic shape）|
| `fix` | bug 修复（脚本错误 / 配置错值 / 数据 leak）|
| `update` | 一般更新 / 补充改动（结果数字 refresh / 状态备注 / 新 cross-seed 数据点 / pin 升级）|
| `refactor` | 重构不改行为（代码移动 / 重命名 / 提取函数 / 合并 helper）|
| `docs` | 纯文档（README / Outline / AGENTS.md / 注释）|
| `style` | 排版 / 格式（不改逻辑：black / ruff fix / 缩进 / 空行）|
| `test` | 测试相关（新 test / 修 test / 扩 fixture）|
| `remove` | 删除内容（废弃文件 / 死代码 / 旧 figure / 过时章节）|

`<scope>` 用 module / experiment / file 名（小写，下划线或连字符）；可省。**body**（commit 第一行下空一行后续行）写"为什么这么改"和测试结果，不重复"改了什么"——diff 已经说了。

例（取自本仓库实际 commit）：

- `feat(phase6): cross-seed seed=43 isolation drop figure (16.5× ratio)`
- `fix(_run_aurora_core): default segment timeout 1800s → 14400s for full PER_SEG=24K`
- `update(Outline): shuffled seed=43 re-submit note (job 84544 cache-flush race)`
- `docs(AGENTS): consolidate CLAUDE.md into §0`
- `refactor(forgetting_metrics_4round): occurrence-based round indexing`
- `style(analysis): black + ruff on phase6 plotting scripts`
- `test(parse_sglang_log): add fixture for shuffled-mode log header`
- `remove(figures/phase4): obsolete extreme-PER_SEG figs (Scylla split out to other paper)`

**额外**：figure-only commit 走 `feat(figs:<run_tag>): ...` 或 `update(figs:<run_tag>): ...`，scope 用 `figs:<run_tag>` 让 git log 一眼看出是 server-side 出图 commit。

## §0.9 与 §13（agent 纪律）的关系  *[REUSABLE]*

§13（Part C）是本仓库**跨项目 canonical 的 agent 纪律**章节，**禁止 paraphrase**到 §0。但有两条要在 §0 强调（因为它们和工作流挂钩）：

- 写完即 commit + **push**（§0.4 档 2/6 把 §13.7 加强成"绝不只 commit 不 push"）
- ≥ 100 行内容走 `Write` / `Edit` 工具参数提交，不在对话正文流式（§13.1）

其它 6 条（6–8 文件读完要么动手要么派子代理 / retry 换策略 / etc.）见 §13。

---

# Part A — 集群基础设施（通用，跨项目复用）

> 以下 §1–§3 是 hmt03 集群本身的属性，与具体项目无关。新项目接入时直接抄用，**只需要把 `cd <project_root>` 与 `conda activate <env>` 两处替换为新项目自己的值**。

## 1. 集群与硬件

| 项 | 值 |
|---|---|
| 调度器 | SLURM |
| Account | `hmt03` |
| Partition | `h200` |
| 训练节点 | `gpuh2001`（demo2 训练默认） / `gpuh2002`（demo1 训练 + 所有 bench/α_k） |
| 单节点 GPU | 8 × H200（每卡 ~141GB 显存） |
| CPU / Mem | `--cpus-per-task=192`，`--mem=1900G` |
| Conda 安装位置 | `/data/home/chuyi2024/miniconda3`（项目无关，env 名各项目自定）|
| CUDA | `/usr/local/cuda-12.8` |
| 项目根目录约定 | `/data/home/<user>/rw/<sub>/<project>`（SpecForge: `.../speculative-decoding/SpecForge`；Aurora: 见 §14.2 待填）|

> **关键差异**：**所有 GPU 节点（`gpuh2001` / `gpuh2002`）都无出网**，访问不到 `hf-mirror.com` 或任何外部 HF 资源；compute 节点上的脚本**必须**全部强制 HF 离线。只有登录节点能联网；模型 / 数据集 / pip 依赖必须先在登录节点上预热好（HF cache / conda env），GPU 节点才能命中。

---

## 2. SLURM 头部模板

所有 sbatch 脚本统一用下面这套头部（按用途调 `--time` 与 `--gres`）：

```bash
#!/bin/bash
#SBATCH --job-name=<your-job>
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002          # 训练可改 gpuh2001；要让 SLURM 自选就删这行
#SBATCH --gres=gpu:8                 # α_k / bench 用 8；prepare_vocab 之类用 1
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/<exp>/logs/<name>_%j.log
#SBATCH --error=experiments/<exp>/logs/<name>_%j.log
```

经验时长：训练 50K × 6 epoch ≈ 2.3h / domain；ShareGPT 120K × 6 epoch ≈ 5–6h；bench matrix（30 cell）≈ 1.5h；bench all-ckpts（180 cell）≈ 3.5h；α_k（30 cell）≈ 2.7h。

---

## 3. 环境激活（脚本头里固定写）

### 训练节点（gpuh2001 / gpuh2002，**必须全离线**）

```bash
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

### Bench / α_k 节点（gpuh2001 / gpuh2002，与训练节点同样必须全离线）

```bash
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

> 模型 / 数据集**必须**在**登录节点**上用 `HF_ENDPOINT=https://hf-mirror.com` 预热到 `~/.cache/huggingface` 或仓库里的 `./cache/`，GPU 节点才能读到。GPU 节点设 `HF_ENDPOINT` 也没用——网都不通。

---

# Part B — 项目实例：SpecForge（draft-demo1 / draft-demo2）

> 以下 §4–§12 是 SpecForge 这一具体项目的训练 / bench / α_k 命令与事故表。**接入新项目时，整段需要按新项目重写**（命令、参数、数据路径、bench 工具都不一样）。但**模式**可以照抄：目录树骨架、`find_final_ckpt()` 取最新 ckpt、wave 8 卡分发、preflight+smoke 两阶段验证、SLURM 僵尸 job 修复——这些通用模式新项目继续用。

## 4. 目录约定

```text
SpecForge/
├── cache/
│   ├── dataset/                    # 训练/eval jsonl 都放这里
│   │   ├── sharegpt_train.jsonl                  # demo1 用
│   │   ├── onlinesd_<domain>_50k.jsonl           # demo2 prompt-only
│   │   ├── onlinesd_<domain>_50k_with_resp.jsonl # demo2 训练真用这份
│   │   └── onlinesd_eval_<domain>.jsonl          # demo2 eval split
│   ├── bench_data/                 # mtbench / gsm8k / math500 缓存
│   └── compiled_kernels/           # TorchInductor cache
├── configs/
│   └── qwen3-4b-eagle3.json        # draft 模型架构配置
├── scripts/
│   └── train_eagle3.py             # 通用训练入口
├── benchmarks/
│   └── bench_eagle3.py             # 通用 bench 入口
└── experiments/<exp_name>/
    ├── train.sh                    # sbatch 训练脚本
    ├── bench_*.sh                  # sbatch bench 脚本
    ├── analysis/                   # 出图 / 解析脚本
    ├── checkpoints/<domain>/epoch_<e>_step_<s>/   # SpecForge 写出格式
    ├── results/                    # bench / α_k 输出 jsonl
    ├── figures/                    # 出图
    └── logs/                       # SLURM stdout/stderr
```

> SpecForge 的 ckpt 命名是 `epoch_<e>_step_<s>/`，**不要硬编码 step**；统一用 `ls -d epoch_*_step_* | sort -V | tail -1` 取最后一个。

---

## 5. 训练（基于 demo1 / demo2 实测稳定的一组超参）

```bash
torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs 6 \
    --batch-size 2 \                  # 8 卡 × 2 = effective BS 16
    --learning-rate 1e-4 \            # 与 BS=16 配套（BS=8 时用 5e-5）
    --weight-decay 0.01 \             # demo1 之后必加，避免过拟合
    --max-length 4096 \
    --warmup-ratio 0.03 \
    --max-grad-norm 0.5 \
    --ttt-length 7 \
    --chat-template qwen \
    --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 \
    --target-model-backend sglang \
    --build-dataset-num-proc 64 \
    --dataloader-num-workers 4 \
    --dist-timeout 60 \
    --log-interval 50 \
    --save-interval 3125 \            # 50K × 6 epoch 时 = 1 ckpt/epoch
    --seed 42 \
    --report-to tensorboard           # 必加！demo1 用 none 把 acc_0~acc_6 漏掉了
```

**经验**：
- `effective BS = batch_size × num_gpus`，LR 与 BS 线性同比缩放。
- `save-interval` 按 "1 ckpt / epoch" 来设：`steps_per_epoch = N // effective_BS`。
- `--report-to tensorboard` **必须开**，否则 tqdm 会覆盖逐 token acc。
- `--seed 42` 用于消融对照，必须固定。

---

## 6. Benchmark（speculative decoding 实测 accept length）

```bash
CUDA_VISIBLE_DEVICES=$GPU \
python benchmarks/bench_eagle3.py \
    --model-path Qwen/Qwen3-4B \
    --speculative-draft-model-path "$CKPT_DIR" \
    --speculative-algorithm EAGLE3 \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \           # 链式优于树形（topk>1 accept length 反降）
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 \
    --port $((31000 + GPU)) \              # 多 GPU 并行时端口必须分开
    --tp-size 1 \
    --config-list "1,3,1,4" \              # BS,steps,topk,draft_tokens
    --benchmark-list mtbench gsm8k math500 \
    --output-dir "$RESULTS_DIR" \
    --name "$TAG"
```

要 baseline（target-only）就把 `--config-list` 设成 `"1,0,0,0"`，**只需在任一 ckpt 上跑一次**，结果与 draft ckpt 无关。

**8 卡并行 wave 模式**（参考 `bench_all_ckpts.sh`）：
```bash
PIDS=()
for g in $(seq 0 7); do
    bench_one $g "${CKPTS[$((i+g))]}" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done
```

> bench 不要 `set -e`+裸 wait — 任一 ckpt 挂了会把整波拽掉。用 `wait pid || true` 兜底，并把失败 cell 写进 `failures.log`。

---

## 7. α_k offline 测量（per-token accept rate）

`bench_eagle3.py` 给的是 accept_length；要看逐 token α_k 必须额外跑：

```bash
torchrun --standalone --nproc_per_node 1 --master_port $((29500+GPU)) \
    experiments/<exp>/analysis/eval_per_token_accept.py \
    --target Qwen/Qwen3-4B \
    --draft "$CKPT" \
    --eval-jsonl "./cache/dataset/onlinesd_eval_${EVAL}.jsonl" \
    --train-domain "$TRAIN" \
    --eval-domain "$EVAL" \
    --num-prompts 200 \
    --max-new-tokens 256 \
    --ttt-length 7 \
    --seed 42 \
    --out "results/alpha_k/${TRAIN}__${EVAL}.json"
```

**坑**：`HFEagle3TargetModel.from_pretrained` 内部调 `get_tp_group()`，**必须** `torchrun` 起，不能裸 `python`。每个并行进程要不同 `--master_port`。

---

## 8. 单一 domain demo（demo1 风格）端到端

```bash
sbatch experiments/<exp>/train.sh
squeue -u $USER
tail -f experiments/<exp>/logs/train_*.log
sbatch experiments/<exp>/bench_all.sh        # 训练完后或排依赖也行
python experiments/<exp>/analysis/parse_train_acc.py logs/train_<jid>.log
python experiments/<exp>/analysis/compare_results.py results/
python experiments/<exp>/analysis/visualize_results.py results/
```

## 9. 多 domain matrix（demo2 风格）端到端

```bash
# 1) 数据：登录节点拉 prompt-only jsonl
python experiments/<exp>/prepare_data.py
bash   experiments/<exp>/preflight.sh             # 无 GPU 数据完整性检查

# 2) 补 assistant response（必须！prompt-only 训练 loss 会全 0）
sbatch experiments/<exp>/generate_responses.sh full   # ~56 min

# 3) 训练 6/7 个 domain
for d in chat code commonsense finance math mixed; do
    sbatch experiments/<exp>/train.sh "$d"
done

# 4) bench
sbatch experiments/<exp>/bench_matrix.sh        # 6×5 final ckpt
sbatch experiments/<exp>/bench_all_ckpts.sh     # 6×6×5 收敛曲线

# 5) α_k
sbatch experiments/<exp>/eval_alpha.sh

# 6) 出图
python experiments/<exp>/analysis/build_matrix.py        results/matrix --out figures/matrix.png --csv figures/matrix.csv
python experiments/<exp>/analysis/diag_vs_offdiag.py     results/matrix --out-dir figures
python experiments/<exp>/analysis/convergence_curves.py  results/matrix-all --out-dir figures
python experiments/<exp>/analysis/alpha_k_analysis.py    results/alpha_k --bench-dir results/matrix --out-dir figures
python experiments/<exp>/analysis/vocab_coverage_matrix.py --alpha-dir results/alpha_k --bench-dir results/matrix --out-dir figures
```

---

## 10. 常见事故与排查

| 症状 | 根因 / 修法 |
|---|---|
| 训练 `acc=0`、`loss=0` | jsonl 是 prompt-only，缺 assistant turn → 先跑 `generate_responses.sh full` |
| bench `accept_length ≈ 1.0` | ckpt 没训好或加载失败 → `grep WARN logs/bench_*.log` |
| α_k cell 秒挂 | GPU 节点无出网，HF 找不到 → 确认三个 `*_OFFLINE=1` 都设了 |
| 模型 / 数据找不到 | GPU 节点无出网 → 必须先在登录节点用镜像预热 `~/.cache/huggingface` |
| analysis 脚本卡 HEAD 请求 | login 节点 DNS 抽风 → `HF_HUB_OFFLINE=1 python ...` 跳过探测 |
| 某 ckpt step 数对不上 | 不要硬编码 step；统一 `ls epoch_*_step_* \| sort -V \| tail -1` |
| `sbatch --wrap` job 永久 PD，`Command=(null)` | SLURM 僵尸 job：上游 `--dependency` 被 cancel → `scancel` 整条断链 + 手工执行 wrap 内动作 + 重新无依赖 sbatch |
| `set -euo pipefail` 下一个 cell 挂掉整波退出 | 改成 `if python ...; then ... else 记录失败 fi`，`wait $pid \|\| true` |
| port 冲突 | bench/α_k 多进程必须 `--port $((31000+GPU))` / `--master_port $((29500+GPU))` |

---

## 11. 提交前 checklist

1. `sbatch` 脚本头里 `--account=hmt03 --partition=h200` 都写了。
2. **所有 GPU 节点（gpuh2001 / gpuh2002）**脚本三个 `*_OFFLINE=1` 都设了；只有**登录节点**上的脚本才能 / 才需要设 `HF_ENDPOINT=https://hf-mirror.com` 预热 cache。
3. `cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge` 写在脚本里（绝对路径，避免被 sbatch cwd 影响）。
4. 训练参数：`--seed 42`、`--report-to tensorboard`、`--weight-decay 0.01` 都写了。
5. 不硬编码 ckpt step；用 `find_final_ckpt()` 取最后一个 `epoch_*_step_*`。
6. log 写到 `experiments/<exp>/logs/`，`mkdir -p` 在脚本里做。
7. 跑大任务前先做 preflight（无 GPU 数据检查）+ smoke run（5K × 3 epoch ~15 min 验证 acc 非零）。
8. 训练开跑前 30 分钟必须人工 `grep "acc=" logs/train_*.log` 确认 acc 非零。

---

## 12. 关键文件速查

| 用途 | 参考脚本 |
|---|---|
| 单 domain SLURM 训练（demo1 / sharegpt）| `experiments/draft-demo1/train.sh` |
| 单 domain SLURM 训练（demo2 / onlinesd）| `experiments/draft-demo2/train.sh` |
| 多 domain bench 矩阵 | `experiments/draft-demo2/bench_matrix.sh` |
| 全 ckpt 收敛曲线 bench | `experiments/draft-demo2/bench_all_ckpts.sh` |
| α_k offline 测量 | `experiments/draft-demo2/eval_alpha.sh` |
| 数据补 assistant turn | `experiments/draft-demo2/generate_responses.sh` |
| 共享 vocab mapping（消除 vocab 混杂）| `experiments/draft-demo2/prepare_shared_vocab_mapping.sh` |
| 无 GPU 数据完整性检查 | `experiments/draft-demo2/preflight.sh` |
| Smoke 训练（5K × 3ep 验证 pipeline）| `experiments/draft-demo2/train_smoke.sh` |

---

# Part C — AI Agent 操作纪律（通用，跨项目一字不改）

> §13 完整套用到任何在本集群上工作的 AI agent（Claude Code / Codex / Cursor / Aider 等），新项目接入时**禁止改动这一部分**。如确需新增规则，应在原仓库（`ryanw0608/specforge-1`）改完后，所有 downstream 项目同步拉取。

## 13. AI Agent 在本仓库的操作纪律

> 本节面向 Claude Code / Codex / Cursor 等 AI 助手在本仓库执行多步任务时的元规则。规则均提炼自本仓库实测的失败案例（包括本文件的诞生过程），每条都有可追的事故根因。
>
> **质量契约（必须先读，不可跳过）**——本节所有规则**禁止**被以下任一方式解读：
>
> 1. ❌ "为了避免超时，少 think 几步" — 规则要求的是**让 thinking 显式落到 token 流或子代理 context 里**，总体推理深度不变甚至更高（显式骨架天然比隐式 thinking 更结构化、更可复用）。
> 2. ❌ "为了避免超时，少读几个文件" — 规则要求的是**主对话 context 收口 + 子代理延展调研**，总信息量持平或更多，只是把"读"从主 context 迁到子 context，不污染主线。
> 3. ❌ "为了避免超时，把内容写短" — 规则要求的是**同样长度的内容走更可靠的传输通道**（工具参数 vs 流式对话正文），**禁止任何字数 / 章节 / 细节压缩**。
> 4. ❌ "为了避免超时，跳过自审/校对" — 规则要求的是**增量产出，每段独立可审**，所以 review 密度只增不减。
>
> 一句话原则：**规则只动产出形式与传输通道，绝不动思考深度、信息密度、校对严谨度**。任何看起来在用质量换 robustness 的"应用方式"都是**误用**，应立即回退到原写法。下面每条规则末尾的"质量影响：正向"都是这一契约的具体落地，不是修辞。

### 13.1 长内容（≥ 100 行的 md / 代码 / 配置）必须经工具参数落盘，不走对话正文

把整篇内容塞进 `Write` 的 `content` 参数或 `Edit` 的 `new_string` 提交，不要在 assistant user-visible text 里把正文逐 token 流式吐出来。
- 原理：tool call 参数是**一次性序列化提交**，不存在生成中途的 idle 窗口；user-visible 长正文是流式 token，任意一段较长 thinking 或停顿都可能被判 stream idle、连接中断、partial response 被截断。
- 质量影响：**正向**——工具参数提交意味着内容在落盘时已经完整成型，不会因为中断而留半成品；user 也不会被巨长的对话块淹没，更聚焦关键决策。
- 适用：md 文档、长 patch、sbatch / shell 脚本、json/yaml 配置。
- 不适用：给 user 的简短总结、决策说明、状态更新——这些就该走对话正文。

### 13.2 大 context + 长 thinking + 长正文是"三毒"，绝不能同时叠加

读了 10+ 文件后，下一步只允许从下面两条选一：
1. **立刻进 tool call**（Read / Write / Bash / Edit），让 token 流持续输出；
2. **先用 1–3 句话把骨架 commit 出来**（章节列表 / 函数签名 / 数据流图），再开始填充正文。把"思考"显式落到 token 流里，避免 hidden thinking 阶段超时。
- 反面教材：本文件第一次和第二次生成时，都走了"读够 14 个文件 → 长 thinking → 紧接着输出 ~300 行 markdown"的路径，两次都被 stream idle 截断。第三次把 thinking 压成"已经摸清了，开始写"一句话 + 直接进 Write，才一次过。
- **关键澄清——thinking 没被砍，是被外化了**：第三次成功不是"我没想"，而是前两次失败的迭代里章节 / 原始材料 / 表格字段已经被反复打磨成型，落到 Write 那一刻是"翻译已成型的结构"，不是"边想边写"。如果是首次面对该任务、结构尚未成型，**正确做法是先用对话正文显式写出骨架**（比如"§A 集群 / §B 环境 / §C 训练 / §D bench / §E α_k / §F 排查"一行一节），再进 Write —— **绝不**是跳过思考直接写。
- 反例（要避免）：把"压缩 thinking"理解成"放弃推理"，于是匆匆动手 → 输出错配 / 结构散乱。这是误用，应回退到 Plan 子代理（`subagent_type=Plan`）显式产出大纲。
- 质量影响：**正向**——预先 commit 骨架本来就是长文档/复杂代码的高质量写法；规则只是把"做事顺序"摆正。隐式 thinking → 显式骨架是无损甚至增益的转化，**不是 trade-off**。

### 13.3 调研类任务及早收口

读到第 6–8 个文件时主动评估：剩下的信息是否还在带来 marginal value？
- 经验线：单任务调研 file read 超过 ~8 次仍未动手，**大概率是在过度收集**。继续读不是在变 thorough，而是在让 context 继续膨胀，挤压后续生成预算。
- 解法：要么 commit 当前结论开始动手，要么把还需要查的子问题派给 `Agent` 子代理（`subagent_type=Explore` 或 `general-purpose`），让子代理在隔离 context 里读完后只回主对话**摘要**，不污染主 context。
- **关键澄清——信息深度没被砍，是被换了载体**：子代理在隔离 context 里能读到主对话本来想读的全部文件，**甚至更多**（不受主 context 预算约束）；返回摘要里若遗漏关键细节，可继续 `SendMessage` 追问同一个子代理（带原 context 继续工作），无须主对话亲自重读。**这条规则把"读"从主 context 外迁，不是"少读"**。
- 反例（要避免）：把"及早收口"理解成"差不多就行，先动手再说" → 信息缺失导致后续输出错误（用错参数、错配文件路径、漏掉关键约束）。这是误用，应回退到派子代理补足。
- 质量影响：**正向**——主 context 越干净，后续生成的连贯性和准确性越高。"Reading more in main context" ≠ "knowing more"，但 "skipping reading entirely" 也 ≠ "knowing"——**正解是"读，但不在主 context 里读"**。

### 13.4 超长产出（≥ 1000 行级）拆成 Write 骨架 + 多次 Edit 填充

单次 ~300 行 markdown 一次 Write 是安全的；但 1000 行以上的代码 / 配置 / 文档建议：
1. `Write` 出空骨架（空函数体、章节标题、TODO 占位）；
2. 用多次 `Edit` 逐段填实，每次 Edit 只动一段 / 一个函数。
- 每次 tool call 都是一个 idle 计时器重置点，也是一个独立的 review / 重试单元。
- 质量影响：**正向**——分段填充天然支持局部反复打磨，比一次性"屏蔽外界压一气写完"质量更高、更易自审。

### 13.5 重试时必须换策略，不要原样重发

如果一次 stream idle / partial response 失败：第二次**改路径**，不要把同一段长 prefix + 长正文再喂一次。
- 错的做法：用户喊"继续啊"→ 把刚才那段还没吐完的正文重头开始再吐 → 大概率挂在同一处。
- 对的做法：把前言压到 0–1 句，正文搬进工具参数提交（13.1），或骨架优先（13.2 / 13.4）。
- 本文件的事故链就是反例：前两次都是同样路径触发同样失败，第三次显式换路径才一次过。重试不是"再试一遍"，是**找出这一次失败的局部最优解**。

### 13.6 工具调用的并行 / 串行判断

- **可并行**：彼此无数据依赖的 Read / Bash / Search → 同一条 message 里多个 tool 块并发。
- **必串行**：后一步参数依赖前一步输出（比如先 `ls epoch_*` 再 `cp $LAST ...`）。
- 这条不是性能优化，是**减少不必要的 round-trip 等待**，等于减少 idle 时间。

### 13.7 写完即提交，不要把"已完成的工作"留在内存里

文档/代码写完应**立即** `git add && git commit`，不要拖到下一轮交互。
- 原因：下一轮的 context、thinking、tool 失败都可能丢上一轮的产出（即便文件已落盘，session 状态可能丢失）；commit 是工作成果的真正持久化点。
- 本仓库示例：本文件写完后立即 commit + push 到 `claude/create-agents-documentation-XbQNE`，而不是等"用户说没问题再 commit"——后者会让任何中间事故都需要重做。
- 例外：用户明确说"先看看"或仍在迭代设计阶段，则不 commit。

### 13.8 何时刻意打破上面的规则（避免规则教条化）

规则是**默认**，不是教条。下列情况应主动违反，且违反后质量更高：

| 情况 | 应该违反哪条 | 为什么这是质量的胜利而非 trade-off |
|---|---|---|
| 任务本质需要长链推理（设计算法、debug 复杂并发、跨多个模块的重构方案） | 13.2（thinking 显式化） | 把超长 thinking **整段**派给 `subagent_type=general-purpose` 或 `Plan` 子代理，给它充分思考预算；主对话只接收推理结论 + 关键依据。**思考深度只增不减**，载体从主 context 切到子 context。 |
| 用户明确要求"当面看正文"（"念一遍"、"逐行解释"、"不要写文件，直接说"） | 13.1（走工具参数） | 用户指令优先。但仍要**先在心里成型骨架再下笔**，不要边想边吐——后者既触发 idle 又输出散乱。 |
| 需要扫 20+ 文件做大盘调研 | 13.3（主 context 收口） | 派 1 个 `Explore` + 1 个 `general-purpose` 子代理**并行**，**总读取量远超主对话单线**，子代理只回结构化摘要。这是规则的**延伸**，不是违反。 |
| 1500 行的代码必须在一个文件里逻辑闭合（单个数据类 / 单个 SQL schema / 单个状态机） | 13.4（拆 Write+Edit） | 单次 Write 写完，再用 Edit 校对修订。**逻辑完整性** > idle 风险。 |
| 用户已经说"风险我知道，先把所有事故都复述一遍" | 13.1（走工具参数） | 用户要的就是对话里的展示，按要求做。但写之前心里要有骨架。 |

**判断准则**：违反规则若**能换来质量提升或正确性提升**，违反；违反规则只是**为了省事 / 应付完事**，不违反。**规则与质量同向，从不与质量交易**。

---

> 总结一句：**质量不来自"试图一次写完"，质量来自"结构先于内容、工具先于对话、增量先于一气呵成"。** 这三条不冲突，而且彼此强化。
>
> **反向自检**：如果遵守本节规则导致输出**变短、变浅、变粗、跳过推理或校对**，那就是**误用了规则**，立刻回退到原写法。本节只优化"产出形式与传输通道"，**绝不与"思考深度、信息密度、校对严谨度"做任何交易**——发现自己在做这种交易，就是 misapplying，停手回退。

---

# Part D — 新项目接入流程（含 Aurora stub）

## 14. 接入新项目的标准流程

新项目（任何深度学习训练 / 推理框架）第一次在 hmt03 集群上落地时，按下面步骤：

### 14.1 Onboarding 必答清单

**每一项都要有具体答案**；缺任何一项就不算 ready，不能进入全量训练。先在登录节点把答案写完整，再开始动手写脚本。

| # | 项 | 你的答案 | 备注 |
|---|---|---|---|
| 1 | 项目名 + GitHub URL | _填_ | |
| 2 | 一句话用途 | _填_ | 训练什么 / 推理什么 / 输出什么 |
| 3 | 项目根（绝对路径）| _填_ | 推荐 `/data/home/<user>/rw/<sub>/<project>` |
| 4 | Conda env 名 | _填_ | 一项目一 env，避免依赖污染 |
| 5 | Python / PyTorch / CUDA 版本 | _填_ | 锁定可复现 |
| 6 | 训练入口脚本（相对项目根）| _填_ | 例如 `scripts/train.py` |
| 7 | 训练必填参数 | _填_ | data path / output dir / epochs / BS / lr / seed / 精度 / log dest |
| 8 | 评估入口脚本 | _填_ | |
| 9 | 评估指标定义 | _填_ | 量化定义"什么是好"、"什么是差" |
| 10 | 数据来源与格式 | _填_ | HF / 本地 / 自有 cache；jsonl / NetCDF / Zarr / parquet |
| 11 | 数据是否需要预处理 | _填_ | 例如 SpecForge 的 `generate_responses.sh` 补 assistant turn |
| 12 | Checkpoint 命名规则 | _填_ | 用于 `find_final_ckpt()`；务必按目录排序取最新，**不要硬编码 step** |
| 13 | 分布式协议 | _填_ | torchrun / deepspeed / accelerate / FSDP / horovod / ... |
| 14 | 是否依赖 HF Hub | _填_ | 依赖则需先在登录节点预热 cache，gpuh2002 离线模式才能命中 |
| 15 | 单 run 经验时长 | _填_ | 用于 `--time` 估算与 sbatch 时长设置 |

### 14.2 Aurora — Microsoft Earth System（待接入，stub）

> ⚠️ **命名歧义**：本节的 "Aurora" 指 **Microsoft 的 Earth System foundation model**（`microsoft/aurora`），是一个**从未真正接入**的占位章节。**本仓库已落地的 `experiments/Aurora-demo1/` 是另一个 Aurora**——`togethercomputer/aurora`（online speculator training framework，arXiv:2602.06932），见 §0.1 / §0.2。两者只是同名，**不要混淆**。

- repo: <https://github.com/microsoft/aurora>
- 用途：Foundation model for Earth System Forecasting（天气 / 气候建模）
- 状态：**未接入**——本节是占位 + 接入预案，下一步动手时填实

接入时与 SpecForge 的预期差异（用于提前规划）：

| 维度 | SpecForge | Aurora（预期）|
|---|---|---|
| 模型类型 | LLM speculative decoding（draft + target）| Earth System foundation model（端到端预测）|
| 数据格式 | jsonl 对话（`conversations` schema）| 大概率 NetCDF / Zarr / HDF5（多变量时空网格）|
| 数据 IO | 文本 tokenize，CPU bound 后变 GPU bound | 多变量大文件 reader，**I/O bound**，可能要 prefetch / async loader 优化 |
| 评估指标 | accept length / α_k / speedup | RMSE / ACC / CRPS / 时空一致性 / 极端事件命中 |
| HF 依赖 | 强（target = Qwen3-4B 走 HF cache）| 可能弱或无（Aurora 自己发 checkpoint，不一定走 HF） |
| 推理时延敏感性 | 高（speculative 加速本身就是目的）| 低（离线推理为主，关注精度与稳定性）|
| 训练目标 | next-token + soft cross-entropy（teacher distillation）| 大概率 next-step 多变量回归（MSE / huber / weighted CRPS）|
| 数据集大小级别 | jsonl 50K~120K 行（GB 级）| ERA5 等可达 TB 级，存储与读取策略要重新设计 |

接入时**直接复用**（不需要重写）：

- Part A 全部（§1–§3：SLURM 模板 / conda 模板 / NCCL / 离线模式）
- Part C 全部（§13：AI agent 操作纪律）
- "preflight + smoke" 两阶段验证范式（§9 / §11.7）
- "wave 8 卡分发" 模板（§6）
- "ckpt 命名按目录排序取最新，不硬编码 step" 原则（§4 / §11.5）
- SLURM 僵尸 job 修复套路（§10）

接入时**必须重写**（按 Aurora 实际情况）：

- §4 目录树（按 Aurora repo 实际结构 + 实验产出物结构）
- §5 训练命令（按 Aurora 训练入口 + 它的 dataloader / optimizer / scheduler 选项）
- §6 / §7 评估命令（Aurora 没有 bench_eagle3 / α_k 概念，按它的 forecast & verify 接口写）
- §10 事故表（去掉 SpecForge 特有：`prompt-only loss=0`、`vocab mapping`、`accept_length≈1`；加 Aurora 特有：可能的 NetCDF 读卡顿、grid resolution mismatch、归一化失配等）
- §12 关键文件速查（重新指向 Aurora 自己的训练 / 评估 / 数据准备脚本）

### 14.3 推荐落地步骤（Aurora 或任何新项目）

1. **复制 AGENTS.md 到新项目 repo 根**，把 `# AGENTS.md ...` 标题留作通用名，不要换成项目专名（这样跨项目可以 diff 同步 Part A/C）。
2. **填 §14.1 onboarding 清单**：登录节点上文字落地，未填完不动手。
3. **基于清单答案重写 Part B**：先写 §4 目录树（创建 `experiments/<exp>/{logs,results,figures,checkpoints,analysis}/`），再写 §5 训练命令（按入口脚本 + 必填参数），再写 §6 / §7 评估命令。
4. **写 preflight 脚本**（无 GPU，~10s 数据完整性检查）+ smoke 训练脚本（小数据 / 短时长，~15min 验证 pipeline 连通），跑通它们后才允许跑全量。
5. **全量开跑后 30 分钟内人工检查**：grep loss / metric 看是否非零、是否在合理量级。任何异常立刻 cancel，不要让坏 run 烧 GPU 时长。
6. **回填 §10 事故表**：每次踩坑写一行进事故表（症状 + 根因 + 修法），避免下次重复踩。
7. **每次大变更 commit + push**：参照 §13.7（写完即提交）。

### 14.4 Aurora 接入时优先要确认的 3 个问题

下次开 Aurora session 时，先查清楚下面三件事，再动手写脚本：

1. **Aurora 的 checkpoint 是否走 HF Hub？** 若走，登录节点先 `huggingface-cli download` 预热到 `~/.cache/huggingface`；若不走，确认下载脚本在 gpuh2002 上是否可达（多半要在 gpuh2001 / 登录节点先拉好）。
2. **训练数据有多大、什么格式？** ERA5 全量是 TB 级别，要先确认是用预切片小集合 demo 还是全量；如果是 NetCDF，确认 `xarray` / `netCDF4` / `zarr` 是否在 conda env 里、能否多 worker 读。
3. **Aurora 自带的 evaluation harness 长什么样？** 看 repo 里是否有官方 evaluation 脚本（类似 SpecForge 的 `bench_eagle3.py`），优先用官方再 wrap，不要自己造轮子。

确认完这三个后，§14.1 清单的 15 项基本能填齐，可以正式动手。

