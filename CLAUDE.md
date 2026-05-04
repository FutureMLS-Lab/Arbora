# CLAUDE.md

This file is the front door for Claude Code in this repository. Read it before doing anything else.

- **Part 1** — Remote-only research project workflow. Generic, designed to be copied to other projects.
- **Part 2** — This project (Domain-Shift Forgetting / Aurora-demo1) specific state.
- **Part 3** — Pointers to canonical references (`AGENTS.md`, `Outline.md`, etc.).

---

# Part 1 — Remote-only research workflow （通用模板，其他项目可复用）

## 1.1 项目模式

这是一个**远程执行的研究项目**，本地工作区**不跑任何东西**：

| 端 | 作用 |
|---|---|
| **本地（Windows / 你眼前）** | 编辑代码、读 markdown、和 Claude 讨论、本地 commit |
| **远程服务器**（SSH alias 见 §1.4） | 跑训练 / bench / 分析 / 出图，所有依赖、数据、ckpt、log 都只在这里 |
| **GitHub branch** | 双向通道：代码本地→服务器，结果服务器→本地 |

**两条同步通道（双向 git，没有 rsync / scp / 别的）**：

```
代码：    本地编辑 → git commit → git push  ─────►  服务器 git pull → 在那边跑
结果：    服务器 SSH 跑 viz → git add figures/ + summary.txt → git commit → git push  ─────►  本地 git pull → 看图
```

`results/*.csv` / `checkpoints/` / `logs/` / `vendor/` 在 `.gitignore` 里——**永远不进 git**。同步靠 `figures/<run>/*.png` + `figures/<run>/summary.txt`，`summary.txt` 由 viz 脚本自己写出来含数字表，所以图 + summary 一起就够了。

## 1.2 Claude 权限分级

| 档 | 类型 | 例子 | 是否需问 |
|---|---|---|---|
| 1 | 本地：read / edit / Write / Edit 文件 | 改 .py / .md / .sh | **不问，直接做** |
| 2 | 本地：`git add` / `git commit` / **`git push`** | 提交本地编辑 | **不问，直接做** |
| 3 | SSH 只读 | `squeue`、`sacct`、`tail`、`cat`、`ls`、`grep`、`git log/status` | **不问，直接做** |
| 4 | SSH 跑分析 / 可视化脚本 | `python analysis/*.py`、`scripts/visualize_results.py`、`tools/parse_sglang_log.py`、`tools/ingest_event_log.py` | **不问，直接做** |
| 5 | SSH 跑只读 .py 工具 | `tools/track_sequential_job.py`、`tools/monitor_aurora_run.py`、`tools/doctor_aurora_demo1.py`（只 print rm 建议不真删） | **不问，直接做** |
| 6 | SSH 服务器侧 `git add figures/* && git commit && git push` | 提交跑出来的图 | **不问，直接做** |
| 7 | 跑训练 / bench / sbatch / scancel / 起后台进程 / 起 `python train_*.py` | 任何会消耗 GPU 时长的事 | ❌ **绝对不做，user 自己来** |
| 8 | 删文件（`rm` / `git rm` / 服务器或本地）| 任何破坏性操作 | ⚠️ **先问 user** |

**Push 策略**：档 2 和档 6 都是 commit-then-push。**绝不只 commit 不 push**——本地 commit 服务器拉不到等于没改，服务器 commit 本地拉不到看不到图。例外：user 明说"先看看不要 push"。

## 1.3 本地 vs 服务器：哪些目录在哪边有

| 目录 | 本地 | 服务器 | 原因 |
|---|---|---|---|
| `specforge/` / `scripts/` / `benchmarks/` | ✅ 完整 | ✅ 完整 | 源码，git tracked |
| `experiments/<exp>/*.sh` / `*.py` | ✅ 完整 | ✅ 完整 | 实验脚本，git tracked |
| `experiments/<exp>/figures/` | ✅ tracked | ✅ tracked | **结果同步通道**，per-run figure + summary.txt |
| `experiments/<exp>/results/` | ❌ 空 | ✅ 几十 GB CSV / jsonl | gitignored，只在服务器存在 |
| `experiments/<exp>/checkpoints/` | ❌ 空 | ✅ 几百 GB | gitignored |
| `experiments/<exp>/logs/` | ❌ 空 | ✅ SLURM stdout/stderr | gitignored |
| `experiments/Aurora-demo1/vendor/` | ❌ 空 | ✅ togethercomputer/aurora clone | gitignored，`setup_aurora.sh` 在登录节点 clone |
| `cache/` | ❌ 空 | ✅ HF cache + datasets jsonl + bench_data | gitignored，登录节点 HF 镜像预热 |

**含义**：Claude 看到本地 `experiments/<exp>/results/` 是空的不要慌——东西都在服务器。要看 csv 就 SSH `cat`。要看图必须先 `git pull` 本地（或者 SSH 直接 `cat` figure path 反正你看不到 PNG，但 user 在本地能看到）。

## 1.4 SSH 操作手册

服务器 SSH alias：`gpupcy2`（resolve 到 `login002`，已通过 `ssh gpupcy2 'hostname'` 验证）。仓库根：`/data/home/chuyi2024/rw/speculative-decoding/SpecForge`。

```bash
# 一进门看 job 状态
ssh gpupcy2 "squeue -u chuyi2024 -o '%.12i %.30j %.8T %.10M %.10L %.6D %R'"
ssh gpupcy2 "sacct -u chuyi2024 -X --starttime=now-36hours --format=JobID,JobName%30,State,Elapsed,ExitCode,NodeList | tail -30"

# 一进门看 git 同步状态
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git status -sb && git log --oneline -3"

# 看某个 run 的进度
ssh gpupcy2 "cat /data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/results/<run_tag>/traffic_timeline_live.csv"
ssh gpupcy2 "tail -60 /data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/logs/aurora_<run_tag>_<jobid>.log"

# 跑分析脚本（specforge env，不必显式 activate——sbatch 脚本里 sbatch wrapper 自己 activate；
# Claude 手跑时如果脚本依赖 matplotlib/pandas，要显式 conda activate specforge）
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && source /data/home/chuyi2024/miniconda3/etc/profile.d/conda.sh && conda activate specforge && python experiments/Aurora-demo1/analysis/<script>.py <args>'

# 提交服务器侧跑出来的 figure（注意 results/ 是 gitignored，只 add figures/）
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git add experiments/<exp>/figures/<run_tag>/ && git commit -m 'figs(<run_tag>): ...' && git push"
```

跑长命令（>2 分钟）时给 Bash 工具显式传 `timeout` 参数（最大 600000 ms），或者用 `nohup ... &`+`tail -f` 模式。

## 1.5 GPU 节点离线模式（关键）

GPU 节点（`gpuh2001`/`gpuh2002`）**没有外网**，登录节点（`gpupcy2`/`login002`）有。所以：

- HF / pip / git clone 必须在**登录节点**做（`HF_ENDPOINT=https://hf-mirror.com`）
- sbatch 脚本头里**必须**有 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`
- 提交 sbatch 前模型 / 数据 cache 必须已经预热到 `~/.cache/huggingface` 或 `./cache/`
- Claude SSH 默认进的是登录节点；**不要主动 srun 进 GPU 节点**——除非 user 让，且只读

详细 cluster 规则见 `AGENTS.md` Part A（§1–§3，跨项目通用）。

---

# Part 2 — 本项目（Domain-Shift Forgetting / Aurora-demo1）

## 2.1 项目状态（2026-05-04）

- **论文**：Domain-shift Forgetting in Online Speculative Decoding，**EMNLP submission**（师兄 2026-05-02 confirm）
- **主实验目录**：`experiments/Aurora-demo1/`
- **主图（headline）**：`experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png` — codetwice (drop +0.022) vs 4round (drop +0.388) = **18× isolation drop ratio**，cross-seed 16.5×
- **完成度**：seed=42 全套 ✅；seed=43 cross-seed replicate **3/4** ✅（codetwice / 4round / sequential）；shuffled seed=43 **正在重跑**（job 84833，~10h，gpuh2001）
- **当前主要工作**：写论文 / 整理 figure 索引 / 等 shuffled seed=43 完了补图 / debug 分析脚本
- **不要做的事**：动训练 pipeline 核心逻辑（`specforge/core/`、`scripts/train_eagle3.py`、`_run_aurora_core.sh`）——已冻结，cross-seed reproducibility 靠它们没改

> ⚠️ **Aurora 命名歧义警告**：本项目里 "Aurora" = `togethercomputer/aurora`（online speculator training framework，arXiv:2602.06932），**不是** `AGENTS.md` §14 stub 里那个 Microsoft Aurora（Earth System foundation model）。后者是从来没真正接入过的占位章节，可以无视。

## 2.2 关键文档（按重要性排）

| 文档 | 用途 | 何时读 |
|---|---|---|
| `experiments/Aurora-demo1/Outline.md` | paper 大纲 + 量化结果 + 完整 figure 索引 | 关于 paper 论点 / 数字 / 图位置——**真相之源** |
| `experiments/Aurora-demo1/README.md` | phase 跟踪表 + 命令历史 + 事故记录（1968 行，65k token，**必须 offset/limit 分段读**——先读顶 50 行的"当前进度"表） | 涉及 Aurora-demo1 跑过什么 / 怎么跑 / 踩过什么坑 |
| `AGENTS.md` | 集群基础设施（Part A）+ SpecForge 命令（Part B）+ AI agent 纪律（Part C） | SLURM / sbatch / NCCL / 离线模式 / agent 纪律 |
| `experiments/draft-demo2/README.md` | 6×5 cross-domain matrix（forgetting paper §5.1 prerequisite） | vocab-coverage / mix_no_math ablation / Fig 1-2 |
| `README.md`（仓库根） | SpecForge 上游 phase 1-3 历史（flash-v1/v2、flex-v2、draft-demo1） | 仅作 reference，paper 不直接引用 |

> Outline.md 和 README.md 数字若不一致——**以 Outline.md 为准**。

## 2.3 仓库结构（高层）

```
specforge/                       # 已稳定，不在 paper 改动范围内
├── core/                        # OnlineEagle3Model, OnlineDFlashModel, loss
├── modeling/draft + target/     # EAGLE3 draft + Qwen3-4B 三 backend wrapper
├── data/, distributed.py, optimizer.py, tracker.py

scripts/train_eagle3.py          # SpecForge 训练入口（draft-demo1/demo2 + Aurora baseline 共用）
benchmarks/bench_eagle3.py       # SGLang-based accept-length bench

experiments/draft-demo2/         # 6 domain × 5 eval cross-domain matrix
                                 #   Outline §5.1 的 Fig 1-2 来源（capability vs vocab prereq）

experiments/Aurora-demo1/        # ★ 主要工作目录 ★
├── Outline.md                   # paper 大纲（最重要）
├── README.md                    # phase 表 + 命令
├── .gitignore                   # 关键：tracked = figures/ only
├── vendor/aurora/               # togethercomputer/aurora clone（gitignored，server-only）
├── _run_aurora_core.sh          # Aurora online-speculator run 共享 core
├── run_aurora_sequential.sh     # Phase 3 sequential run wrapper
├── run_phase6_codetwice.sh      # Phase 6 codetwice
├── run_phase6_4round_codereuse.sh  # Phase 6 4-round code-anchored
├── snapshot_bench_*.sh          # frozen-eval bench wave
├── tools/                       # build_traffic_segments / parse_sglang_log /
│                                #   ingest_event_log / monitor_aurora_run /
│                                #   track_sequential_job / doctor_aurora_demo1 /
│                                #   patch_eagle3_hf (DCP→HF convert workaround)
├── analysis/                    # al_segment_bins / frozen_eval_trajectory /
│                                #   forgetting_metrics_4round / sequential_trajectory /
│                                #   plot_AL_vs_requests / ...
├── figures/                     # ✅ tracked — per-run figures + summary.txt
├── results/, checkpoints/, logs/   # ❌ gitignored，server-only
```

## 2.4 关键技术约定（review 时必查）

- **AL floor 约定**：所有 AL 数值统一 trainer 端 floor=0（不含 always-accepted bonus token）。SGLang 原生 frozen-eval 报 floor=1，`analysis/frozen_eval_trajectory.py` 默认 `--subtract-bonus 1.0` 自动减 1。**任何新分析脚本看到 AL 先确认是哪一头**——见 Aurora-demo1 README §10.bis。
- **Spec config 固定 `(BS=1, num_steps=5, topk=1, num_draft_tokens=6)`**（bench config-list `"1,5,1,6"`）。draft-demo2 历史的 `(1,3,1,4)` 不可比，跨实验绝不混用。
- **draft architecture**：Aurora 的 `draft_config.json` 是 hidden=2560, heads=20/4, layers=1, ttt=5——和 demo2 默认 32/8 头**不兼容**，互相 ckpt 不能 load。
- **两个 conda env**：
  - `aurora`（py3.12，由 `setup_aurora.sh` 创建）：跑 Aurora 训练 + `vendor/aurora/tools/convert_to_hf.py`
  - `specforge`（项目根 conda env）：跑所有 analysis / 出图 / `benchmarks/bench_eagle3.py` / SLURM / git 命令
  - 训练 sbatch 脚本里已自己 `conda activate aurora`，user 提交前不必切。Claude SSH 手跑 analysis 时**记得 `conda activate specforge`**，否则 ModuleNotFound。详 Aurora-demo1 README §4.1。
- **不硬编码 ckpt step**——一律 `ls -d epoch_*_step_* | sort -V | tail -1`。
- **bench wave 用 `wait $pid || true`**，不能 `set -e` + 裸 `wait`——一个 cell 挂不能拽掉整波；失败写 `failures.log`。
- **bench / α_k 多进程端口**：`--port $((31000+GPU))` for `bench_eagle3.py`，`--master_port $((29500+GPU))` for α_k torchruns。
- **commit branch**：`claude/phase6-experiment-handoff-vhQTe`（GitHub `ryanw0608/SpecForge-1`）。figure-only commit 也走这条 branch，不要新开。
- **vendor/aurora 是 plain git clone（不是 submodule）**：`setup_aurora.sh` 在登录节点 `git clone https://github.com/togethercomputer/aurora.git`，pin 到 `AURORA_COMMIT`（当前 `cd7d0de`）。要升级 vendor 重跑 setup，**不要改 vendor 内文件**——跨机器会漂移。

## 2.5 收尾期隐含规则

- **不要建议重构 / 加抽象层 / "顺便清理一下"**——核心 pipeline 已冻结，每改一行都有破坏 cross-seed reproducibility 的风险
- **优先方向**：补 docstring、整理 README、debug 分析脚本、补 figure 索引、写 paper 文字、整理 commit message
- 看到 "要不要重构 OnlineEagle3Model" 这种主意——**停**，问 user
- shuffled seed=43（job 84833）跑完后要做的：`tools/parse_sglang_log.py` → live trace CSV → `analysis/sequential_trajectory.py` 出图 → `git add figures/shuffled_seed43/` → push。预先 review 这条链有没有写死 sequential 顺序假设是合理的 prep work

---

# Part 3 — Agent 纪律 + AGENTS.md 关系

`AGENTS.md` §13 (Part C) 是本仓库 canonical agent-discipline 章节，**禁止复述**到 CLAUDE.md，**禁止 paraphrase**。直接读 §13。

CLAUDE.md ↔ AGENTS.md 分工：

| 内容 | 主家 | CLAUDE.md 处理 |
|---|---|---|
| Workflow / 边界 / push 策略 / 权限分级 | **CLAUDE.md**（新内容，AGENTS.md 没有） | Part 1 |
| 项目当前状态 / 关键文档索引 / 收尾纪律 | **CLAUDE.md** | Part 2 |
| 集群基础设施（SLURM 头部、conda 模板、NCCL） | AGENTS.md Part A | 只指 |
| SpecForge 训练 / bench 命令 | AGENTS.md Part B | 只指 |
| AI agent 跨项目纪律 | AGENTS.md Part C (§13) | 只指 |
| Aurora（Microsoft Earth System）onboarding stub | AGENTS.md Part D (§14) | **明确说和本项目 Aurora 无关**（见 §2.1 警告） |

**重点 cherry-pick from AGENTS.md §13**（具体读那里）：
- ≥ 100 行内容走 `Write` / `Edit` 工具参数提交，不在对话正文流式
- 6–8 个文件读完要么动手要么派子代理（`Explore` / `general-purpose`），别让主 context 膨胀
- retry 必须**换策略**，不要重发同 prefix
- 写完即 commit + push（本 CLAUDE.md §1.2 把这条加强为"绝不只 commit 不 push"）
