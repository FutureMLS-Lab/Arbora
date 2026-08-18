# AGENTS.md — 集群实验工程与 AI Agent 操作通用手册

本文件是本仓库面向 AI agent（Claude Code / Codex / Cursor）的 **canonical 文档**。
**新 session 进来必读 §0**；其它各部分按需查。

- **§0**（**Quick start**）：项目边界、双向 git 工作流、Claude 权限分级、SSH 操作手册、当前项目状态、关键文档索引。新 session 起步只看这一节就够开始干活。`§0.1 / §0.2` 是 project-specific（每次接入新项目要更新）；`§0.3–§0.7` 是 cross-project 通用模板（新项目直接复用）。
- **Part A（§1–§3）**：集群与硬件（§1 含 hmt03 SLURM + Together k8s）以及 hmt03 的 SLURM 头部、conda、CUDA、NCCL 模板（§2–§3）。§2–§3 **跨项目通用**；§1 的 Together 段按当前算力维护。
- **Part B（§4–§12）**：以 **SpecForge / Aurora-demo1** 为已落地实例的训练 / bench / 评估 / α_k 命令、事故表、文件速查。**项目特有**——接入新项目时这部分要重写，但目录组织、wave 分发、preflight+smoke 等**模式**可以照搬。Aurora-demo1 自身的 phase 表 + 命令在 `experiments/Aurora-demo1/README.md`，本文件 Part B 主要落 SpecForge draft-demo1/demo2 的命令模板。
- **Part C（§13）**：AI Agent 操作纪律（长内容走工具参数、子代理收口、retry 换策略等）。**完全跨项目通用，一字不改**。
- **Part D（§14）**：新项目接入流程模板。

---

# §0 — Quick start （Claude / Codex / Cursor 必读）

## §0.1 当前项目状态  *[PROJECT-SPECIFIC, 2026-05-09]*

- **论文**：Domain-shift Forgetting in Online Speculative Decoding，**EMNLP submission**（deadline 2026-05-25）
- **主实验目录**：`experiments/Aurora-demo1/`
- **主图（headline）**：
  1. **Fig 15** `figures/phase6_anchor_isolation_comparison.png` — Qwen3-4B：codetwice (drop +0.022) vs 4round (+0.388) = **18× isolation drop ratio**（seed=43: 16.5×）
  2. **Fig 15-Llama** `figures/phase7_anchor_isolation_comparison_llama.png` — Llama-3.1-8B：4round drop +0.893 vs codetwice -0.032，**abs Δ 0.925 = 2.5× Qwen 0.366**（cross-target reproduction，加强主结论）
  3. **Fig 28** `figures/phase8_qwen_replay_mitigation/03_replay_mitigation_combined.png` — Replay mitigation：math drop −67.6%, code −22.1% under stratified replay (6K reqs = 2.5% overhead)
- **完成度（实验全部就绪，进入 paper 写作阶段）**：
  - Phase 6 wrap-up ✅（Qwen seed=42 全套 + seed=43 cross-seed 4/4）
  - **Phase 7 cross-target ✅**（Llama sequential + codetwice + **4round full 20/20**, 90438 force_archive；live-AL 完整。Bench wave 在 86046 partial training 上跑过，90438 ckpts 重 bench 是 ~30h GPU not budgeted）
  - **Phase 8 mitigation ✅**（Variant A stratified + B' reservoir，Outline §5.7）
  - **Reviewer roadmap §5.8 ✅**：per-layer attn_k cross-seed (Qwen) + 4-run throughput + engineering ablation 3-way (A/B/C all done) + §3 CL theory + §1 stress-test framing
  - **Final inventory** in `experiments/Aurora-demo1/README.md` §12
- **当前 branch**：`claude/phase8-replay-mitigation`（HEAD 跟随最新 commit，避免在文档里手写 hash 而过期）
- **Bug catalog**：10 个 bugs 全 fixed (原 9 + bug 10 RESUME ckpt-loss)，所有 server / SLURM / bash arith / port collision / RESUME 教训 入 §0.5.5–§0.5.10。**RESUME_FROM_TIMELINE 模式 DEPRECATED**：所有 partial run 必须 force_archive 重跑
- **不要做**：动训练 pipeline 核心逻辑（`specforge/core/`、`scripts/train_eagle3.py`、`_run_aurora_core.sh`）——已冻结，cross-seed + cross-target reproducibility 都靠它们没改。**写作期不接受"顺便重构"**。
- **当前算力**：hmt03（SLURM）仍是历史模板；现在日常跑在 Together 两台 k8s 上（`research-common` student + CA West admin H200）。硬件与磁盘见 §1，**不要把 kubeconfig / token 写进仓库**。

> 本项目 "Aurora" 一词在仓库各处出现时一律指 `togethercomputer/aurora`（online speculator training framework，arXiv:2602.06932）——即本仓库 `experiments/Aurora-demo1/vendor/aurora/` 的 vendor。

## §0.2 关键文档索引  *[PROJECT-SPECIFIC]*

| 文档 | 用途 | 何时读 |
|---|---|---|
| `experiments/Aurora-demo1/Outline.md` | paper 大纲 + 量化结果 + 完整 figure 索引（~600 行）| 关于 paper 论点 / 数字 / 图位置——**真相之源** |
| `experiments/Aurora-demo1/README.md` | phase 跟踪表 + 常用命令 + bug 沉淀（~550 行）| 涉及 Aurora-demo1 跑过什么 / 怎么跑 / 踩过什么坑 |
| 本文件 §1–§14 | 集群基础设施 + SpecForge 命令 + agent 纪律 | SLURM / sbatch / NCCL / 离线模式 / agent 元规则 |
| `experiments/draft-demo2/README.md` | 6×5 cross-domain matrix（forgetting paper §5.1 prerequisite） | vocab-coverage / mix_no_math ablation / Outline Fig 1-2 |
| `README.md`（仓库根） | 仓库级 paper / reproduction 总览：thesis、headline figures、quickstart、SpecForge prereq 背景 | 需要先快速理解仓库全貌、论文定位或复现入口时优先读 |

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

**⚠️ 同步循环必须闭环，Claude 自己关**：每次 push 后必须**立刻**走另一端 pull——
- 本地 push 之后 → **Claude SSH 服务器 `git pull --ff-only`**（不要等 user 提醒）。
  唯一例外：服务器有 in-flight job 且本次 push 改动了运行中的脚本 / Python 模块——这种
  情况下先报告给 user 让 ta 决定 pull 时机；纯 docs / requirements / figures commit 不在此列，直接 pull。
- 服务器 push figures 之后 → 直接告知 user 本地 `git pull`（或者顺手 pull 让 user 见到结果）。

不闭环 = 一边以为同步了，另一边其实没有 → 后面读老版本数字、跑老版本脚本、figure 路径错乱。
**事故驱动规则**：2026-05-04 多次 user 提醒"服务器还在 N commit behind"，从此 commit-push-pull 当一个原子动作做。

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
| 7 | 跑训练 / bench / `sbatch` / `scancel` / 起后台进程 / 起 `python train_*.py` | 任何会消耗 GPU 时长的事 | ❌ **绝对不做，user 自己来**（即便是 user 临时授权一次，也要先做 §0.5.1 资源检查并把 `--cpus-per-task` / `--mem` 数字明确报给 user 确认）|
| 8 | 删文件（`rm` / `git rm` / 服务器或本地）| 任何破坏性操作 | ⚠️ **先问 user** |

**Push 策略**：档 2 和档 6 都是 commit-then-push-then-other-side-pull（**3 步原子**）。**绝不只 commit 不 push**，**也绝不只 push 不 pull 另一端**——本地 commit 服务器拉不到等于没改，服务器 commit 本地拉不到看不到图。pull 由 Claude 主动闭环，不等 user 催（详见 §0.3 末尾）。例外：user 明说"先看看不要 push"，或者本次 push 改动可能影响 in-flight 运行 process。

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

# 提交 sbatch 前必查节点资源（详见 §0.5.1）
ssh gpupcy2 "bash /data/home/chuyi2024/rw/speculative-decoding/gpustat.sh"

# 提交服务器侧跑出来的 figure（注意 results/ 是 gitignored，只 add figures/）
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git add experiments/<exp>/figures/<run_tag>/ && git commit -m 'figs(<run_tag>): ...' && git push"
```

跑长命令（>2 分钟）时给 Bash 工具显式传 `timeout`（最大 600000 ms），或者用 `nohup ... &` + `tail -f` 模式（详见 §0.5.2 SSH 长命令纪律）。

### §0.5.1 提交 sbatch 前必查可用资源  *[REUSABLE 模板，节点名 PROJECT-SPECIFIC]*

GPU 节点（`gpuh2001` / `gpuh2002`）有时被其他 user co-tenant：他们的 job 不占 GPU 但占 CPU / RAM。**直接抄默认 `--cpus-per-task=192 --mem=1900G` 会被 SLURM 拒绝**（资源不足→无限 PD），或者抢走 co-tenant 资源造成事故。

**Pre-sbatch 检查流程（任何 sbatch 前都跑）**：

```bash
ssh gpupcy2 "bash /data/home/chuyi2024/rw/speculative-decoding/gpustat.sh"
```

输出含每个节点的 `占用/总计 CPU` 和正在跑的 job 列表。看目标节点（默认 `gpuh2001` / `gpuh2002`）的 CPU 行：

| gpustat 显示 | 含义 | 推荐参数 |
|---|---|---|
| `192/192`（满）| 节点 CPU 已全部分配，但 GPU 可能仍空 | 等节点空再投，**不要抢**——SLURM 会无限 PD |
| `0/192`（全空） | 节点完全空闲 | `--cpus-per-task=192 --mem=1900G` |
| `120/192`（co-tenant 占了 120c）| 剩 72c | `--cpus-per-task=72 --mem=1200G`（留 700G 给 co-tenant 的 job 不被挤）|
| `<X>/192`（任意 X > 0）| 一般规则：用 `192-X` core，RAM 按比例（不超过 `1900 × (192-X)/192` 再向下取整到 100G）| 不确定就**问 user**，不要瞎猜 |

**Bench wave 类轻量 job**（`--gres=gpu:8 --cpus-per-task=72 --mem=1200G` 已是常用值，commit `e86255c`）—— 这个组合本身就是为 co-tenant 场景设计的，64-72c / 1000-1200G RAM 不会被挤掉。

**Claude 不主动 sbatch（档 7）**——但若 user 临时授权，必须先把上面的查询跑过、把 `--cpus-per-task` / `--mem` 数字明确报给 user 确认后才提交。**不确定时一律问**。

### §0.5.2 SSH 长命令纪律（>2 min 必须 nohup）  *[REUSABLE]*

集群 sshd 设了 `ClientAlive` timeout，几分钟无 IO 就把 SSH 连接掐掉。任何**预计跑 >2 min** 的命令都不能直接挂在前台 SSH 上跑——SSH 一断进程跟着挂。已知踩过两次的场景：`tools/parse_sglang_log.py` 解 2.4 GB 日志、`pre-commit run --all-files` 第一次跑（拉 ~7 个 hook env）。

**正解**：包成 nohup + 后台 + 落盘日志，再用一条**新的 SSH** 轮询状态：

```bash
# 起任务（输出落到 /tmp，PID 也记下）
ssh gpupcy2 "cd <repo> && nohup <long-cmd> > /tmp/<tag>.log 2>&1 & echo \$! > /tmp/<tag>.pid && disown"

# 另起一条 SSH 轮询（不要复用同一条）
ssh gpupcy2 "ps -p \$(cat /tmp/<tag>.pid) -o pid,etime,cmd 2>/dev/null && tail -20 /tmp/<tag>.log"
```

**不要**用 `ssh gpupcy2 "long-cmd; tail ..."` 这种把长任务和 tail 串在同一条 SSH 上——长任务一旦超过 ClientAlive，整条 SSH 连同 tail 都被掐。

### §0.5.3 Cursor 终端里 Claude CLI 的粘贴怪癖  *[REUSABLE]*

Cursor 里跑 Claude CLI 时，**`Ctrl+V` 不会粘贴文本**——Claude 把 `Ctrl+V` 绑到 `chat:imagePaste`，剪贴板里只有文本时它就静默吞掉，看起来像"粘贴失败"但实际是 keybinding 错配。**Workaround**：用 **`Ctrl+Shift+V`**（Cursor 终端层的 paste，绕过 Claude keybinding），或者直接把文件**拖进窗口**。新 session 进来粘贴 prompt / SSH 命令前先记一下，避免反复怀疑剪贴板。

### §0.5.4 Fix-and-Replace 协议（修 bug 时不丢节点）  *[REUSABLE]*

发现一个正在跑的 sbatch job 因为代码 bug 必须重启时，**严禁**先 `scancel` 再 `sbatch`——SLURM partition 里 GPU 节点是抢占资源，先 cancel 会让出 ticket，下一个 user 的 PD 队列立刻顶上，等修完 push 完想 sbatch 时只能等几小时甚至几天才能再排到节点。

**正确顺序（先排队 → 再 cancel）**：

1. **诊断**：SSH read-only 确认 bug pattern（grep log / 复现假设 / 看 `traffic_timeline_live.csv` 卡在哪个 phase）
2. **修复**：本地 Windows edit 改源文件 → bash -n 语法 / pytest 等本地能验的全验
3. **同步代码**：本地 `git commit` + `git push` → SSH server `git pull --ff-only`
4. **新 sbatch 进队**：
   ```bash
   ssh gpupcy2 "sbatch --export=ALL,RUN_NAME=phase7_<base>_v2_$(date +%s) experiments/Aurora-demo1/run_phase7_<...>.sh full 42"
   # 拿到 new_jobid，记下
   ```
   - **必须**改 `RUN_NAME`（用 `_v2_<unix_ts>` 后缀）—— 旧 run 的 `results/<run_tag>/` 还在那，core script 的 idempotence guard 会 FATAL（除非加 `FORCE=1`，但 FORCE 会归档掉旧数据，万一旧 run 还有可读片段就丢了）
   - 也可用 `RESUME_FROM_TIMELINE=1` + 旧 RUN_NAME，**前提是 bug 不影响 traffic_timeline.csv 已记录的 segments**（比如改的是 trainer-side，traffic 是干净的）；如果 bug 在 send_requests / 数据 prep / segment jsonl 内容上，必须新 RUN_NAME
5. **等 new sbatch 拿到 ticket**：`squeue -j <new_jobid>` 看到 state≠PENDING（已 RUNNING 或至少 CONFIGURING）后再继续。
6. **`scancel` 旧 job**：
   ```bash
   ssh gpupcy2 "scancel <old_jobid>"
   ```
   现在新 job 已经持有节点的 reservation，旧 job 让出的 GPU 直接被新 job 接管（同节点情况），或新 job 在另一个 idle 节点跑（不同节点）——都不会让外部 user 抢走。
7. **更新 polling 状态**：把 `monitor_phase7.py --job-ids <new_jobid>` / `auto_resubmit.sh` log 里的 jobid 切到 new；删掉旧 jobid 的 watchdog。

**Carve-out（什么时候不能套这个流程）**：
- **数据/segment jsonl 本身坏了** → 必须先 `python tools/build_traffic_segments.py` 重建 segments，再 sbatch new；不能 step 4 抢先排
- **vendor patch 没生效** → setup_aurora.sh 修 + 跑一遍幂等 patch hook 后，再 sbatch new
- **修的是 _run_aurora_core.sh 里 startup 阶段（sglang launch, scratch_draft 写 init）** → new sbatch 必然 fresh start（traffic_timeline 还没生成），所以不存在 RESUME 选项；新 RUN_NAME 走 fresh

**为什么这个协议值得固化**：每丢一次节点 = 排队几小时到几天，相当于丢一天 walltime。Phase 7 Llama 长 run（4round ~31h）对节点连续可用性敏感，不能因为一次 bug 修复浪费一天。

### §0.5.5 RESUME 模式 vs FORCE 重启的取舍（Phase 7 lesson）  *[REUSABLE]*

`auto_resubmit.sh` 默认 **`RESUBMIT_MODE=force_archive`**（commit `0b2ea44`），不是
`resume`。原因：RESUME 跨进程不携带 trainer step counter，新 run 从 step 1
开始，导致 `iter_<N>` ckpt 标签与 segment 边界对不齐 → frozen-eval CSV 错位
（Phase 7 §10.5 bug 6 SERIOUS）。

**两种模式对比**：

| 模式 | 行为 | 优点 | 缺点 |
|---|---|---|---|
| `force_archive` (DEFAULT) | 检测 incomplete → archive 旧 dir → trainer fresh start step 1 | ckpt-segment 对齐准确，frozen-eval 数据可信 | 重头跑全部 segment，多损 ~50%-90% 已跑时间 |
| `resume` (旧默认) | 读 traffic_timeline.csv 跳已 done segments → 新 trainer 接续 | 省时间，只跑剩下 segments | trainer step 重置 → ckpt 标签 → segment 错位 → frozen-eval 错位 |

**判断准则**：
- **frozen-eval / bench wave 是 paper figure 来源** → 用 `force_archive`
- **只看 live-AL trajectory（acc_len_per_step.tsv 完整不受影响）** → 用 `resume`
- 不确定时默认 `force_archive`

**Phase 8+ 适用**：每个新 phase 启动 long run 前，验证 `auto_resubmit.sh` 默认 mode
是 `force_archive`。如修了过去几个月没在用的 bug 6 trainer-side fix（保留 step
counter），可改回 `resume` 默认。

#### 2026-05-08 update — bug 10 SEVERE：RESUME 不仅 step 对不齐，连 ckpt 权重也丢

89912 Phase 7 RESUME (RESUME_FROM_TIMELINE=1) 试图补完 phase7_llama_4round_seed42
seg 18-19 (R4 finance + chat)。RESUME wrapper 正确 skip 了 seg 0-17，但 trainer
**没有加载 latest_checkpointed_iteration.txt 指向的 iter_56001 ckpt**，从
random init 重新训练 12000 步。

观察到的 trainer 行为（acc_len_per_step.tsv RESUME 部分）：
- step 1: loss=10.472, acc=0.000, acc_len=0.00 ← 明显 random init
- step 100: loss=5.77, acc=0.23
- step 1000: loss=3.19, acc=0.43
- step 6000 (seg 19 末): loss=1.62, acc=0.636, acc_len=1.76 ← 远低于 86046 seg 17 末的 ~2.5

而且 trainer 把 iter_501 至 iter_6001 写到了 checkpoints/ 下 — **直接 overwrite
原 86046 的 iter_501-6001（segs 0-2 早期训练 ckpt）**，造成不可恢复的破坏。

**Bug 10 cleanup 协议**（如果 RESUME 已经误投）：
1. `scancel <jobid>` 立即停掉
2. **删除被 overwrite 的 iter dirs**（mtime 是 RESUME 启动后的）
3. 把 `latest_checkpointed_iteration.txt` 改回 RESUME 之前最后一个安全 iter
4. **截断 acc_len_per_step.tsv** 在 RESUME 第一次 "Training: 1step" 出现的行之前
5. **删除 traffic_timeline.csv 里 RESUME 写的 exit=0 行**（保留原 86046 的 exit=1 历史行作为审计记录）
6. 不要再用 RESUME_FROM_TIMELINE=1，改用 force_archive 全跑

**根因（推测）**：aurora trainer `init_model()` 末尾的 `checkpoint.load(self)` 应该
读 `latest_checkpointed_iteration.txt` 然后加载对应 iter dir 的 DCP shards。但
某种条件（FSDP world_size 不匹配？optimizer state shape 不一致？）导致 silent fail
退到 random init，没有报错日志。**未深入调查 — 直接禁用 RESUME 即可**。

**Phase 8+ 强制约定**：除非你已经在测试环境验证 trainer 真的能从 ckpt 续训
（acc_len_per_step.tsv 重启后 step 1 的 acc_len 应该 ≥ 末次 ckpt 的 acc_len），
**永远不要用 RESUME_FROM_TIMELINE=1**。partial run 一律 force_archive 全跑。

### §0.5.6 长跑前必清 archived ckpt/results dirs  *[REUSABLE]*

Phase 7 §10.5 bug 7 教训：bench script 的 ckpt glob `phase7_llama_codetwice_seed*`
会 **匹配 archived dir**（如 `phase7_llama_codetwice_seed42.resume_partial.<unix>`）→ bench wave 跑
2× cells 浪费 GPU + ingest_event_log 误用 archived dir 数据污染 CSV。

**协议**：
- `force_archive` 模式 archive 后的 `.bak.<ts>` 或 `.resume_partial.<ts>` dirs **mv 出 CKPT_ROOT**
  到 `experiments/Aurora-demo1/.archive_ckpts/`（gitignored，glob 不再匹配）
- 长跑前 SSH 检查：`ls experiments/Aurora-demo1/checkpoints/<run_tag_prefix>*` 应只 1 个 dir
- 如发现多个 sibling dirs，先 mv 到 `.archive_ckpts/` 再 sbatch

### §0.5.7 trainer log 文件名 jobid 缺失防 append 污染  *[REUSABLE]*

Phase 7 §10.5 bug 8 教训：trainer log 文件 `aurora_<run_tag>_trainer.log`
**不带 jobid**，多次运行同 run_tag 会 **append 到同一文件** → tsv 提取（
`grep "Training:.*step"`）抓到多 run 的 step 1 / step 2 ... → step→time
mapping dict first-occurrence-wins 拿了**最早 run 的 timestamp** → 当前 run
的 ckpt 时间映射全错。

**症状**：`frozen_eval_trajectory.py` 出图缺 segment（CSV 表只显示第一段+最后一段）。
**修复**：用 `tail -n +<N>` 截 tsv，N = 最后一次 `Training: 1step` 的行号。

**长期 fix（未实施）**：trainer log 文件名加 jobid 防 append。Phase 8+ 启动前
verify 此问题不复发：

```bash
# Phase 8 long run 启动前快速 sanity
grep -c 'Training: 1step' experiments/Aurora-demo1/results/<run_tag>/acc_len_per_step.tsv
# 应输出 1（只一次 Training: 1step）。如 >1 则 trainer log 累积，需要 tail truncate
```

### §0.5.8 Bash 算术 with leading-zero 数字（Phase 7 bug 9）  *[REUSABLE]*

Bash `[[ "$N" -gt "$M" ]]` 用 leading-zero 数字（如 `"0028001"`）会触发 octal
解释，含 "8"/"9" 是 invalid octal → bash 静默返回 false → 比较失败但脚本不
crash。

**症状**：filter / threshold 类逻辑无声失效。Phase 7 bench wave `FILTER_ITER_MAX`
踩到了。

**修复**：所有 bash arith 比较 **强制 base-10**：

```bash
# WRONG: bash treats "0028001" as octal
[[ "$inum" -gt "$FILTER_ITER_MAX" ]] && continue

# RIGHT: 10# prefix forces decimal
[[ $((10#$inum)) -gt $((10#$FILTER_ITER_MAX)) ]] && continue
```

iter_<N> dirs 命名常含 leading zeros，凡是参与 bash arith 都加 prefix。

### §0.5.9 8-GPU 并行 bench wave 必设 MASTER_PORT + NCCL_PORT  *[REUSABLE]*

Phase 7 §10.5 bug 4 教训：8 个 sglang server 在 8 个 GPU 上并行 boot 时，
`torch.distributed` 内部 rendezvous + `nccl_port` 都默认随机端口，偶发碰撞
（每 wave 1/8 概率）→ EADDRINUSE → SIGQUIT cascade kill cell。

**所有 8-GPU 并行 bench script 必须设**：

```bash
CUDA_VISIBLE_DEVICES="$gpu" \
MASTER_PORT=$((40000 + gpu * 1000)) \           # torch.distributed
NCCL_PORT_OVERRIDE=$((50000 + gpu * 100)) \     # → bench_eagle3.py forwards as --nccl-port
python benchmarks/bench_eagle3.py ...
```

`bench_eagle3.py` 已加 `NCCL_PORT_OVERRIDE` env 读取并转 `--nccl-port` 给 sglang
（commit `4e4db4f`）。Phase 8+ 写新 bench script 直接 copy `snapshot_bench_phase7_*.sh` 模板。

### §0.5.11 失败 run / 废弃数据定期清理协议  *[REUSABLE]*

Phase 8 audit 发现：累积 .bak.* / .archive_ckpts / failed smoke / 超期
_FINAL_ 等废弃数据消耗 ~700G disk space，且会被 bench glob 误匹配
（§10.5 bug 7）+ trainer log accumulation contamination（§10.5 bug 8）。

**安全删除清单**（确定可删，对 paper / current run 0 影响）：
1. `experiments/Aurora-demo1/.archive_ckpts/`：手动 mv 隔离的 contaminated dir
2. `checkpoints/<run_tag>.bak.<unix_ts>` / `results/<run_tag>.bak.<unix_ts>`：
   _run_aurora_core.sh idempotence guard auto-archive 的失败 run（FORCE=1
   或 incomplete 触发）。successful run 都已 supersede，无价值
3. `checkpoints/<run_tag>_smoke_<seed>_<jobid>` / `results/<run_tag>_smoke_<seed>_<jobid>`：
   smoke validation 通过后即废弃，full run ckpts 取代
4. `phase7_llama_sequential_smoke_seed42_85081 + 85088` (FAILED smoke from
   bug 1+2)：FAILED 状态的 smoke ckpts/results 完全废弃

**严禁删除**：
- main run 目录（无 `.bak`/`_smoke`/`.resume_partial` 后缀）
- `_FINAL_<timestamp>` snapshots（Phase 3 era frozen baselines，compare_runs
  可能引用）
- 当前运行中 jobs 的 results + checkpoints（先 squeue 确认 jobid）
- `acc_len_per_step.tsv.contaminated` 备份（小文件，bug 8 evidence）

**清理流程**：
```bash
# 1. 列出候选 + size（dry-run）
ssh gpupcy2 "cd .../SpecForge && du -sh experiments/Aurora-demo1/checkpoints/*.bak.* \
    experiments/Aurora-demo1/checkpoints/*_smoke_* \
    experiments/Aurora-demo1/.archive_ckpts/* 2>&1"

# 2. squeue check 确认无 in-flight job 涉及候选目录
ssh gpupcy2 "squeue -u chuyi2024"

# 3. 单独 rm -rf 每个目录（不用 glob 防误删 main run）
ssh gpupcy2 "rm -rf experiments/Aurora-demo1/.archive_ckpts && \
    rm -rf experiments/Aurora-demo1/checkpoints/<exact_dir_1> && ..."

# 4. df check (Lustre 有 delayed reclaim，立即 df 数字可能不准，
#    几小时后再 check)
```

**Schedule**：每个 phase 完成 + figures committed 后立即清理本 phase 失败 run。
不要等到 cross-phase audit。Phase 8 的失败 run（如有）在 Phase 8 wrap-up 时清。

### §0.5.10 SGLang cache-flush race recovery  *[REUSABLE]*

Phase 6/7 多次见：segment 切换时 SGLang server 偶发 cleanup 死锁，下一段
send_requests 报 `Connection refused` 或 `Server not reachable after 300s`，
trainer 跟着 die。**~10-20% 概率每段切换**。

**自动恢复**：`auto_resubmit.sh` 检测 sacct FAILED 状态 → 用 `RESUBMIT_MODE`
默认 `force_archive` 重投。Phase 7 codetwice 85091→86424 完整验证此路径。

**手动判断 race vs 真 bug**：
- race：trainer log 有 `connection error: End of file` from `coro_rpc_server.hpp`
- 真 bug：trainer log 有 `Traceback` 或 `RuntimeError` 或 sglang.log 报模型错误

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

### §0.7.4 Pre-commit hook 一次性安装（服务器 specforge env 内）  *[REUSABLE]*

仓库根 `.pre-commit-config.yaml` 跑的 hook：`black-jupyter` / `isort` / `autoflake` / `ruff` / `trailing-whitespace` / `check-shebang-scripts-are-executable` 等。CI 跑 `pre-commit run --all-files --show-diff-on-failure`，本地不对齐就 PR 红。

服务器 specforge env 已经有 `pre-commit==4.5.1`（直接用，**不要重装**）。**首次** `pre-commit run --all-files` 会下 ~7 个 hook 自己的 venv 到 `~/.cache/pre-commit/`，**~5 min**——必须按 §0.5.2 包 nohup 跑（前台 SSH 大概率超时）。装完后续每次几秒。

```bash
# 首次（在 specforge env 里，nohup 后台跑）
ssh gpupcy2 'cd <repo> && conda activate specforge && \
  nohup pre-commit run --all-files > /tmp/precommit_init.log 2>&1 & disown'
# 几分钟后另起 SSH 看结果
ssh gpupcy2 "tail -40 /tmp/precommit_init.log"
```

**任何 PR push 前，在服务器 specforge env 里 `pre-commit run --all-files --show-diff-on-failure` 跑一遍**，本地匹配 CI，避免推上去才发现红。

**Shebang scripts 必须 +x（Windows ↔ Linux 大坑）**：任何带 shebang 的脚本（`#!/usr/bin/env python3` / `#!/bin/bash`）commit 前必须 `chmod +x`，否则 hook `check-shebang-scripts-are-executable` 直接红。Windows 本地 NTFS 没有 +x 位，所以**新增脚本永远在服务器 (Linux) 上 `chmod +x` 后再 commit**；万一忘了，本地 `git add --chmod=+x <path>` 是 backup。real instance：commit `8c16d5e`（chmod +x 一批 Phase 6 analysis script）。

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
- `fix(perms): chmod +x phase6 analysis scripts for shebang-executable hook` （commit `8c16d5e`，详见 §0.7.4 shebang +x 大坑）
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

> §1 记录**当前在用的全部集群**（hmt03 SLURM + Together k8s）。§2–§3 仍是 hmt03 / SLURM 脚本模板，与具体项目无关；新项目抄用时**只需要把 `cd <project_root>` 与 `conda activate <env>` 两处换成新项目自己的值**。Together 段的密钥 / kubeconfig **不进仓库**。

## 1. 集群与硬件

现在三套算力。日常 MoS / Aurora 作业主要在 Together k8s；hmt03 仍是本文件 SLURM 模板的来源。

### 1.1 hmt03（SLURM）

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
| 项目根目录约定 | `/data/home/<user>/rw/<sub>/<project>`（本项目: `.../speculative-decoding/SpecForge`）|

> **关键差异**：**所有 GPU 节点（`gpuh2001` / `gpuh2002`）都无出网**，访问不到 `hf-mirror.com` 或任何外部 HF 资源；compute 节点上的脚本**必须**全部强制 HF 离线。只有登录节点能联网；模型 / 数据集 / pip 依赖必须先在登录节点上预热好（HF cache / conda env），GPU 节点才能命中。

### 1.2 Together research-common（k8s, student）

共享 research 集群。账号只覆盖自己的 namespace。

| 项 | 值 |
|---|---|
| Cluster | `research-common` |
| API | `https://research-common-h100-hn1.cloud.together.ai:6443` |
| Context | `charlie-student` |
| Namespace | `charlie-student` |
| User | `student-access`（namespaced service account） |
| 权限 | 本 namespace 的 pods / jobs / configmaps / PVC / events / logs / exec。**不能** list 集群级 nodes / namespaces / deployments / services |
| 典型作业 | `aurora-8pass-cross-eval*`、`aurora-router-p1*` |

| PVC | 大小 | Access | StorageClass | 状态 |
|---|---|---|---|---|
| `shared-data` | 100Ti | RWX | `shared-weka` | Bound |
| `student-workspace` | 2Ti | RWX | `weka-data` | Bound |

### 1.3 Together CA West（k8s, admin H200）

Together Cloud 独立集群，区域 `s2.ca-west-1a`。admin 上下文。

| 项 | 值 |
|---|---|
| Cluster id | `t-36c1fb1e-17ec-417c-a2ca-ab684898c169` |
| API | `https://kube-api.t-36c1fb1e-17ec-417c-a2ca-ab684898c169.s2.ca-west-1a.cloud.together.ai:6443` |
| Context | `t-36c1fb1e-17ec-417c-a2ca-ab684898c169-admin@t-36c1fb1e-17ec-417c-a2ca-ab684898c169` |
| 认证 | cluster admin（client cert，**证书不进仓库**） |
| Kubernetes | v1.31.1 |
| 节点 | 3 control-plane + 2 GPU worker，均 Ready（2026-08-18） |
| GPU worker | `gpu-dp-gb7th-jwfxb`、`gpu-dp-gb7th-sl9vz`：各 8× NVIDIA H200（~141 GiB）、~155.4 CPU、~1.70 Ti RAM、8× `nvidia.com/rdma_ib`；MIG capable，当前 `all-disabled` |
| control-plane | `cp-cxjhb`、`cp-k8w4w`、`cp-wtcph` |
| 作业位置 | `default` namespace，Ryan 的 pod 多以 `charlie-` 为前缀 |

| PVC（`default`） | 大小 | Access | StorageClass | 状态 |
|---|---|---|---|---|
| `kimi-models` | 40Ti | RWX | `shared-wekafs` | Bound |
| `sglang-cache` | 2Ti | RWX | `shared-wekafs` | Bound |
| `barrys-setup-workspace` | 100Gi | RWX | `shared-wekafs` | Bound |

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

### 14.2 接入新项目时**直接复用**的部分

- Part A 全部（§1–§3：SLURM 模板 / conda 模板 / NCCL / 离线模式）
- Part C 全部（§13：AI agent 操作纪律）
- §0.3–§0.7（双向 git 工作流 / 权限分级 / SSH 手册 / GPU 离线模式 / 环境配置 / commit 规范）
- "preflight + smoke" 两阶段验证范式（§9 / §11.7）
- "wave 8 卡分发" 模板（§6）
- "ckpt 命名按目录排序取最新，不硬编码 step" 原则（§4 / §11.5）
- SLURM 僵尸 job 修复套路（§10）

### 14.3 接入新项目时**必须重写**的部分

- §0.1（当前项目状态）+ §0.2（关键文档索引）
- §4 目录树（按新项目 repo 结构 + 实验产出物结构）
- §5 训练命令（按新项目训练入口 + 必填参数）
- §6 / §7 评估命令（按新项目 evaluation harness）
- §10 事故表（清空旧条目，跑出来再回填）
- §12 关键文件速查（重新指向新项目自己的脚本）

### 14.4 推荐落地步骤（任何新项目）

1. **复制 AGENTS.md 到新项目 repo 根**，把 `# AGENTS.md ...` 标题留作通用名，不要换成项目专名（这样跨项目可以 diff 同步 Part A/C）。
2. **填 §14.1 onboarding 清单**：登录节点上文字落地，未填完不动手。
3. **基于清单答案重写 Part B**：先写 §4 目录树（创建 `experiments/<exp>/{logs,results,figures,checkpoints,analysis}/`），再写 §5 训练命令（按入口脚本 + 必填参数），再写 §6 / §7 评估命令。
4. **写 preflight 脚本**（无 GPU，~10s 数据完整性检查）+ smoke 训练脚本（小数据 / 短时长，~15min 验证 pipeline 连通），跑通它们后才允许跑全量。
5. **全量开跑后 30 分钟内人工检查**：grep loss / metric 看是否非零、是否在合理量级。任何异常立刻 cancel，不要让坏 run 烧 GPU 时长。
6. **回填 §10 事故表**：每次踩坑写一行进事故表（症状 + 根因 + 修法），避免下次重复踩。
7. **每次大变更 commit + push**：参照 §13.7（写完即提交）。
