# Aurora-demo1 — Sequential domain shift & catastrophic forgetting

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个待研究的问题：

1. **Catastrophic forgetting**：sequential domain shift 下，trainer 在某 domain 学
   到的能力，切走再切回时 AL 能恢复多少？
2. **Online vs offline shuffle pretrain**：同数据量下，online sequential 训出来的
   draft 能否打过 offline shuffle pretrain 的 static draft？

**新 session 入口**：从下面的"当前进度"表看哪个 Phase 是 🚀 RUNNING / ⏳ pending，
然后到 "§7 立即下一步" 那节找对应命令。代码 issue → [CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)
让 codex 跑一轮 review 再决定要不要改。

---

## 当前进度（2026-04-28）

| Phase | 状态 | 备注 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ✅ 已完成 | aurora env (py3.12) + `_sglang` fork @ `0f2df937` + sglang.patch + Qwen3-4B HF cache 复用 |
| Phase 0.5a：build_traffic_segments.py | ✅ 已完成 | 10 segments（5 domain × 2 round × 24K）+ baseline_round1.jsonl (120K) + baseline_round1_2.jsonl (240K) + bootstrap_seed_1k.jsonl |
| Phase 0.5b：两条 baseline 训练（5 epoch）| ✅ 已完成 | round1: `epoch_4_step_37500` acc=0.81（job 81190, 2h17m, gpuh2002）；round1_2: `epoch_4_step_75000` acc=0.84（job 81189, 4h35m, gpuh2001）|
| Phase 1：static refs bench（2 baselines × 5 domain AL 测试）| ✅ 已完成 | job 81279，10 个 AL 测试任务全 OK，但 round1_2 在 5/5 domain 上 AL 反而**低于** round1 0.03–0.12（详见 §12 Findings）|
| Phase 0.5b-bis：round1_2 续训 5→8 epoch（验证欠训假设） | ✅ 已完成 | job 81299 on gpuh2001，从 `epoch_4_step_75000` 续训到 `epoch_7_step_120000` |
| Phase 1-bis：baseline_round1_2 在 5 个 domain 上的 AL 重测 | ✅ 已完成 | job 81366，8-epoch round1_2 只在 code 上超过 round1，4/5 domain 仍低于 round1；最终主图默认不画 baseline2 |
| Phase 2：smoke run（10 段 × 1K 请求）| 🔧 待重提（startup 可观测性已重做） | 最新 job 81434 运行 10m 后因 callback readiness 600s 超时退出（`Training callback server failed to start within 600s`）。现已把 callback/sglang wait 改成可配置（`AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT`），并把 startup 阶段做了**可观测性重做**：`_run_aurora_core.sh` 在进入函数第一步就建立 `traffic_timeline_live.csv`（不再卡在 sglang ready 之后才创建），每个 startup 里程碑（`startup_begin → sanity_done → ports_allocated → patch_done → trainer_launched → callback_ready → scratch_draft_ready → sglang_ready → traffic_loop_begin → segment_X_start/done → draining → run_done/fatal`）都会写一行。同时在 sglang wait loop 内每 60s 写一次 `heartbeat` 行，stderr 也会同步打印一行。`tools/monitor_aurora_run.py` 直接读这个 csv 出一行式状态（含"≥10min 没有事件 = 疑似挂起"提示）。Inductor cache 改为 `cache/compiled_kernels/aurora_<mode>_<host>` 跨 job 复用，回避每次 smoke 都冷编译 Qwen3-4B 图。下一步按 §7.0 重提 smoke。 |
| Phase 3：full sequential run（10 × 24K = 240K 请求）| ⏳ 待 | smoke 通过后；~3.5h |
| Phase 6：snapshot bench wave（~50 snapshot × 5 eval × 2 rep = 500 cells）| ⏳ 待 | Phase 3 done 后；~3.3h |
| Phase 7：analysis 出主图 | ⏳ 待 | Phase 6 done 后；~10 min |

---

## 1. Research questions

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个待研究的问题：

1. **Catastrophic forgetting**：online sequential traffic shift 下，trainer 在某个
   domain 学到的能力，切走再切回时能恢复多少？
2. **Online 训练 vs offline shuffle pretrain**：等量数据下，把同一批样本 shuffle
   起来离线 pretrain 的 static draft，AL 是高于还是低于 online sequential 训出来的
   draft？

---

## 2. 实验设计（一图回答两个问题）

**ONE Aurora online run（random-init draft + 1K bootstrap seed + sequential 2-轮
traffic）VS 两条 offline-shuffle 静态参考线（120K + 240K，严格匹配 online 的数据
曝光量）。**

主图：x = request index（0 到 240K），叠三层信息：
- **Live training 曲线**：SGLang per-request log 抓 accept_length，画连续蓝线
- **Frozen-checkpoint eval 横线**：选几个代表性 snapshot（如 50K / 120K / 200K），
  静态 bench 在 5 个 domain eval 上，画为水平参考
- **Offline shuffle baseline 横线**：主图默认只画 **baseline-1 × 5 个 domain** 的水平参考线；baseline-2 经 8-epoch 续训后仍在 4/5 domain 低于 baseline-1，因此保留为 secondary finding，不进入主图 reference line。

### 2.1 控制变量设计（关键，请仔细读）

Aurora trainer 是 "offline dataset dispatch + online callback" 双源训练，
`dataset.train_data_path` 必须非空。我们这样切分：

- **Random-init draft**：trainer 从 `draft_config.json` 架构现造（`unset DRAFT_MODEL`
  触发 Aurora scratch 模式）。
- **Bootstrap seed = `aurora_bootstrap_seed_1k.jsonl`**（5 domain × 200 samples = 1K，
  shuffled）：仅供 trainer 启动时的 offline dispatch 路径。1K 样本几分钟跑完，之后
  trainer 完全靠 SGLang callback 驱动。这是接近 "纯 sequential online" 的最小妥协。
- **Sequential traffic via SGLang callback**：10 段 × 24K = 240K serving requests，
  按 math → code → commonsense → finance → chat × 2 轮顺序切。每段是 pool 的连续
  非重叠切片，round1=`pool[0:24K]`, round2=`pool[24K:48K]`。

### 2.2 控制变量对照（2-tier baseline）

为了严格控制变量，offline baseline 用的样本 = online 看过的样本，只是 shuffle 顺序不同：

| 参考线 | 数据 | 训练对象 | 对应 online 时间点 |
|---|---|---|---|
| **baseline-1**（120K shuffled）| round1 五个 domain segments cat'd shuffled | 一个静态 draft | online 走完 round 1 时（segment 5 末尾）|
| **baseline-2**（240K shuffled）| round1 + round2 全部 segments cat'd shuffled | 一个静态 draft | online 走完 round 2 时（segment 10 末尾）|

→ baseline-1 在主图上以**水平虚线**画出，用作 120K equal-data offline-shuffle reference。baseline-2 训练到 8 epoch 后仍未整体超过 baseline-1（4/5 domain 更低），因此不进入主图，只作为 secondary finding 记录在 §12。

### 2.3 Init draft

**完全随机初始化**（draft 权重）。Aurora 的 `external-with-draft` 模式不设
`DRAFT_MODEL` 环境变量时，trainer 从 `draft_config.json` 架构现造一个 random-init
draft 写到 `$OUTPUT_DIR/scratch_draft_model/`，SGLang 等它出来再 load。

→ live AL trace 起点 ≈ 1.0（参考图所示），1K bootstrap 上几分钟 warmup 后开始随
sequential traffic 上升。

### 2.4 Traffic 2 轮 sequential

```
round1: math → code → commonsense → finance → chat
round2: math → code → commonsense → finance → chat
```

| 项 | 值 |
|---|---|
| 每段 sample 数 | 24,000 serving requests |
| 总 sample | 10 段 × 24K = 240,000 |
| 数据来源 | `cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl`（demo2 50K-per-domain 数据，build_traffic_segments.py 加载后做 deterministic shuffle 再切片）|
| 不重样保证 | round1 取 shuffled pool [0:24K]，round2 取 [24K:48K]；~50K pool 留 ≥2K buffer |
| 切换机制 | 每段一次独立的 `send_requests.sh` 调用，结束自动起下一段；Aurora trainer 全程不重启 |

### 2.5 测量

**两层 AL 数据 → 一张主图（参考用户的"Per-Request AL"参考图）**：

1. **Live training trace**（蓝色实线）：SGLang `--log-requests --log-requests-level 2`
   输出每个 completed request 的 `accept_length`。`tools/parse_sglang_log.py` 提取，
   按 request_index 画连续曲线。**这就是图里波动剧烈的那条 Training 线**。
2. **Frozen-checkpoint eval lines**（虚线，多色）：trainer 每 500 步 dump snapshot 到
   `output_dir/checkpoints/<iter_name>/`。Phase 6 wave bench 把每个 snapshot × 5 eval
   domain × 2 reps 都跑一遍，画在主图上作 "step_X" 那种水平线参考。
3. **Static baseline reference**（点线）：Phase 0.5 的 shuffle multi-domain pretrained
   draft 在 5 个 eval 上的 AL，5 条点状水平线，回答 "online vs offline shuffle pretrain"。

### 2.6 Baseline drafts（Phase 0.5）

**TWO** offline pretrained drafts，对应 online 在 round1 末和 round2 末的数据曝光量：

| 变体 | 数据 | 样本数 | epochs | 时长（8×H200）|
|---|---|---:|---:|---:|
| `baseline_round1` | `aurora_baseline_round1_shuffled.jsonl` | 120K | 5 | ~3h |
| `baseline_round1_2` | `aurora_baseline_round1_2_shuffled.jsonl` | 240K | 5 | ~6h |

| 训练管道 | SpecForge 的 `scripts/train_eagle3.py`（demo2 验证过的同一管道）|
|---|---|
| draft_config | Aurora 的 `examples/qwen3-4b-external-with-draft/draft_config.json`（hidden=2560, heads=20/4, layers=1, ttt=5）|

**两条 baseline 数据源完全等于 online 走过的样本**，只是 shuffle 顺序不同——这是
clean control variable design，回答 "online sequential vs offline shuffle pretrain
谁更高 AL（同等数据量）"。

**两节点并行**（gpuh2001 + gpuh2002）：
```bash
sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/train_baseline.sh round1_2 &  # ~6h
sbatch --nodelist=gpuh2002 --cpus-per-task=24 --mem=800G \
       experiments/Aurora-demo1/train_baseline.sh round1 &                         # ~3h
wait
```
→ 总 Phase 0.5 ≈ 6h（瓶颈是 baseline_round1_2）；如果串行则 ~9h。

实际跑出来：round1 acc=0.81（`epoch_4_step_37500`，job 81190 / 2h17m）；round1_2
acc=0.84（`epoch_4_step_75000`，job 81189 / 4h35m）。

---

## 3. 三个硬约束

### 3.1 Architecture 一致

draft_config 必须用 Aurora 的（20/4 heads），demo2 默认的 32/8 头 ckpt **不能直接用**。
Phase 0.5 baseline 训练显式指定 Aurora 的 draft_config.json。

### 3.2 Spec config 一致

bench 全部用 Aurora 默认 `(BS=1, num_steps=5, topk=1, num_draft_tokens=6)` —— bench
config-list `"1,5,1,6"`。demo2 历史的 `(1,3,1,4)` 不可比。

### 3.3 Traffic data 必须 pin 到 onlinesd domain pool

Aurora 自带的 `send_requests.sh` 默认 `DATASET=$ROOT_DIR/datasets/onlinesd/merged/
merged_train_data.jsonl` —— Aurora 自家的混合数据。我们必须 `export DATASET=...`
覆盖到我们 sliced 的 `aurora_segments/round{R}/{domain}.jsonl`。否则整个实验失效。

---

## 4. 目录结构

```
experiments/Aurora-demo1/
├── README.md                      # 本文件（项目入口 + 实验设计 + 分阶段命令）
├── CODEX_REVIEW_PROMPT.md         # 代码 review prompt（用户手动要 codex review 时才更新）
├── setup_aurora.sh                # Phase 0 vendor + env setup
├── preflight.sh                   # Phase 0 sanity（5 domain pool + 5 eval）
├── train_baseline.sh              # Phase 0.5：takes round1 | round1_2 arg
├── static_refs_bench.sh           # Phase 1：baseline × 5 eval bench
├── _run_aurora_core.sh            # Aurora run 共享 core（sequential traffic + scratch init + log level 2 sed-patch）
├── run_aurora_sequential.sh       # Phase 2/3：sequential run wrapper
├── snapshot_bench_wave.sh         # Phase 6：5 evals × all snapshots × 2 reps
├── tools/
│   ├── build_traffic_segments.py  # 把 5 个 onlinesd_<domain>_50k_with_resp.jsonl shuffle + 切 2×24K = 10 段
│   ├── parse_sglang_log.py        # SGLang request log → live AL CSV
│   ├── stable_id.py               # leakage 检查（hash 全 conversation）
│   ├── dump_run_meta.py           # 落 run_meta.json（含 traffic_seq / per_segment）
│   ├── ingest_event_log.py        # snapshot bench wave → frozen_eval_trajectory.csv
│   ├── aggregate_static_refs.py   # static refs bench → static_refs.csv
│   ├── monitor_aurora_run.py      # 一行式 startup/段进度监控（读 traffic_timeline_live.csv，只读）
│   ├── doctor_aurora_demo1.py     # 一键体检（bash -n + py_compile + verify_runsh_patch + 冗余清理建议）
│   ├── verify_runsh_patch.py      # 验证 _patch_aurora_runsh 在当前 vendor / upstream run.sh 上 patch 全部命中
│   └── track_sequential_job.py    # 运行中/结束后状态检查 + NEXT_STEP 提示（SLURM 视角，只读）
├── analysis/
│   ├── sequential_trajectory.py   # 主图：live + frozen + 5 baseline + 10 段背景
│   ├── forgetting_metrics.py      # peak/return/forgetting/recovery + bootstrap CI
│   └── alpha_k_per_snapshot.py    # final snapshot 的 α₀..α₅
├── baseline_train_round1/         # Phase 0.5 round1 输出（120K shuffled，gitignored）
├── baseline_train_round1_2/       # Phase 0.5 round1+round2 输出（240K shuffled，gitignored）
├── checkpoints/                   # Aurora run 输出（sequential_seed42/checkpoints/...，gitignored）
├── results/                       # bench cells / static_refs / run_meta / live_trace / timeline（gitignored）
├── figures/                       # 出图（gitignored）
├── logs/                          # SLURM stdout/stderr（gitignored）
└── vendor/aurora/                 # togethercomputer/aurora clone（gitignored）
```

---

## 5. 数据流

```
cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl  (5 files, 50K each)
        │
        ├─→ build_traffic_segments.py
        │      └─→ aurora_segments/round{1,2}/{chat,code,...}.jsonl  (10 files)
        │             └─→ run_aurora_sequential.sh sequential traffic driver
        │
        └─→ train_baseline.sh
               └─→ aurora_baseline_round{1,1_2}_shuffled.jsonl
                      └─→ baseline_train_round{1,1_2}/epoch_4_step_<final>/   (the offline reference drafts)

cache/dataset/onlinesd_eval_<domain>.jsonl  (5 files)
        │
        ├─→ static_refs_bench.sh   (2 baselines × 5 eval = 10 cells) ──→ static_refs.csv
        └─→ snapshot_bench_wave.sh (~50 snap × 5 eval × 2 rep = 500 cells) ──→ frozen_eval_trajectory.csv

results/sequential_seed42/sglang.log  (SGLang --log-requests-level 2 output;
                                       path also recorded in
                                       results/sequential_seed42/sglang_log_path.txt
                                       AND run_meta.json[sglang_log_path])
        │
        └─→ parse_sglang_log.py ──→ live_trace.csv

results/sequential_seed42/traffic_timeline.csv  (10 segment boundaries)

All three CSVs + static_refs.csv → sequential_trajectory.py → main figure
                                 → forgetting_metrics.py → summary.md
```

---

## 6. 时间预算

| 阶段 | 时长（serial）| 时长（2节点并行）| 资源 |
|---|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ~1h | ~1h | 登录节点（已完成）|
| Phase 0.5a：build_traffic_segments.py | <1 min | <1 min | 登录节点（已完成）|
| **Phase 0.5b：两条 baseline 训练**（round1=~3h, round1_2=~6h，实测 2h17m + 4h35m）| **~9h** | **~6h** | 8×H200 / 节点（已完成）|
| Phase 1：static refs bench（2 baselines × 5 eval = 10 cells）| ~30 min | ~30 min | 8×H200 |
| Phase 2：smoke run（10 segments × 1K request = 10K total）| ~1h | ~1h | 8×H200 |
| Phase 3：full sequential run（10 × 24K = 240K request）| ~3.5h | ~3.5h | 8×H200 |
| Phase 6：snapshot bench wave（~50 snapshots × 5 evals × 2 reps = 500 cells）| ~3.3h | ~3.3h | 8×H200 |
| Phase 7：analysis | ~10 min | ~10 min | 登录节点 |
| **N=1 合计** | **~16h** | **~13h** | |

> N=2 可选扩展：再跑一遍 Phase 3（seed=1337）+ 再 bench wave，加 ~7-8h。仅当 N=1 出现
> "趋势但 CI 跨 0" 才触发。

---

## 7. 立即下一步（按顺序提交即可）

### 7.-2 任务在跑时（必须先做这个，read-only，不影响训练）

先做存在性检查（避免你遇到的 `No such file or directory`）：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
test -f experiments/Aurora-demo1/tools/track_sequential_job.py && echo "[OK] tracker exists" || echo "[MISSING] tracker missing, run: git pull --rebase"
```

若 tracker 存在，执行：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
python experiments/Aurora-demo1/tools/track_sequential_job.py 81450 --repo-root "$(git rev-parse --show-toplevel)"
```

这个脚本只做只读查询（`squeue`/`sacct`/日志路径提示），不会改任何 checkpoint、results 或运行中的进程。它会直接打印 `NEXT_STEP`，告诉你此刻下一步该执行什么。

若 tracker 还没同步到本地（临时 fallback，不依赖任何新文件）：

```bash
squeue -j 81450 -o "%.18i %.30j %.8T %.10M %.6D %R"
tail -n 120 experiments/Aurora-demo1/logs/aurora_sequential_81450.log
```

### 7.-1 一键体检 + 冗余文件清理建议（推荐先跑）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py --repo-root "$(git rev-parse --show-toplevel)"
```

这个命令会依次做：
- 所有 `*.sh` 的 `bash -n` 语法检查；
- `tools/` + `analysis/` 全量 `py_compile`；
- `verify_runsh_patch.py`（可移植 patch 验证）；
- 最后输出“建议删除的冗余中间文件”的 `rm` 命令（只打印，不自动删除）。

如果本地没有 `vendor/aurora/.../run.sh`（例如刚 clone 还没跑 setup），可加：

```bash
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py \
  --repo-root "$(git rev-parse --show-toplevel)" \
  --allow-network
```

### 7.0 今日必做（直接复制执行）

> 目标：先拿到一个 **smoke 成功**（10 段全跑完 + 至少 5 个 snapshot）再进入 full run。

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
python experiments/Aurora-demo1/tools/verify_runsh_patch.py --repo-root "$(git rev-parse --show-toplevel)"
sbatch --export=ALL,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=2400,RAY_WORKER_PORT_SPAN=4000,AURORA_SGLANG_START_RETRIES=3,SGLANG_GPUS=2,SGLANG_TP_SIZE=1 \
  --cpus-per-task=72 --mem=1200G \
  experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42
```

> 说明：`verify_runsh_patch.py` 默认优先使用本地 vendor run.sh；只有显式传
> `--allow-network` 才会回退拉取 GitHub upstream，避免在无外网节点上误卡住。
>
> 若再次出现 `FATAL: sglang not healthy after ...`，主日志现在会自动打印 startup diagnostics（health curl + 主日志 tail + Ray `.err/.out` tail），直接据此定位卡点，无需盲查。
>
> 若日志卡在 `Connected to Ray cluster.` 且 GPU 一直 0%，优先把 `RAY_WORKER_PORT_SPAN` 提高到 `4000`（或更高）重提 smoke，避免 Ray worker 端口池过窄导致 CoreWorker 注册阻塞。
> 端口槽位会按 span 自动约束在合法范围内（<=65535）；若 span 过大，wrapper 会直接 fail-fast 给出错误，不会再出现 `--min-worker-port ''` 这类无效参数。
>
> 若 `sglang.log` 出现 `ERROR: [Errno 98] ... address already in use`，wrapper 现已在启动前自动清理目标端口上的残留 listener（含遗留 scheduler 进程）；重提前仍建议先 `scancel` 掉旧 job。
>
> wrapper 也会在启动阶段自动识别该错误并换新端口重试（`AURORA_SGLANG_START_RETRIES`，默认 3 次）。
> 重试时会同时轮换 `SGLANG_PORT` 和 `SGLANG_DIST_INIT_ADDR`，避免 dist-init 端口复用导致的 `torch.distributed ... EADDRINUSE`。
> 每个 traffic segment 现在有超时保护（`AURORA_SEGMENT_TIMEOUT_SEC`，默认 1800s），避免 `send_requests.sh` 无期限卡住。
>
> 另外已给 SGLang 显式注入独立 `--dist-init-addr`（默认 `<LOCAL_IP>:<free_port>`，可用 `SGLANG_DIST_INIT_HOST` 覆盖），避免内部 worker/scheduler 端口与 API `--port` 复用冲突。`LOCAL_IP` 默认优先选 `172.16.*`，再选 `192.168.*`，避免误选 `172.17.0.1` 这类 docker bridge 地址。
>
> 默认 GPU 布局现在对齐 Aurora 官方 example：训练保持 2 GPU，SGLang 默认单卡（`SGLANG_GPUS=2,SGLANG_TP_SIZE=1`）；如需更激进并行再手动覆盖。

先核对登录节点与 GPU 节点 IP（只读）：
```bash
# 登录节点
hostname -f
hostname -I

# gpuh2001
srun --account=hmt03 --partition=h200 --nodelist=gpuh2001 \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:02:00 \
  bash -lc 'hostname -f; hostname -I'
```

如果 `srun` 仍排队，先从正在跑的 job 里取节点名再查 IP（不占新资源）：
```bash
squeue -u $USER -o "%.10i %.20j %.8T %.10M %R"
scontrol show hostnames gpuh2001
getent hosts gpuh2001
```

提交后立刻监控（把 `<jid>` 换成上一条 sbatch 返回的 job id）：

```bash
squeue -j <jid> -o "%.18i %.30j %.8T %.10M %.6D %R"
tail -f experiments/Aurora-demo1/logs/aurora_sequential_<jid>.log
```

**推荐：** 使用一行式阶段监控（安全只读）：

```bash
# 强烈建议：直接传刚 sbatch 出来的 job id，避免 mtime 新但实际是上一轮残留 dir
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --job-id <jobid> --watch 30

# 不传 --job-id 时，自动挑选"newest 且确实写过 traffic_timeline_live.csv"的 dir
# （会跳过 pre-fix 残留 dir，但若新 job 还没起来仍可能选到上一轮 run）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke

# 一次性快照（不进 watch）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --job-id <jobid>
```

`--watch` 模式在文件还没建立时会**等而不退出**：每 30s 重试，每 60s 在 stderr
打一行 nudge，一旦 wrapper 进入 `run_aurora_core`、写出第一行 phase row，
立刻翻屏开始正常监控。这样你 sbatch 出 jobid 后第一时间就可以打开 `--watch`
等它自己接上来，不需要先 `squeue` 再回来跑。

打印示例：
```
PHASE          sglang_ready
DETAIL         waited=512s,attempt=1
ELAPSED        00:08:32
LAST_EVENT     4s ago
SEGMENTS       0/0 (last started: <none>)
HANG?          no (terminal=False)
```

如果你更想用 `tail -f` 直接看原始事件流（每个里程碑一行）：
```bash
RUN_DIR=$(ls -td experiments/Aurora-demo1/results/sequential_smoke_seed42_* | head -1)
LIVE="$RUN_DIR/traffic_timeline_live.csv"
if [[ -f "$LIVE" ]]; then
  tail -f "$LIVE"
else
  # 现在 LIVE 在进入 run_aurora_core 第一步就被创建；如果 LIVE 不在，说明
  # wrapper 还没进 run_aurora_core 就死了 —— 直接看 SLURM stdout：
  echo "[warn] $LIVE not found yet — wrapper still in pre-flight; check SLURM stdout"
  ls -lah experiments/Aurora-demo1/logs/aurora_sequential_<jid>.log
fi
```

smoke 结束后判定是否进下一阶段：

```bash
RUN_DIR=$(ls -td experiments/Aurora-demo1/results/sequential_smoke_seed42_* | head -1)
CKPT_ROOT=$(echo "$RUN_DIR" | sed 's|/results/|/checkpoints/|')
find "$CKPT_ROOT/checkpoints" -mindepth 1 -maxdepth 2 -name config.json | wc -l
wc -l "$RUN_DIR/traffic_timeline.csv"
grep -E 'spec_accept_length|loss' "$(cat "$RUN_DIR/sglang_log_path.txt")" | head -30
```

若 snapshot≥5 且 timeline=11 行（含表头，等价于 10 段），直接进入 §7.3 full run。

### 7.0 Phase 0：setup + preflight（已完成）

登录节点上跑：
```bash
bash experiments/Aurora-demo1/setup_aurora.sh    # vendor + aurora env (py3.12) + sglang fork + Qwen3-4B HF cache
bash experiments/Aurora-demo1/preflight.sh       # 无 GPU sanity，5 domain pool + 5 eval 完整性
```

### 7.0.5a Phase 0.5a：切 traffic segments（已完成）

```bash
python experiments/Aurora-demo1/tools/build_traffic_segments.py
ls cache/dataset/aurora_segments/round{1,2}/
ls -lh cache/dataset/aurora_baseline_round1*_shuffled.jsonl cache/dataset/aurora_bootstrap_seed_1k.jsonl
```

期望 5 × 2 = 10 个 24K segment + 120K baseline-1 + 240K baseline-2 + 1K bootstrap。

### 7.0.5b Phase 0.5b：训练两条 baseline（已完成）

两条 baseline 对应 online 走完 round1（120K）和 round2（240K）的数据曝光量。

```bash
# baseline_round1_2 跑得久（~6h），gpuh2001
sbatch --nodelist=gpuh2001 \
       experiments/Aurora-demo1/train_baseline.sh round1_2

# baseline_round1 跑得快（~3h），gpuh2002
sbatch --nodelist=gpuh2002 \
       experiments/Aurora-demo1/train_baseline.sh round1

squeue -u $USER -o "%.10i %.20j %.8T %.10M %.6D %R"
```

> 如果 gpuh2002 被其他用户占了 CPU/RAM（如长跑 val 任务），加 `--cpus-per-task=24
> --mem=800G` 限制资源以与他们共存。

完成后两个都得 COMPLETED：

```bash
sacct -j <jobid_r1>,<jobid_r1_2> --format=JobID,State,Elapsed,ExitCode
ls -d experiments/Aurora-demo1/baseline_train_round1/epoch_*_step_*
ls -d experiments/Aurora-demo1/baseline_train_round1_2/epoch_*_step_*
```

**实测结果**：
- round1: `epoch_4_step_37500`，acc=0.81，job 81190 / 2h17m / gpuh2002
- round1_2: `epoch_4_step_75000`，acc=0.84，job 81189 / 4h35m / gpuh2001

### 7.1 Phase 1：bench baseline 在 5 个 domain eval 上（已完成）

```bash
sbatch experiments/Aurora-demo1/static_refs_bench.sh
# 完成后:
cat experiments/Aurora-demo1/results/static_refs/static_refs.csv
ls experiments/Aurora-demo1/results/static_refs/failures.log 2>/dev/null && \
    cat experiments/Aurora-demo1/results/static_refs/failures.log
```

**已完成（job 81279）**：2 个 baseline × 5 个 domain = 10 个 AL 测试任务全 OK，AL 在 2.2–3.6 合理区间。但出现反直觉：
round1_2（240K）在 5/5 domain 上 AL 反而比 round1（120K）低 0.03–0.12，详见 §12 Findings。

**Phase 0.5b-bis + Phase 1-bis 已完成**：round1_2 从 5 epoch 续训到 8 epoch（job 81299，final ckpt `epoch_7_step_120000`），随后重跑 baseline_round1_2 在 5 个 domain 上的 AL 测试（job 81366）。结果只在 code 上超过 baseline_round1，4/5 domain 仍低于 baseline_round1，因此最终主图默认不画 baseline2。

**8-epoch re-bench 结果**：

| domain | baseline_round1 (5ep) | baseline_round1_2 (8ep) | 结论 |
|---|---:|---:|---|
| chat | 2.3230 | 2.2746 | baseline2 更低 |
| code | 2.5821 | 2.6121 | baseline2 更高 |
| commonsense | 2.3361 | 2.3286 | baseline2 略低 |
| finance | 2.2866 | 2.2521 | baseline2 更低 |
| math | 3.6034 | 3.5196 | baseline2 更低 |

**判断 5 个 AL 数字合理性**：
- 典型预期：每 cell AL ≈ 2.0–3.0
- `baseline_round1_2 ≥ baseline_round1`（多 120K 数据），同 domain 内差距应在 0.1–0.3
- 异常信号：AL ≈ 1.0（draft 没 load 上）/ 跨 baseline 差距 >1（数据不饱和）/ 某 domain 远低于其它（vocab/格式不对）

### 7.1.bis Phase 1-bis：baseline_round1_2 在 5 个 domain 上的 AL 重测（已完成）

已完成：job 81366，耗时 11m20s，`COMPLETED 0:0`。该 job 使用 `STATIC_REF_VARIANTS='round1_2'` 调用 [static_refs_bench.sh](static_refs_bench.sh)，只重测 baseline_round1_2 在 5 个 domain（chat/code/commonsense/finance/math）上的 AL。

```bash
STATIC_REF_VARIANTS='round1_2' sbatch \
    --job-name=aurora_static_r1_2_rebench \
    --time=01:00:00 \
    experiments/Aurora-demo1/static_refs_bench.sh

# 完成后:
sacct -j 81366 --format=JobID,JobName%30,State,ExitCode,Elapsed,NodeList -P
cat experiments/Aurora-demo1/results/static_refs/static_refs.csv
```

**判断**：续训到 8 epoch 后，baseline_round1_2 只在 code 上超过 baseline_round1，4/5 domain 仍低于 baseline_round1。因此按当前决策，最终主图只画 baseline_round1，baseline_round1_2 作为 secondary finding 保留。

### 7.2 Phase 2：smoke run（startup 可观测性已重做 / ~1h）

**当前一轮重提的判定流程**（拷过去就用）：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 1) Patch + tooling 健康
python experiments/Aurora-demo1/tools/verify_runsh_patch.py --repo-root "$(git rev-parse --show-toplevel)"
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py --repo-root "$(git rev-parse --show-toplevel)"

# 2) 提交 smoke（callback/sglang wait 拉到 2400s，retry 3 次），把 jobid 接住
JOBID=$(sbatch --parsable --export=ALL,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=2400,RAY_WORKER_PORT_SPAN=4000,AURORA_SGLANG_START_RETRIES=3,SGLANG_GPUS=2,SGLANG_TP_SIZE=1 \
  --cpus-per-task=72 --mem=1200G \
  experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42)
echo "submitted job: $JOBID"

# 3) 用 --job-id 直接锁定本轮（避免 monitor 选到上一轮残留 dir）。
#    --watch 30 会一直等到 traffic_timeline_live.csv 出来再开始翻屏。
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --job-id "$JOBID" --watch 30
```

`monitor_aurora_run.py` 读 `traffic_timeline_live.csv`。该 csv 在进入 `_run_aurora_core.sh::run_aurora_core` 函数第一步就建立，因此**任何**时刻只要 wrapper 进入函数体，监控就能拿到状态。常见阶段语义：

- `startup_begin` → 进入 wrapper，环境/conda 还没装
- `sanity_done` → 数据/segment/draft_config sanity 通过
- `ports_allocated` → SGLang/callback/Ray/dist-init/Ray-worker 全部端口已选好
- `patch_done` → vendor `run.sh` 已 patch 完毕（写入 `run_patched_<jid>.sh`）
- `trainer_launched` → patched run.sh 已 fork（注意：此后整体会沉默 ~5–15min 是正常的，trainer 在 init Ray + 编译 inductor + 拉 mooncake）
- `heartbeat`（每 60s 一行）→ wrapper 还活着，告诉你 `training_alive` / `callback` 两个 health 探测的最新值
- `callback_ready` → trainer callback `/health` 响应了，scratch draft 接下来会被 trainer 写出
- `scratch_draft_ready` → `$OUTPUT_DIR/scratch_draft_model/config.json` 出现，SGLang 即将启动
- `sglang_ready` → SGLang `/health` 通过，开始切 traffic 段
- `traffic_loop_begin` → 进入 10 段循环
- `start` / `done` → 每段 send_requests 起停（这两行的 `seg_idx ≥ 0`）
- `draining` / `run_done` / `trainer_exit` / `fatal` → 收尾

**已知失败 + 当前修复状态**：

最新失败 job：81434 on gpuh2001。失败点：进入 patched `run.sh` 后 callback `/health` 在 600s 内没起来。
- ✅ 已把 callback/sglang wait 改成 `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT`，默认 1800s/900s，建议提交时显式 `2400/2400`。
- ✅ 已把 `TORCHINDUCTOR_CACHE_DIR` 从"per-job 冷起"改成 `cache/compiled_kernels/aurora_<mode>_<host>` 共享：第一次冷编译之后所有 smoke / full / 重试都走热缓存。
- ✅ Startup 阶段不再"沉默挂起"：sglang wait loop 每 60s 落一行 `heartbeat`，stderr 也会同步一行。等 5min 没有 heartbeat = 监控本身挂了，看 SLURM stdout。

更早失败 job：81433。把 `RAY_WORKER_MIN_PORT` 算成了 `83300`，超过 Ray 允许的 `1024-65535`。已通过 `40000 + (port_seed % 200) * 100`、`_pick_free_port_range` 收窄 + fail-fast 修复。

前一轮真正进入 SGLang 的失败 job 是 81430 on gpuh2001。相比 81428，它已经通过 Qwen3-4B 本地 snapshot、Mooncake conda libstdc++、Ray/trainer、1K bootstrap tokenization、scratch draft materialization、callback server readiness，并且 SGLang 已经成功加载 target/draft 权重。81430 的失败点是 **Ray worker 动态端口与 SGLang port 冲突**：本轮 wrapper 选择 `SGLANG_PORT=34300`，但 vendor `ray start` 没有限制 worker port range，导致 SGLang HTTP server bind `0.0.0.0:34300` 报 `address already in use`，随后 warmup `/model_info` 超时。现在 `_run_aurora_core.sh` patch vendor `ray start`，显式设置 `--min-worker-port/--max-worker-port`，把 Ray worker 端口隔离到独立区间，避免占用 SGLang / callback / mooncake / Ray head 端口。

前一轮 81428 的两个 blocker 也已保持修复：

1. **Qwen3-4B target model 指向了不完整的 repo cache**：`SpecForge/cache/models--Qwen--Qwen3-4B` 只有第 3 个 safetensors shard，前两个 shard 是 `.incomplete`，导致 offline 模式下 `AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")` 找不到完整 cache。现在 `_run_aurora_core.sh` 改为显式使用完整的本机 HF snapshot：`/data/home/chuyi2024/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c`，并 fail-fast 检查 3 个 shard + tokenizer/config 文件。
2. **mooncake_master 需要 conda 的 libstdc++**：直接运行报 `GLIBCXX_3.4.30 not found`，因为子进程拿到了系统 `/lib64/libstdc++.so.6`。现在 wrapper 在启动 Aurora 前导出 `LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...`，并把 patched vendor `run.sh` 里的 `HF_HOME` / `TORCHINDUCTOR_CACHE_DIR` / `AURORA_LOG_LEVEL` 改成环境变量优先生效；`AURORA_LOG_LEVEL=DEBUG` 让下一次若 mooncake 仍失败能看到 stdout/stderr。

重提 smoke（继续用 72 CPU / 1200G memory 与同节点 CPU job 共存；建议显式拉长 wait timeout）：

```bash
sbatch --export=ALL,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=2400,RAY_WORKER_PORT_SPAN=4000,AURORA_SGLANG_START_RETRIES=3,SGLANG_GPUS=2,SGLANG_TP_SIZE=1 \
    --cpus-per-task=72 --mem=1200G \
    experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42
```

失败过的 smoke 启动尝试：
- 81393：GPU 节点离线导致 `8.8.8.8` IP 探测失败，未进入训练。
- 81403 / 81414 / 81415 / 81416：修复 patch 语法/验证阶段失败，未进入训练。
- 81418：IP 问题已解决，但 Ray head 端口落入 worker port 范围，未进入训练。
- 81419：patched `run.sh` 放在 repo cache 下，导致 `SCRIPT_DIR/config.yaml` 指错路径。
- 81427：`LOCAL_IP=127.0.0.1` 与 Ray live node IP `172.16.8.66` 不一致。
- 81428：Ray/trainer 已启动，但 target model cache 指到不完整 repo cache，且 mooncake_master 缺 conda libstdc++。
- 81430：target/draft load + Mooncake + scratch draft 都成功，SGLang bind `34300` 失败；根因是 Ray worker 动态端口占用了 SGLang port，已通过限制 Ray worker port range 修复。
- 81433：未进入训练；Ray worker port range 被算成 `83300-83399`，超过 Ray 上限 65535，已把 range base 修到合法区间。
- 81434：训练进程存活但 callback readiness 在 600s 超时；现已把 callback/sglang wait 改成 `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT` 可配置，并通过 patch verifier 验证。

监控命令（推荐先用 `monitor_aurora_run.py`，等到 traffic 段开始再看 ckpt / sglang.log）：

```bash
# 一次性快照（含 ELAPSED / PHASE / SEGMENTS / HANG?）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke

# 持续监控（每 30s 自刷新到终态退出）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke --watch 30

# 进入 traffic 段后才有意义的几条
squeue -j <jobid> -o "%.18i %.30j %.8T %.10M %.6D %R"
ls -d experiments/Aurora-demo1/checkpoints/sequential_smoke_seed42_*/checkpoints/*/
cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/traffic_timeline.csv
grep -E 'spec_accept_length|loss' "$(cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/sglang_log_path.txt 2>/dev/null | tail -1)" | head -30
```

10 分钟没看到段进展时的三条定位命令（按顺序跑）：

```bash
# 1) wrapper 阶段（PHASE 应在 trainer_launched 之后；HANG? 给疑似挂起判定）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke

# 2) 主日志末尾（trainer 任何 stack trace / mooncake 报错都在这）
tail -n 200 experiments/Aurora-demo1/logs/aurora_sequential_<jid>.log

# 3) SGLang 日志末尾（bind 错误 / cuda OOM / weight load 卡点都在这）
tail -n 200 "$(cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/sglang_log_path.txt | tail -1)"
```

启动前可先做 patch 验证（避免 run.sh 结构变化导致 sed/python rewrite 漏命中）：

```bash
python experiments/Aurora-demo1/tools/verify_runsh_patch.py --repo-root "$(git rev-parse --show-toplevel)"
```

> 默认优先验证本地 `vendor/aurora/.../run.sh`（如果存在）；本地 vendor 不存在时才回退到 GitHub upstream。

**通过判据（必须全部 pass）**：
1. 至少 5 个 snapshot 落到 `checkpoints/<run>/checkpoints/<sub>/config.json`
2. `traffic_timeline.csv` 有 10 行（10 段都跑完）
3. SGLang log 中能 grep 到 `spec_accept_length` 字段（log level 2 patch 生效）
4. live AL trace 起点 ~1.0，第一段（math）末尾爬到 ≥1.5

### 7.3 Phase 3：full sequential run（~3.5h）

```bash
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

如要 force 覆盖已有 output_dir（除非很确定，否则别用）：
```bash
sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

### 7.4 Phase 6：snapshot bench wave（~3.3h）

```bash
sbatch experiments/Aurora-demo1/snapshot_bench_wave.sh
```

### 7.5 Phase 7：analysis 出主图（登录节点，~10 min）

```bash
RESULTS_DIR=$(ls -td experiments/Aurora-demo1/results/sequential_seed42 | head -1)
# CRITICAL: parse SGLang's per-request log, NOT the wrapper stdout.
# The path is captured by _run_aurora_core.sh into sglang_log_path.txt.
SGLANG_LOG=$(cat "$RESULTS_DIR/sglang_log_path.txt")
ls -lh "$SGLANG_LOG"

python experiments/Aurora-demo1/tools/parse_sglang_log.py \
    --log "$SGLANG_LOG" \
    --out "$RESULTS_DIR/live_trace.csv" \
    --fallback-mtime

python experiments/Aurora-demo1/analysis/sequential_trajectory.py \
    --live-csv "$RESULTS_DIR/live_trace.csv" \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory.csv \
    --timeline-csv "$RESULTS_DIR/traffic_timeline.csv" \
    --baseline-static-csv experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/sequential_trajectory.png

python experiments/Aurora-demo1/analysis/forgetting_metrics.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory.csv \
    --timeline-csv "$RESULTS_DIR/traffic_timeline.csv" \
    --baseline-static-csv experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/forgetting_summary.md
```

---

## 8. 主要交付物

| 文件 | 内容 |
|---|---|
| `figures/sequential_trajectory.png` | **主图**：live AL trace（连续曲线，从 ~1.0 起爬）+ 选中 4 个 frozen checkpoint 的 5-domain AL bench 横线 + baseline_round1 在 5 个 domain 上的静态参考线 + 10 个 traffic segment 颜色背景；baseline_round1_2 不进入主图，作为 §12 secondary finding |
| `figures/forgetting_summary.md` | 每个 domain 的 (peak_round1, end_round1, return_round2, peak_round2, forgetting, recovery, vs_b1, vs_b2) 表 + 跨 domain bootstrap 95% CI |
| `results/sequential_seed42/run_meta.json` | 复现元数据（git commit / sglang version / yaml dump / port allocation / traffic seq）|
| `results/sequential_seed42/traffic_timeline.csv` | 10 个 segment 的 (start_unix, end_unix, exit_code, n_samples) |
| `results/sequential_seed42/live_trace.csv` | 每个 request 的 (req_idx, t_unix, accept_length, output_tokens, prompt_tokens) |
| `results/frozen_eval_trajectory.csv` | snapshot × eval × rep 的 AL_mean/AL_std |
| `results/static_refs/static_refs.csv` | baseline draft × 5 eval 的 AL_mean |

---

## 9. 主要解读路径

读图流程（按主图从左到右）：

1. **起点 (req_idx≈0)**：live AL ≈ 1.0（random draft，一个 token 都不接）
2. **Round1 math 段**：AL 应迅速上升（数据丰富，模型快速学 math）
3. **切到 Round1 code**：AL 应抖动 / 下降 / 重新爬（domain shift 冲击）
4. **……round1 走完……**
5. **Round2 math 段开始（关键）**：
   - 如果 AL 立刻接近 round1 的 math peak → **几乎无 forgetting**（参数仍记得）
   - 如果 AL 大幅低于 round1 peak → **catastrophic forgetting**
   - round2 重训能不能完全恢复 round1 peak → **recovery rate**
6. **跟 baseline 静态线对比**：online 末端 > baseline 线 → online 训值得花算力；< 则 offline shuffle 更好

---

## 10. 已知风险 & 监控点

- **Aurora trainer 在 traffic 切换时是否抗住**：每段切换有 `kill -0 training_pid` liveness
  check；如训练进程在切段中死，整 run abort 并报段号。
- **Random init AL 起点**：参考图从 1.0 起爬到 ~2.5 用了 ~5K request；预计我们也是这个量级。
  smoke 的 ~10K request × 10 段 × 1K 应该足以观察到第一段开始爬升的形状。
- **snapshot 落盘**：Aurora 真实 dump 子目录命名（iter_N / step_N / ckpt_N）由 Aurora
  trainer 决定；我们的 scan 代码用 "任何含 config.json 的子目录" 兼容。
- **磁盘空间**：~50 snapshots × ~2 GB（draft 全量）= 100 GB，加上 SGLang log（log
  level 2 较大）~5-10 GB。preflight 检查 100 GB 空闲。

---

## 11. 设计演进 & 废弃产物

原 plan 设计 3 个独立 Aurora run（unseen / included / oracle，单 traffic = math），
不能回答 sequential forgetting 问题。本次彻底重写（commit `aaf8044`）。废弃：

- `train_init_drafts.sh`（替换为 `train_baseline.sh`）
- `prepare_initial_drafts.sh`（不再需要）
- `run_aurora_{unseen,included,oracle}.sh`（替换为 `run_aurora_sequential.sh`）
- `analysis/{al_trajectory,al_vs_exposure,cold_start_metrics}.py`（替换为
  `sequential_trajectory.py` + `forgetting_metrics.py`）

`init_drafts_train/chat/` 那次完成的 80776 训练（5 epoch × 50K chat）保留在 disk 当
debug 用 ckpt，新设计不依赖。

---

## 12. Findings

跑完后回填。建议结构：

- 主图发现的 **catastrophic forgetting 强度**（每个 domain 的 forgetting 量化）
- **online vs baseline ceiling** 比较结论（哪个 domain 上 online 赢 / 输）
- **recovery rate**：round2 重训能否回到 round1 peak
- 下一步算法改进入口（replay buffer / EWC / 多 domain shuffle online buffer 等）

### 反直觉发现（Phase 1，2026-04-28）

5-epoch 训练下，**baseline_round1_2（240K shuffled）在 5/5 eval domain 上 AL 反而比 baseline_round1（120K shuffled）低 0.03–0.12**：

| domain | baseline_round1 (120K) | baseline_round1_2 (240K) | Δ |
|---|---:|---:|---:|
| chat | 2.32 | 2.26 | -0.07 |
| code | 2.58 | 2.58 | 0.00 |
| commonsense | 2.34 | 2.31 | -0.03 |
| finance | 2.29 | 2.22 | -0.07 |
| math | 3.60 | 3.48 | -0.12 |

排除假设（已验证）：
- ❌ **数据 shuffle bug**：`build_traffic_segments.py` 在拼完 5 domain 后调 `deterministic_shuffle_in_place`（line 97），head-100 直方图跨 11 个 id 前缀均匀，验证 jsonl shuffled。
- ❌ **DataLoader 不 shuffle**：`scripts/train_eagle3.py:504` 显式 `shuffle=True`，`:874` `sampler.set_epoch(epoch+1)` per-epoch 重 seed。
- ❌ **bench 配置不一致**：两条 baseline 用同 spec config (1,5,1,6) / 同 eval split / 同 dtype，10 cell 全 exit 0、AL 在合理区间。
- ❌ **draft load 失败**：bench log 显示 weights loaded、accept_length 在 decode batch 中 ≈ 2–3。

候选解释（按概率）：
- (a) **N=200 prompts × 1 rep 噪声**：单测 SE ≈ 0.02–0.05，5/5 同向不太像纯随机，但仍可能。Phase 6 wave 跑 2 rep 会 settle。
- (b) **240K 在 5 epoch 下欠训**：train acc round1=0.81（饱和振荡）vs round1_2=0.84（仍在涨）；matched-passes（600K）下 round1 已 E4 末，round1_2 还在 E2 中。Phase 0.5b-bis 已续训验证：8 epoch 后 AL 小幅改善，但 4/5 domain 仍低于 baseline_round1。
- (c) **真发现 "more shuffle data 不一定 helps"**：round1 反而更易 fit 与 eval 分布吻合的子结构。

Phase 1-bis 结论（8-epoch re-bench，job 81366）：

| domain | baseline_round1 (5ep) | baseline_round1_2 (8ep) | Δ |
|---|---:|---:|---:|
| chat | 2.3230 | 2.2746 | -0.0484 |
| code | 2.5821 | 2.6121 | +0.0300 |
| commonsense | 2.3361 | 2.3286 | -0.0075 |
| finance | 2.2866 | 2.2521 | -0.0345 |
| math | 3.6034 | 3.5196 | -0.0838 |

判定：续训到 8 epoch 后，baseline_round1_2 只在 code 上超过 baseline_round1，4/5 domain 仍低于 baseline_round1。因此当前主图只画 baseline_round1；baseline_round1_2 保留为 secondary finding，不作为主图 reference line。

---

## 13. 给师兄 / Reviewer 的问题

**§10 已知风险** 列了 1 个仍未确认的问题（**snapshot dump 子目录命名格式**：iter_N /
step_N / ckpt_N？）。smoke run 第一次成功后能直接看到答案，不阻塞实验启动。

**代码 review** 见 [CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)。仅在用户手动要求
做 codex review 时才更新该 prompt 文件，常规进度同步不动它。
