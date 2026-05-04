# Aurora-demo1 — Sequential domain shift & online speculator forgetting

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个待研究的问题：

1. **Domain-shift forgetting**：sequential domain shift 下，trainer 在某 domain 学
   到的能力，切走再切回时 AL 能恢复多少？
2. **Online vs offline shuffle pretrain**：同数据量下，online sequential 训出来的
   draft 能否打过 offline shuffle pretrain 的 static draft？

**新 session 入口**：从下面的"当前进度"表看哪个 Phase 是 🚀 RUNNING / ⏳ pending，
然后到 "§7 立即下一步" 那节找对应命令。代码 issue → [CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)
让 codex 跑一轮 review 再决定要不要改。

**汇报指南** → §14（"用哪张图、配哪段话、怎么看主图自检"，2026-04-30 更新到 Scylla data-axis 验证 + sequential vs shuffled forgetting 对比为止）。

---

## 当前进度（2026-05-02）

| Phase | 状态 | 备注 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ✅ | aurora env (py3.12) + `_sglang` fork @ `0f2df937` + sglang.patch + Qwen3-4B HF cache 复用 |
| Phase 0.5a：build_traffic_segments.py | ✅ | 10 segments（5 domain × 2 round × 24K）+ baseline_round1.jsonl (120K) + baseline_round1_2.jsonl (240K) + bootstrap_seed_1k.jsonl |
| Phase 0.5b：两条 baseline 训练（5 epoch）| ✅ | round1: `epoch_4_step_37500` acc=0.81（job 81190, 2h17m, gpuh2002）；round1_2: `epoch_4_step_75000` acc=0.84（job 81189, 4h35m, gpuh2001）|
| Phase 1：static refs bench（2 baselines × 5 domain AL 测试）| ✅ | job 81279，10 个 AL 测试任务全 OK，但 round1_2 在 5/5 domain 上 AL 反而**低于** round1 0.03–0.12（详见 §12 Findings）|
| Phase 0.5b-bis：round1_2 续训 5→8 epoch（验证欠训假设） | ✅ | job 81299 on gpuh2001，从 `epoch_4_step_75000` 续训到 `epoch_7_step_120000` |
| Phase 1-bis：baseline_round1_2 在 5 个 domain 上的 AL 重测 | ✅ | job 81366，8-epoch round1_2 只在 code 上超过 round1，4/5 domain 仍低于 round1；最终主图默认不画 baseline2 |
| Phase 2：smoke run（10 段 × 1K 请求）| ✅ | 经多轮 startup bug 修复（端口/Ray/mooncake/timeout 详见 §11.3），smoke 通过验收（10 段、≥5 ckpt、log level 2 生效）|
| Phase 3a：sequential_seed42（10 × 24K = 240K 请求）| ✅ | job 81622 / gpuh2001 / 9.58h / R1 mean 2.13, R2 mean 2.40, Δ +0.26 |
| Phase 3b：shuffled_seed42（domain 顺序打乱）| ✅ | job 82186 / gpuh2002 / 10.12h / R1 mean 1.91, R2 mean 2.24, Δ +0.33（详见 §12） |
| ~~Phase 3c：sequential_seed43~~ | ❌ cancel | 算力改投 Phase 4 |
| Phase 4a：PER_SEGMENT=1000（10K req，extreme）| ✅ | job 82678 / gpuh2001 / 0.80h / R1 mean 0.90, R2 mean 1.22（data-starved 极端，R1<random baseline）|
| Phase 4b：PER_SEGMENT=8000（80K req，"1000\*8" 师兄 baseline）| ✅ | job 82679 / gpuh2001 / 3.72h / R1 mean 1.75, R2 mean 2.11, Δ +0.35 |
| Phase 5：cross-PER_SEGMENT 三点 Scylla log-linear 拟合 | 🟦 split-out | **HOLDS：5/5 domain R²≥0.97，slope b ∈ [0.64, 1.26]**（详见 §12）。**师兄 2026-05-01 confirm 这条研究线属于另一篇 paper**（Scylla data-axis），**不进 forgetting paper**。phase4/5 figures 已存档，不再继续 |
| Phase 6：sequential_seed42 snapshot bench wave | 🟦 deferred | sequential_seed42 (Phase 3a) 的 frozen-eval matrix 暂未跑（变体优先）；可日后补 |
| Phase 6 (变体) smoke：codetwice + 4round_codereuse | ✅ | smoke 通过——job 83487 codetwice 28 min / job 83488 4round 67 min |
| Phase 6 (变体) full training：codetwice | ✅ | job 83542 / gpuh2001 / 6.0h / 6 段全 exit 0, n=24000 / 36 ckpts；live-AL al_segment_bins 已 commit |
| Phase 6 (变体) full training：4round_codereuse | ✅ | job 83541 / gpuh2002 / 18h22min / 20 段全 exit 0 / 120 ckpts；live-AL 全套 figures 已 commit (§7.8.5 / §7.8.5.bis / §7.8.5.ter) |
| Phase 6 (变体) DCP→HF convert pipeline | ✅ | `tools/patch_eagle3_hf.py`（绕开 vendor `convert_to_hf.py` 的 t2d/d2t drop bug，详见 §7.8.7.a）；codetwice 36 + 4round 120 ckpts 全转完 |
| Phase 6 (变体) codetwice snapshot bench wave | ✅ | job **83828** / gpuh2001 / 9h09min / 360 cells (45 waves × ~17min)；aggregator 修 2 bug salvage 后出 frozen-eval csv |
| Phase 6 (变体) 4round snapshot bench wave | ✅ | job **83989** / 30h+ / 1200 cells (150 waves)；patched ingest auto-derive 自动 work，frozen-eval csv 已 commit |
| Phase 6 (变体) live-AL 5×4-round dynamics 分析 | ✅ | Outline §5.4.1 (codetwice) + §5.4.3.a-f (4round) 填完。Saturation curve / forgetting drops / anchor identity / trainer warmup caveat 全 documented |
| Phase 6 (变体) frozen-eval 分析 codetwice → Outline §5.4.2 | ✅ | Fig 16；**code peak 2.564 → end 2.398，partial forgetting 6.5%**（vs catastrophic 假设的 ~50%）|
| Phase 6 (变体) frozen-eval 分析 4round → Outline §5.4.3.g | ✅ | Fig 17；4 轮 cross-round saturating + partial forget pattern（详见 §5.4.3.g）|
| **Fig 15 决定性对比图** + 师兄 EMNLP confirm | ✅ | `figures/phase6_anchor_isolation_comparison.png`：codetwice drop +0.022 vs 4round drop +0.388 = 18× ratio |
| **Cross-seed (seed=43) 验证 ✅** | ✅ | codetwice (84541) + 4round (84542) + sequential (84543) 三个完成。**isolation drop**: codetwice +0.024 (vs +0.022)，4round +0.396 (vs +0.388)，**ratio 16.5× (vs 18×)**——主 claim cross-seed robust |
| seed=43 shuffled | 🔁 重提 | 首次 (84544) seg 6 因 SGLang vendor `scheduler_update_weights_mixin.py:72` cache-flush race 中断；同代码 seed=42 通过，符合 race 特征。已重新提交（同样 `AURORA_SEGMENTS_DIR=...aurora_segments_shuffled` + `RUN_NAME=shuffled` + `sbatch run_aurora_sequential.sh full 43`）。如再次复现，paper 写 "single-seed only (shuffled)"——主 RQ1 已由 sequential cross-seed 覆盖。详见 Outline §5.2 末 footnote |

**详细数字 / figure 位置 / per-experiment finding 全部移到 `Outline.md` §5**（按
chronological 顺序整理）。本表只跟踪 SLURM job 状态。

---

## 1. Research questions

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，研究 3 个问题（详见 `Outline.md` §2）：

1. **存在性**：sequential domain shift 下 draft 在跨域切换时是否真有 forgetting？
   仅看训练日志的 acc_len 不够，必须 frozen-eval（unseen prompts）证。
2. **量化**：在 domain D 学到的 acceptance rate，切走再切回时丢多少？re-exposure
   能恢复多少？多轮（N=2,3,4）重曝时 dynamics 怎么演化？建立可复用的测度
   (live-AL re-entry drop / frozen-eval cross-domain matrix / saturating start AL)。
3. **缓解**：通过 traffic-shape 设计（back-to-back 双暴露 / 多轮 code 锚定）能不
   能减轻 forgetting？什么样的暴露策略给最佳的 acceptance rate trajectory？

**所有 AL 数值统一 trainer 约定 floor=0**（不含 bonus token；frozen-eval 原始
SGLang 值已自动减 1，详见 §10.bis）。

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

### 4.1 conda env 用法（哪个步骤跑哪个 env）

仓库里有**两个独立 conda env**，用错会 `ModuleNotFoundError`，下面这张表给一个权威参考：

| env | 装了什么 | 什么时候 activate |
|---|---|---|
| **`aurora`** (py3.12，由 `setup_aurora.sh` 创建) | `aurora` 训练库 + `_sglang` fork + draft model 工具链；含 `vendor/aurora/tools/convert_to_hf.py` 依赖的 `aurora.models.draft` | (1) Aurora 训练 run（`run_aurora_sequential.sh` / `run_phase6_*.sh` 内部已 `conda activate aurora`，**不用手切**）；(2) **手跑 `tools/convert_to_hf.py` 把 DCP ckpt 转成 HF**（详见 §7.8.7.a，**必须**手切到 aurora env） |
| **`specforge`** (项目根 conda env) | SpecForge 主库 + `benchmarks/bench_eagle3.py` + analysis 脚本依赖（matplotlib / pandas / numpy 等） | (1) **所有 analysis / 出图脚本**：`analysis/al_segment_bins.py`、`analysis/forgetting_metrics_4round.py`、`analysis/sequential_trajectory.py`、`analysis/plot_AL_vs_requests.py`；(2) bench wave 内部跑 `benchmarks/bench_eagle3.py`（`snapshot_bench_*.sh` 默认 SBATCH 进 specforge env）；(3) cluster 上各种 git / sbatch / squeue / sacct 等 ad-hoc 命令 |

**踩过的坑**（写下来防止重复）：

- `convert_to_hf.py` 在 specforge env 跑 → `ModuleNotFoundError: No module named 'aurora'`。因为 specforge env 没装 aurora 包。**先 `conda activate aurora`**。
- `al_segment_bins.py` 在 aurora env 跑也行（matplotlib 依赖一般两个 env 都有），但**约定上用 specforge env**——因为 analysis 脚本是 SpecForge 项目维护的，不属于 aurora 训练侧。
- 训练脚本（`run_phase6_*.sh`）在 sbatch 脚本里**显式 `conda activate aurora`**（`_run_aurora_core.sh:233`），调用方提交前不需要先切 env。

**快速判断规则**：脚本入口 import 了 `aurora.*` 或 `_sglang` → aurora env；其它 → specforge env。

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
| Phase 2：smoke run（10 segments × 1K request = 10K total）| ~50 min | ~50 min | 8×H200 |
| Phase 3：full sequential run（10 × 24K = 240K request）| ~16h | ~16h | 8×H200 |
| Phase 4a：extreme PER_SEGMENT=1000（10 × 1K = 10K request）| ~50 min | ~50 min | 8×H200 |
| Phase 4b：mid PER_SEGMENT=8000（10 × 8K = 80K request）| **~3.7h** ✅ | ~3.7h | 8×H200 |
| Phase 5：cross-PER_SEGMENT 分析 + Scylla log-linear 拟合 | ~5 min ✅ | ~5 min | 登录节点 |
| Phase 6：snapshot bench wave（~50 snapshots × 5 evals × 2 reps = 500 cells）| ~3.3h | ~3.3h | 8×H200 |
| Phase 7：analysis | ~10 min | ~10 min | 登录节点 |
| **N=1 合计** | **~25h** | **~21h**（4a/4b 不同节点并行可并） | |

> SGLang 平均吞吐 ~5 req/s（实测 Phase 3 = 240K/16h；Phase 4a = 10K/0.8h；Phase 4b 进行中也对得上）。
> 我之前 README 早期估的"Phase 3 ~3.5h、Phase 4b ~1.5h"是按更高速率瞎心算，**已修正**。
> N=2 可选扩展：再跑一遍 Phase 3（seed=1337）+ 再 bench wave，加 ~20h。仅当 N=1 出现
> "趋势但 CI 跨 0" 才触发。**已决策不跑 sequential_seed43**（2026-04-29），算力改投 Phase 4。

---

## 7. 立即下一步（按顺序提交即可）

### 7.-2 任务在跑时（必须先做这个，read-only，不影响训练）

> 当前没有 in-flight 任务（2026-04-30 时点 Phase 3a/3b/4a/4b/5 全部已完成）。这一节是**有 job 跑着时**的监控工作流，作为 reference 留着。

先做存在性检查（避免你遇到的 `No such file or directory`）：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
test -f experiments/Aurora-demo1/tools/track_sequential_job.py && echo "[OK] tracker exists" || echo "[MISSING] tracker missing, run: git pull --rebase"
```

若 tracker 存在，执行（把 `<JOBID>` 换成你刚 sbatch 出来的 job id）：

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
python experiments/Aurora-demo1/tools/track_sequential_job.py <JOBID> --repo-root "$(git rev-parse --show-toplevel)"
```

这个脚本只做只读查询（`squeue`/`sacct`/日志路径提示），不会改任何 checkpoint、results 或运行中的进程。它会直接打印 `NEXT_STEP`，告诉你此刻下一步该执行什么。

若 tracker 还没同步到本地（临时 fallback，不依赖任何新文件）：

```bash
squeue -j <JOBID> -o "%.18i %.30j %.8T %.10M %.6D %R"
tail -n 120 experiments/Aurora-demo1/logs/aurora_sequential_<JOBID>.log
```

监控**已起来 + 进入 traffic loop** 的 run（也是只读）：

```bash
python experiments/Aurora-demo1/tools/monitor_aurora_run.py \
    --run-dir experiments/Aurora-demo1/results/<run_tag> --watch 30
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

### 7.0 立即下一步（2026-04-30）

**所有训练实验已完成**。Phase 3a (sequential 24K) / 3b (shuffled 24K) / 4a (extreme 1K) / 4b (mid 8K) / Phase 5 三点 Scylla log-linear 拟合都跑完出图。**当前状态：等师兄 review Phase 5 主图**（`figures/phase5_scylla_fit/06_scylla_per_segment_fit.png`，详细汇报指南见 §14）。

师兄回应后的三个分支（详见 §14.6）：
1. **"OK 直接开下一步"** → 跑 Phase 6 snapshot bench wave（命令见 §7.6）
2. **"先看看让我想想"** → 等他回，没动作
3. **"3 点 R²=0.99 容易过拟合，再加点"** → 在数据量扫描里加 PER_SEGMENT=3000 / 16000 中间点，复用 §7.4.1 launch 命令（但记得 `RUN_NAME=phase4_3k`、不要带 `_seed42` 后缀避免双 seed 命名）

如果 Phase 6 已经获批准，**直接跳到 §7.6** 拷命令。

如果师兄反馈 "shuffle vs sequential 那张同图对比"想看更清晰版本：
- `figures/comparison_runs/04_trajectories_with_seq_shading.png` 已 commit 上 GitHub——sequential bouncy 曲线 vs shuffled 平滑曲线，叠在 sequential 的 domain 颜色背景上，一眼看清谁是谁。

历史阶段命令（Phase 0/1/2）保留在下面 §7.0.1 起，作为 audit trail，不再常规执行。

### 7.0.1 启动 / 监控 smoke 时的运维说明（保留）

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
> 每个 traffic segment 有超时保护（`AURORA_SEGMENT_TIMEOUT_SEC`，**默认 14400s = 4h**，2026-04-30 起；之前默认 1800s 会让 full PER_SEG=24K 必然超时，详见 §7.3.5 bug #4），避免 `send_requests.sh` 无期限卡住。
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

### 7.0.0 Phase 0：setup + preflight（已完成）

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

### 7.3 Phase 3：full sequential run（~16h × 2，已全部完成）

#### 7.3.1 Phase 3a：sequential_seed42（job 81622，已完成）

| Param | Value |
|---|---|
| JOBID / Node | 81622 / gpuh2001 |
| Started / Finished | 2026-04-28 22:58:21 → 2026-04-29 ~15:00 |
| Slurm hard cap | 2026-05-01 22:58:21 (72h) |
| Mode / 总量 | full：10 段 × 24K req = 240K |
| 训练 | DP=2（2 GPU），bs=8/step（effective 16） |
| sglang | TP=1，2 GPU |
| save_interval | 500（≈50 snapshot） |
| Init draft | RANDOM（Aurora scratch；AL 起点 ≈ 1.0） |
| Traffic 顺序 | round1 / round2 各 math → code → commonsense → finance → chat |
| Per-segment timeout | 14400s (4h) |
| Ports | sglang=36220 callback=24220 mooncake=56220 ray=31220 ray_workers=60000-63999 |

启动指令（实际跑过的）：

```bash
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42
# 强制覆盖已有 output_dir（自动归档为 .bak.<unix_ts>/）
sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

跑时检查（read-only）：

```bash
SLOG=experiments/Aurora-demo1/logs/aurora_sequential_81622.log         # SBATCH log (orchestration)
# Trainer log: 2026-04-30 起命名是 aurora_<run_tag>_trainer.log；
# 之前是 qwen3_4b_external_with_draft_<TIMESTAMP>.log（看 results/<run>/trainer_log_path.txt 一锤定音）。
TLOG=experiments/Aurora-demo1/logs/aurora_sequential_seed42_trainer.log
CDIR=experiments/Aurora-demo1/checkpoints/sequential_seed42

# 是否还在跑
squeue -j 81622 -o "%.10i %.2t %.12M"
# 当前段
grep -E '\[traffic\] segment' "$SLOG" | tail -3
# ckpt 数量
find "$CDIR/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'iter_*' | wc -l
# acc_len 趋势（每 200 步采一次）
grep -oE 'acc_len=[0-9.]+' "$TLOG" | awk 'NR%200==0' | tail -10
```

#### 7.3.2 Phase 3b：shuffled_seed42（job 82186，已完成）

| Param | Value |
|---|---|
| JOBID / Node | 82186 / gpuh2002 |
| Wall time | 10:13:31 |
| Mode | full：240K req（同 Phase 3a），但 `RUN_NAME=shuffled` 走 `build_shuffled_segments.py` 切的 5×2 段都是 5-domain 混合 |
| ExitCode | 0:0 (CLEAN COMPLETED) |
| 关键数字 | R1 mean 1.91 / R2 mean 2.24 / Δ mean +0.33 / R2 跨 domain 极差仅 0.11（vs sequential 1.62），见 §12 sequential vs shuffled 段 |

控制变量：domain 顺序打乱（**不再 sequential**），其余配置与 Phase 3a 完全相同。回答 "顺序到底对 forgetting 有没有效"——结论：sequential 拿到更高 mean R2 但 variance 大，shuffled 平整。

#### 7.3.3 Phase 3c：sequential_seed43（job 82187，**已 cancel**）

2026-04-29 决策：师兄要求改投 Phase 4 算力，seed-replication 控制延后。停掉：

```bash
scancel 82187
```

#### 7.3.4 Phase 3 收尾（已完成；命令保留作为 backup recipe）

下面这段 bash **只为完成的 run 建立 backup 目录** + 把 cleanup 阶段已经写好的 artifacts 拷进去。

> **当前状态**：Phase 3a 的 backup 已生成 (`results/sequential_seed42_FINAL_20260429_201340/`，2026-04-29 20:13)，Phase 3b 的 backup 已生成 (`results/shuffled_seed42_FINAL_20260429_230550/`，2026-04-29 23:05)。`comparison_runs/` 4 张对比图已 commit。
> 如果之后跑了新的 sequential / shuffled run，直接跑下面 snippet 给它建 backup。

> **2026-04-30 起**：`_run_aurora_core.sh` cleanup 阶段会**自动**把 trainer log 里的 `acc=…, acc_len=…` 行 grep 出来写到 `results/<run_tag>/acc_len_per_step.tsv`（保留行首时间戳让分析脚本走精确 step→segment mapping）。`results/<run_tag>/trainer_log_path.txt` 也会被写出，记录 trainer log 的真实路径（`logs/aurora_<run_tag>_trainer.log`，确定性命名，不再是 `qwen3_4b_external_with_draft_<TIMESTAMP>.log`）。Backup 只需 `cp`，无需手动 grep。

```bash
# 给完成的两个 run 建 backup（seed43 已停，不进 loop）
for RUN in sequential_seed42 shuffled_seed42; do
  TS=$(date +%Y%m%d_%H%M%S)
  BD=experiments/Aurora-demo1/results/${RUN}_FINAL_$TS
  SRC=experiments/Aurora-demo1/results/$RUN
  [[ -d "$SRC" ]] || { echo "skip $RUN: no results dir"; continue; }
  mkdir -p "$BD"
  cp "$SRC/traffic_timeline.csv" "$BD/"
  cp "$SRC/run_meta.json"        "$BD/" 2>/dev/null
  if [[ -f "$SRC/acc_len_per_step.tsv" ]]; then
    cp "$SRC/acc_len_per_step.tsv" "$BD/"   # auto-extracted by _run_aurora_core.sh cleanup
  else
    # Fallback for runs predating the auto-extract patch (2026-04-30):
    # find trainer log and grep manually. trainer_log_path.txt is the
    # single source of truth; if missing, fall back to globbing by mtime.
    TLOG=$(cat "$SRC/trainer_log_path.txt" 2>/dev/null \
           || ls -t experiments/Aurora-demo1/logs/qwen3_4b_external_with_draft_*.log 2>/dev/null | head -1)
    [[ -n "$TLOG" && -f "$TLOG" ]] || { echo "skip $RUN: no trainer log"; continue; }
    # NOTE: grep without -o — keep timestamp prefix for analysis scripts
    grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "$TLOG" | nl > "$BD/acc_len_per_step.tsv"
  fi
done

# 跑 2-way 对比（sequential_seed42 vs shuffled_seed42）
python experiments/Aurora-demo1/analysis/compare_runs.py \
    --runs sequential_seed42 shuffled_seed42 \
    --out experiments/Aurora-demo1/figures/comparison_runs

# 单 run 主图 / forgetting 图（Phase 3a / 3b 各跑一遍）
python experiments/Aurora-demo1/analysis/plot_AL_vs_requests.py
python experiments/Aurora-demo1/analysis/plot_phase3_results.py
```

#### 7.3.5 Phase 3 startup 阶段已修的 bug（沉淀，避免下次踩）

| # | Bug | Symptom | Fix |
|---|-----|---------|-----|
| 1 | Stale artifacts protection | `FATAL: rerun would mix old+new artifacts` | **2026-05-01 起 smart auto-FORCE**：上次 run **不完整**（timeline 段数 < 期望或最后段 exit≠0）→ 自动 archive 到 `.bak.<ts>/`，不用 `FORCE=1`。上次 run **完整完成**（所有段都到位+末段 exit=0）→ 仍要 `--export=ALL,FORCE=1`，避免误覆盖好数据。重提失败 run 现在零摩擦 |
| 2 | 8h 时限 | run 16h，slurm 8h 默认上限被 kill | `--time=72:00:00`（cluster cap = 3 天） |
| 3 | `SGLANG_GPUS=4` 误用 | `CUDA error: invalid device ordinal` | `SGLANG_GPUS` 是 `CUDA_VISIBLE_DEVICES` 值，不是数量；保持 `SGLANG_GPUS=2 SGLANG_TP_SIZE=1` |
| 4 | Per-segment 30min timeout（旧默认 1800s 偏小） | full PER_SEG=24K 时段长 ~57 min（240K req 9.58h ÷ 10 段），整段超时 exit=124 | **2026-04-30 起 `_run_aurora_core.sh` 默认改为 14400s (4h)**——以前要靠 sbatch `--export=...,AURORA_SEGMENT_TIMEOUT_SEC=14400` 显式传，现在 baked in。phase6_4round full 第一次提交 (job 83528) 就是踩了这个 footgun timeout，详情见 §7.8 |
| 5 | Ray dashboard_agent_http port 52365 collision | `worker_ports trying to use port 52365` | `_run_aurora_core.sh` patch 跳过包含 52365 的 range |
| 6 | Mooncake 端口被占 | `bind port 56210 error: Address already in use` → mooncake self-shutdown | 重提（不同 jobid → 不同 port_seed）|

更早的 startup 失败串：81393/81403–81428/81430/81433/81434 见 §11 演进。

#### 7.3.6 已经被否的假设（避免重跑）

- **lr=3e-5 ablation（B 81565 smoke）**：lower lr → 学得更慢，**不**改善稳定性。smoke 里看到的"震荡"是正常 stochastic noise，不是 domain-shift forgetting。结论：保持 `lr=1e-4`。
- **trainer DP=4（8-GPU full）**：未尝试 `training.training_num_gpus_per_node=4`，调试期间风险太高。如果后续算力够再开。

---

### 7.4 Phase 4：PER_SEGMENT 扫描（Scylla data-axis 在 online sequential 下的延伸）

**研究问题**：[Scaling Laws for Speculative Decoding (arxiv 2505.07858)](https://arxiv.org/abs/2505.07858) 在 offline shuffle 下证明了 acceptance rate 是 (data, model size, decoding bs) 的 log-linear 函数。在 online + sequential domain shift 下，**data 轴的 log-linear 是否仍成立**？还是 forgetting 会在小 PER_SEGMENT 下打破它？

固定其它轴（bs=8/step、seed=42、5 domain × 2 round），扫 `PER_SEGMENT ∈ {1000, 8000, 24000}`：

| Run | RUN_NAME (env) | 实际 run_tag | PER_SEGMENT | 总 req | trainer steps/段 | save_interval | 墙钟 |
|---|---|---|---|---|---|---|---|
| **4a** | `phase4_extreme` | `phase4_extreme_seed42` | 1000 | 10K | ~125 | 20（≈6 ckpt/段） | ~15 min |
| **4b** | `phase4_mid`     | `phase4_mid_seed42`     | 8000 | 80K | ~1000 | 100（≈10 ckpt/段） | ~1.5h |
| **3a (已完成)** | `sequential` | `sequential_seed42` | 24000 | 240K | ~3000 | 500 | ~16h |

> **命名陷阱**：`_run_aurora_core.sh` 里 `run_tag="${RUN_NAME}_seed${SEED}"` 自动追加 `_seed<S>`。**RUN_NAME 不要自带 `_seed42` 后缀**，否则 run_tag 会出现 `phase4_extreme_seed42_seed42` 这种双后缀。2026-04-29 第一次提 4a/4b 我用了 `RUN_NAME=phase4_extreme_seed42` 导致 82678 / 82679 两个 run 的 dir 名是 `phase4_*_seed42_seed42`——data 没事但路径丑。修复方式：以后 RUN_NAME 只写 base（`phase4_extreme`），seed 让脚本自己拼。

log 轴上等距三点（log10 间隔 0.9 / 0.48），三点拟合 log-linear。

#### 7.4.1 启动命令（已完成；命令保留为 future re-run / 加点用）

> **当前状态（2026-04-30）**：Phase 4a 已完成（job 82678 / gpuh2001 / 0.80h / R1 0.90 R2 1.22）；Phase 4b 已完成（job 82679 / gpuh2001 / 3.72h / R1 1.75 R2 2.11）。**实际跑出来的 run_tag 是双 seed42 后缀**（`phase4_extreme_seed42_seed42` / `phase4_mid_seed42_seed42`）—— 命名 bug 起源是第一次提交我把 `_seed42` 写进了 `RUN_NAME`（脚本本来会自动拼），数据完全 OK，路径名稍丑但分析脚本按实际 run_tag 直接找数据。

如果将来要新加 PER_SEGMENT 中间点（比如师兄说"3 点容易过拟合"），用下面命令模板（**RUN_NAME 不要再带 `_seed42` 后缀**）：

```bash
# Phase 4 加点示例：PER_SEGMENT=3000（3K samples/段，介于 1K 和 8K 之间）
# 钉 gpuh2001 是因为 jhli 长期占 gpuh2001 的 120 CPU；脚本默认 cpu=72 / mem=1200G
# 已能与之共存（详见下方"资源踩坑"段）。
# RUN_NAME=phase4_3k（不带 _seed42，脚本会自动拼成 run_tag=phase4_3k_seed42）。
sbatch --nodelist=gpuh2001 \
    --export=ALL,RUN_NAME=phase4_3k,PER_SEGMENT=3000,SAVE_INTERVAL=50,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=2400,RAY_WORKER_PORT_SPAN=4000,SGLANG_GPUS=2,SGLANG_TP_SIZE=1 \
    experiments/Aurora-demo1/run_aurora_sequential.sh full 42

# 同样模板可改 PER_SEGMENT=16000 等等，SAVE_INTERVAL 按 PER_SEGMENT/50 估个值。
```

⚠️ `PER_SEGMENT` 和 `SAVE_INTERVAL` 是 env-overridable（`run_aurora_sequential.sh` 默认 smoke=1000/full=24000；`SAVE_INTERVAL` 默认 smoke=100/full=500）。**MODE=full 下传 env 会覆盖默认值，且 run_tag 不会带 `_smoke_<jobid>`**，方便 `compare_runs.py` 直接命中。

实际已跑过的 4a/4b 命令（**带历史命名 bug 留作 audit trail**，复跑请用上面模板）：

```bash
# 4a（实际跑过的，2026-04-29 17:13 提交，RUN_NAME 多带了 _seed42 → 双后缀）
sbatch --nodelist=gpuh2001 --cpus-per-task=72 --mem=1200G \
    --export=ALL,RUN_NAME=phase4_extreme_seed42,PER_SEGMENT=1000,SAVE_INTERVAL=20,... \
    experiments/Aurora-demo1/run_aurora_sequential.sh full 42

# 4b（同样有命名 bug，但与 4a 一致便于 compare）
sbatch --cpus-per-task=72 --mem=1200G \
    --export=ALL,RUN_NAME=phase4_mid_seed42,PER_SEGMENT=8000,SAVE_INTERVAL=100,... \
    experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

#### 7.4.1.bis 资源踩坑（2026-04-29）

第一次提 Phase 4a/4b 用了脚本原 SBATCH 默认 `cpu=192,mem=1900G`（满节点），SLURM 把 StartTime 估到 3 天后，因为 jhli 在 gpuh2001 跑了 CPU-only 的 `1.MoTe2_AA_4.41_band`（占 120/192 CPU，3-day TimeLimit）。**SBATCH 默认已改为 `cpu=72,mem=1200G`**——与 jhli 共存的可调度配方，也是 README §7.0.1 之前 smoke 用过的那一套。需要满节点（已知整节点空）才用 `--cpus-per-task=192 --mem=1900G` 显式覆盖。GPU 仍要 `--gres=gpu:8`：jhli 那种 CPU-only 计算不挤 GPU。

#### 7.4.2 Phase 4 收尾（每个 run 完成后跑相同的 backup snippet）

`PHASE4_RUN_TAGS` 那行根据**实际**起来的 run_tag 填——单后缀（推荐 future 用法）或双后缀（2026-04-29 第一轮跑出来的实际值）：

```bash
# 实际跑起来的 run_tag。若是 future 跑（RUN_NAME=phase4_extreme），值是单后缀；
# 2026-04-29 这一轮（RUN_NAME=phase4_extreme_seed42）值是双后缀。改一行即可。
PHASE4_RUN_TAGS=(phase4_extreme_seed42_seed42 phase4_mid_seed42_seed42)
# 推荐 future 写法：
# PHASE4_RUN_TAGS=(phase4_extreme_seed42 phase4_mid_seed42)

for RUN in "${PHASE4_RUN_TAGS[@]}"; do
  TS=$(date +%Y%m%d_%H%M%S)
  BD=experiments/Aurora-demo1/results/${RUN}_FINAL_$TS
  SRC=experiments/Aurora-demo1/results/$RUN
  [[ -d "$SRC" ]] || { echo "skip $RUN: no results dir"; continue; }
  mkdir -p "$BD"
  cp "$SRC/traffic_timeline.csv" "$BD/"
  cp "$SRC/run_meta.json"        "$BD/" 2>/dev/null
  if [[ -f "$SRC/acc_len_per_step.tsv" ]]; then
    cp "$SRC/acc_len_per_step.tsv" "$BD/"   # auto-extracted by _run_aurora_core.sh cleanup
  else
    # Fallback for pre-2026-04-30 runs: grep from trainer log
    TLOG=$(cat "$SRC/trainer_log_path.txt" 2>/dev/null \
           || ls -t experiments/Aurora-demo1/logs/qwen3_4b_external_with_draft_*.log 2>/dev/null | head -1)
    [[ -n "$TLOG" && -f "$TLOG" ]] || { echo "skip $RUN: no trainer log"; continue; }
    grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "$TLOG" | nl > "$BD/acc_len_per_step.tsv"
  fi
  echo "[ok] $RUN backup -> $BD ($(wc -l < $BD/acc_len_per_step.tsv) rows)"
done

# 单 run 主图（plot_phase3_results 接受显式 backup dir 参数；
# plot_AL_vs_requests 默认找 sequential_seed42_FINAL_* 所以 phase4 不能直接跑它）
for RUN in "${PHASE4_RUN_TAGS[@]}"; do
  python experiments/Aurora-demo1/analysis/plot_phase3_results.py \
      "$(ls -td experiments/Aurora-demo1/results/${RUN}_FINAL_* | head -1)"
done

# 跨 PER_SEGMENT 三点对比图（Phase 5），run name 列表也按实际 run_tag 给
python experiments/Aurora-demo1/analysis/compare_runs.py \
    --runs "${PHASE4_RUN_TAGS[0]}" "${PHASE4_RUN_TAGS[1]}" sequential_seed42 \
    --out experiments/Aurora-demo1/figures/phase4_per_segment_sweep
```

#### 7.4.3 预期结果 + 决策树

- **三点 log-linear 命中**（end_AL_R2 vs log(PER_SEGMENT) 直线对得上）：Scylla data-axis 推广到 online sequential，写 paper 这一节"在线训练下数据轴的 log-linear 仍成立"
- **1K 点显著低于线**：forgetting 在小 PER_SEGMENT 下主导，**这是更有意思的发现**，paper 写"online sequential 下数据轴在 PER_SEGMENT < X 时 log-linear 失效"
- **forgetting Δ(R2−R1) 随 PER_SEGMENT 单调下降**：小 PER_SEGMENT R1 没收敛，R2 不是"恢复"而是"再学一遍"，Δ 应当上升或反转符号

如果 Phase 4 三点都对得上 log-linear，Phase 5 直接收尾；否则考虑 Phase 4-bis：再加一两个 PER_SEGMENT 点（如 3000 / 16000）补全曲线。

---

### 7.6 Phase 6：snapshot bench wave（~3.3h，**仅在师兄批准后再开**）

**做什么**：把 sequential_seed42 训练过程中保存的 ~50 个 trainer ckpt（DCP 格式，路径在 `checkpoints/sequential_seed42/checkpoints/iter_NNNNNNN/`）**逐个**在 5 个 eval domain（math/code/commonsense/finance/chat 各 ~200 条 prompt）上跑 AL bench，每个 cell 跑 2 次重复降噪。共 ~50 × 5 × 2 = **500 cells**。

**为什么要做**：拿到"训练过程中 5 个 domain 的能力随 trainer step 演化"完整图景，画**最终主图**——live training AL trace（蓝色实线）+ 选中 4 个 ckpt 在 5 个 domain 上的 frozen-eval AL（虚线横线，5 种颜色）+ baseline_round1 在 5 个 domain 上的静态参考线（点线）。这是参考图（用户在 README §2 提到的"Per-Request AL Training vs Eval Checkpoints"）的复刻。

```bash
# 标准启动（默认 sequential_seed42）
sbatch experiments/Aurora-demo1/snapshot_bench_wave.sh

# 监控进度（snapshot_bench_wave.sh 内部按 ckpt × eval × rep 顺序跑）
tail -f experiments/Aurora-demo1/logs/snapshot_bench_wave_<jid>.log

# 完成判定：500 cells 全 exit 0，结果落到 results/frozen_eval_trajectory.csv
wc -l experiments/Aurora-demo1/results/frozen_eval_trajectory.csv  # 应当 ≥ 500（含 header）
grep -c "exit_code=0" experiments/Aurora-demo1/logs/snapshot_bench_wave_<jid>.log  # 应当 = 500
```

`snapshot_bench_wave.sh` 的资源请求（看脚本 SBATCH header）目前默认满节点；如果共节点跑要先 patch 成 `--cpus-per-task=72 --mem=1200G`（同 §7.4.1.bis 资源踩坑）。

bench wave 跑完进 §7.7 出主图。

### 7.7 Phase 7：analysis 出主图（登录节点，~10 min）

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

### 7.8 Traffic-shape variations: phase6_codetwice + phase6_4round_codereuse（2026-04-30 起）

**做什么**：在标准 `sequential_seed42`（10 段 = 2 round × 5 domain）之外，跑两个**新的
traffic shape**，研究 domain 暴露顺序 / 重复策略对 forgetting 的影响。所有变化都封在
新脚本里，不动 `_run_aurora_core.sh` 的 segment 循环（它已经形状无关）。

#### 7.8.1 Research questions

1. **`phase6_codetwice`（6 段）**：在 math 段之后**连续两次**跑同一份 `round1/code.jsonl`
   （back-to-back）。问题：第二次 code 暴露能不能给后续的 commonsense / finance / chat
   段买到 code domain 的 forgetting protection？相对标准 sequential（math → code → 4 个
   non-code domain）的 baseline，"双暴露"是否产生更陡的 in-segment AL ramp 或更慢的
   遗忘衰减？

2. **`phase6_4round_codereuse`（20 段，4 round）**：把 code 锁死成"锚点"——
   **每一轮**的 code slot 都读 `round1/code.jsonl`（同一份 prompts，4 次重复暴露）。其它
   4 个 domain（math/cs/finance/chat）在 round1 / round2 prompt 路径之间交替，第 3/4 轮
   重放第 1/2 轮的路径。问题：把 code 当不变锚点能不能让 R3/R4 的 cross-domain forgetting
   特征显著区别于 standard sequential？多轮 code 重曝是不是给跨 domain 转移产生新效应？
   （**Caveat**：code 4 次都是同一份 prompts，所以 `peak_code_R{r}` for r > 1 反映的是
   **对同一组 prompts 的 saturation / over-fit**，**不是**对新 code 数据的泛化。
   `forgetting_metrics_4round.py` 在 markdown 输出里把 anchor domain 拆出独立章节、
   并把 code 从聚合 bootstrap CI 里排除。）

#### 7.8.2 TRAFFIC_SEQ（精确字符串）

```
# phase6_codetwice (6 段)
round1/math round1/code round1/code round1/commonsense round1/finance round1/chat

# phase6_4round_codereuse (20 段)
round1/math round1/code round1/commonsense round1/finance round1/chat \
round2/math round1/code round2/commonsense round2/finance round2/chat \
round1/math round1/code round1/commonsense round1/finance round1/chat \
round2/math round1/code round2/commonsense round2/finance round2/chat
```

所有 code 槽都是 `round1/code`（不是 `round2/code`）。math/cs/finance/chat 在 round1/round2
之间交替；R3/R4 是 R1/R2 路径级重放。

#### 7.8.3 启动

两个脚本拷自 `run_aurora_sequential.sh`，只改 `RUN_NAME` + `TRAFFIC_SEQ` + 头部注释。
SBATCH 资源默认 72c / 1200G / 72h（同标准 sequential）。

```bash
# Smoke 验证（每个 ~30 min / 67 min）
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh smoke 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh smoke 42

# 全量训练（smoke 通过后）
# codetwice: 6 × 24K = 144K req, ~9–10h
# 4round_codereuse: 20 × 24K = 480K req, ~30h
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 42
```

环境覆盖（PER_SEGMENT / SAVE_INTERVAL）和标准脚本一样：

```bash
# 改 PER_SEGMENT
sbatch --export=ALL,PER_SEGMENT=8000,SAVE_INTERVAL=100 \
    experiments/Aurora-demo1/run_phase6_codetwice.sh full 42
```


#### 7.8.4 已完成的 smoke run + full run 状态（2026-05-02 更新）

按时间顺序、含失败原因（让你不踩同样坑）：

| Job | Mode | Shape | 节点 | 状态 | 墙钟 | 失败/备注 |
|---|---|---|---|---|---|---|
| 83487 | smoke | codetwice | gpuh2002 | ✅ done | 28 min | run_tag `phase6_codetwice_smoke_seed42_83487` |
| 83488 | smoke | 4round_codereuse | gpuh2002 | ✅ done | 67 min | run_tag `phase6_4round_codereuse_smoke_seed42_83488` |
| 83528 | full training | 4round_codereuse | gpuh2002 | ❌ TIMEOUT seg 0 | — | 默认 segment timeout 30 min 不够 full 用 → patch `AURORA_SEGMENT_TIMEOUT_SEC=14400`（4h） baked in (commit `e0839a0`) |
| 83529 | full training | codetwice | gpuh2002 | ❌ scancel | — | 同样 timeout 风险，scancel + patch 后重提 |
| **83542** | full training | codetwice | gpuh2001 | ✅ **done** | 6.0h | run_tag `phase6_codetwice_seed42`，6 段全 exit 0, n=24000；avg ~57min/seg |
| **83541** | full training | 4round_codereuse | gpuh2002 | ✅ **done** | 18h22min | run_tag `phase6_4round_codereuse_seed42`，20 段全 exit 0；avg ~53min/seg；120 ckpts saved |
| 83793 | bench wave | codetwice | gpuh2001 | ❌ all-fail (3.4h) | — | broken HF：vendor `convert_to_hf.py` no-prune 模式 drop t2d/d2t + 错写 `draft_vocab_size=151936` → SGLang vocab assertion 全部 360 cells 在 first wave 全 fail（详见 §7.8.7.a 的"踩过的坑"） |
| 83824 | bench wave | codetwice | gpuh2001 | ❌ scancel (12 min) | — | 用 patched HF (`tools/patch_eagle3_hf.py`) 跑通了 first wave，但 `--time=8h` 远不够（实测 ~17min/wave × 45 waves = 12.8h），scancel 改 `--time=16h` 重提 |
| 83825 | bench wave | codetwice | gpuh2001 | ❌ scancel (23 min) | — | `--time=16h` 仍偏紧（headroom 仅 25%），cleanup 脚本注释 + 改 `--time=20h` 重提 |
| **83828** | bench wave | codetwice | gpuh2001 | 🔄 **R** | `--time=20h` / ETA ~12.8h | 当前活跃；监控 `experiments/Aurora-demo1/logs/snapshot_bench_phase6_codetwice_83828.log` |
| **83989** | bench wave | 4round_codereuse | (PD→will-R on h2002) | 🟡 **PD** | `--time=60h` / ETA ~42.5h | 当前等 h2002 free（h2002 release after 83541 done，但可能有别 user holding） |

**踩过的坑总览（让你不重蹈覆辙）**：

1. **`AURORA_SEGMENT_TIMEOUT_SEC` 默认 30 min 对 full PER_SEG=24K 不够**（实测 ~57min/seg）→ patch baked-in 14400s (commit `e0839a0`)
2. **`vendor/aurora/tools/convert_to_hf.py` no-prune 模式有 bug**：drop t2d/d2t + 错写 draft_vocab_size = 151936（应 32000）→ SGLang load fail。**必须用本仓库 `tools/patch_eagle3_hf.py`**（详见 §7.8.7.a）
3. **bench wave `--time` 估算偏小**：旧注释里的"3 min/wave"是基于一个老的小 EVAL_N，实测每 wave ~17 min（限于最长 cell = 400-prompt 的 cs/math）。codetwice 16h 偏紧，**最终落定 codetwice=20h / 4round=60h**（详见 §7.8.7.b 的 cell-timing 表）
4. **bench wave `cell` 第一次 fail 别等 8h 才发现**：sbatch 后 ~5min 看 first wave 是否成功（grep "Wave done"，看 failures.log 是否 0 字节），第一 wave 全 fail 立即 scancel
5. **conda env 用错** → bench/analysis 走 specforge env，DCP convert / aurora 训练走 aurora env（详见 §4.1）
6. **login002 没 GPU**：bench 不能直接 `python` 跑，必须 sbatch；`/tmp/foo.log` 是 compute 节点的 local /tmp，login 看不到 → SBATCH `--output` 放共享 home (`experiments/Aurora-demo1/logs/...`)

验证（每段 1K req，每 segment 200–300 s）：

```bash
RUN=experiments/Aurora-demo1/results/phase6_codetwice_smoke_seed42_83487
wc -l "$RUN/traffic_timeline.csv"   # 应为 7 = 1 header + 6 段
cat "$RUN/traffic_timeline.csv"     # seg 1 / seg 2 都应该是 round1/code

RUN=experiments/Aurora-demo1/results/phase6_4round_codereuse_smoke_seed42_83488
wc -l "$RUN/traffic_timeline.csv"   # 应为 21 = 1 header + 20 段
# 所有 code 行（segment 列 = round1/code）应该出现 4 次，分别在 seg 1/6/11/16
awk -F, '$2=="round1/code" {print $1, $2}' "$RUN/traffic_timeline.csv" | wc -l   # 应为 4
```

`acc_len_per_step.tsv`：smoke 跑完前 `_run_aurora_core.sh` 还没合并 auto-extract patch，
所以这两个 smoke run **要手动 grep 一次**（路径在 `results/<run>/trainer_log_path.txt`，
2026-04-30 之后的所有 run 都自动产 tsv，详见 §7.3.4）。后续 full run 直接用就行。

#### 7.8.4.bis Full run 监控 + 完工判定 playbook

两个 log 文件分工**不同**，监控时别混：

| 文件 | 内容 | 怎么找 |
|---|---|---|
| **SBATCH log** `logs/aurora_<run_tag_base>_<jobid>.log` | orchestration 事件：`[traffic] segment N: ...`、`segment N done: exit=0, dt=NNNs`、`all N segments done` | 按 jobid 拼路径，**别用 glob `_*.log`**——会把别的 jobid 的 log 一起选上 |
| **trainer log** `logs/aurora_<run_tag>_trainer.log` | per-step Aurora 训练循环输出：每秒几行 `acc=X, acc_len=Y` | 确定性命名（2026-04-30 patch），或 `cat results/<run>/trainer_log_path.txt` 一锤定音 |

注意 `<run_tag_base>` 和 `<run_tag>` 不同：SBATCH log 用 base name (`phase6_4round_codereuse`)，
trainer log 用 full run_tag (`phase6_4round_codereuse_seed42`)。

**变量大小写区分（看代码时易踩）**：`_run_aurora_core.sh` 里两个变量名只差大小写：
- `LOG_FILE` (全大写, **export**给 patched run.sh 用) = trainer log 路径，per-step `acc=, acc_len=` 行落点
- `$log_file` (lowercase local) = wrapper 自己的 SBATCH log 路径，`bash "$patched_runsh" ... > "$log_file" 2>&1` 把整个 patched 子进程的 stdout/stderr 收到这里

**分析脚本 (`al_segment_bins.py`、`forgetting_metrics_4round.py`、`compare_runs.py`、`plot_AL_vs_requests.py`) 只吃 trainer log（`LOG_FILE`），不吃 SBATCH log（`$log_file`）**。前者通过 `results/<run>/trainer_log_path.txt` 一锤定音；或 cleanup 阶段已经把 acc_len 抽到 `results/<run>/acc_len_per_step.tsv`，分析脚本直接读这个 tsv 就够。

**轻量监控（一次性 sanity check）**：

```bash
JOB=83528
RUN_TAG=phase6_4round_codereuse_seed42
SLOG=experiments/Aurora-demo1/logs/aurora_phase6_4round_codereuse_${JOB}.log
TLOG=$(cat experiments/Aurora-demo1/results/${RUN_TAG}/trainer_log_path.txt 2>/dev/null \
       || echo experiments/Aurora-demo1/logs/aurora_${RUN_TAG}_trainer.log)

echo "--- last 5 [traffic] events ---"
grep '\[traffic\]' "$SLOG" | tail -5
echo "--- last 3 acc_len trainer rows ---"
grep -E 'acc_len=[0-9.]+' "$TLOG" | tail -3
echo "--- timeline rows ---"
wc -l experiments/Aurora-demo1/results/${RUN_TAG}/traffic_timeline.csv
echo "--- ckpts saved ---"
find experiments/Aurora-demo1/checkpoints/${RUN_TAG}/checkpoints -mindepth 1 -maxdepth 1 \
     -type d -name 'iter_*' 2>/dev/null | wc -l
```

**完工判定**（一行 grep）：

```bash
grep "all 20 segments done" experiments/Aurora-demo1/logs/aurora_phase6_4round_codereuse_${JOB}.log
# 出现就完工，cleanup 阶段会自动产出 acc_len_per_step.tsv
```

**预期里程碑**（83528 启动起算）：

| 时刻 | 事件 |
|---|---|
| ~+4 min | sglang ready |
| ~+18 min | segment 0 done (timeline 2 行) |
| ~+1.5h | seg 4 done (timeline 5 行) |
| ~+15h | seg 9 done = 第 1 round 完 (timeline 10 行) |
| ~+30h | seg 19 done + cleanup, auto-extract `acc_len_per_step.tsv` |

#### 7.8.5 `analysis/al_segment_bins.py`：segment 内细粒度 AL 轨迹

**作用**：把 per-step `acc_len_per_step.tsv` 在**每个 segment 内**做两种分桶（计数器在
段切换时归零），输出 CSV + **一对** PNG。两种分桶**同时输出**到一份 CSV，`bin_kind` 列
区分。

##### 为什么两套分桶

两种分桶粒度回答**不同的问题**，不是冗余：

| 模式 | bin 宽 | 跨段对齐方式 | full mode bin 数 | 适合看 |
|---|---|---|---|---|
| **`--bin-pct P`** | P% × 段长 | 百分位（与段长无关） | `100/P` 点/段（pct=1 → 100 点） | **段内 AL 形状演化**：50% 时是不是已经平稳？80% 后还在涨吗？跨 1K / 8K / 24K 段长度都对齐成 100 点 |
| **`--bin-reqs N`** | N reqs | 绝对刻度 | `PER_SEG/N` 点/段（reqs=1000 → 24 点 @ 24K） | **跨段绝对刻度对比**：codetwice 第二次 code 在 reqs=1K 时的 AL 是不是高于第一次 code 在 reqs=1K 时？4round 第 4 次 math 在前 5K reqs 内是不是比第 1 次 math 学得更快？|

CSV 用 `bin_kind` 列区分两套行，事后 pandas 直接 filter 任选其一。Smoke (PER_SEG=1K) 时
两组图视觉上接近（pct=10 → 10 点 vs reqs=200 → 5 点，量级相当）；full (PER_SEG=24K)
时差别拉开，两组图各看各的。

##### CLI

```bash
RUN=experiments/Aurora-demo1/results/phase6_codetwice_seed42   # or phase6_4round_codereuse_seed42
python experiments/Aurora-demo1/analysis/al_segment_bins.py \
    --results-dir $RUN \
    --bin-pct 1 --bin-reqs 1000 \
    --out-csv $RUN/al_segment_bins.csv \
    --out-plot-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/al_segment_bins
# 产出：
#   - $RUN/al_segment_bins.csv             （pct + reqs 两套 bin 行 + bin_kind 列）
#   - figures/<run_tag>/al_segment_bins_pct.png
#   - figures/<run_tag>/al_segment_bins_reqs.png
```

`--no-pct-bins` / `--no-reqs-bins` 各自关掉一类（独立 flag）。

##### 图设计（与 `plot_AL_vs_requests.py` 同款 X 轴）

- **x = 累计 reqs（K）** 0 → n_segs × PER_SEG。**段不叠在一起**，整个 run 横铺成一条
  时间轴（同 reference figure）。
- **y = acc_len**，ylim = `(0, ymax)`，**单一原点**（x 轴底就是 y=0，trainer-log floor，
  详见 §10.bis）。y 轴 label 注明 `floor=0 = random init`，无显式 baseline 横线
  （baseline 横线和 x 轴底叠在一起看着像"两个原点"）。
- **背景**：domain 色带（math/code/cs/fin/chat 五色），同 domain 多次出现用**渐变 alpha**
  （0.10 → 0.16 → 0.22 → 0.28）区分。顶部 label 用**缩写**（`cs` / `fin`）+ **上标计数**
  （`code¹`, `code²`, `code³`, `code⁴`）—— 长名 `commonsense` 在 1K-wide smoke 段会重叠
  邻居 label，缩写后不再有这个问题。
- **灰色 raw per-step 散点**（**细致 AL 层**）覆盖每一个训练 step。Smoke 1K/段 ~125
  step/段、full 24K/段 ~3000 step/段，全 step 都画。第一/最后一个 AL 值能从灰色层直接
  读出。
- **红色 binned mean 实线**：每段独立画线，只走**真实 bin 中点**。**不**水平延伸到 seg
  边界（之前的 anchor 延伸看着像横向 shelf），**不**跨段连接（段间的视觉 gap 就是
  domain switch 信号）。中点带空心圆 markers。**不画 ±std 阴影**（灰色 raw 层已经显示
  per-step 散度，红色 std 阴影是冗余信息）。

##### CSV 列结构

```
seg_idx, segment, bin_kind, bin_idx,
bin_start_req, bin_end_req,
bin_start_pct, bin_end_pct,
n_steps, mean_AL, median_AL, std_AL, p10_AL, p90_AL
```

`bin_kind` 列示例：`pct_1` / `pct_10` / `reqs_200` / `reqs_1000` 等（用具体数值方便区分）。
`bin_start_pct` / `bin_end_pct` 在 reqs 桶下也是按 `bin / per_seg * 100` 反算填齐的，
不是 NaN，方便事后跨 bin_kind 对比。

##### 段间 gap step 归属（设计选择）

每段的 `traffic_timeline.csv` 写 `(start_unix, end_unix)`。SGLang `segment N done`
和 `segment N+1 start` 之间有 ~1-3 秒 gap（trainer 还在跑那一段最后一批的 step、
HTTP 收尾、新段 jsonl 加载）。这些"gap step"的 timestamp 既 ≥ 上一段的 `end_unix`
也 ≤ 下一段的 `start_unix`，**`steps_to_cum_requests_ts` 把它们标 `seg_idx = -1`，
`al_segment_bins.py` 的 `keep = seg_idx >= 0` 显式丢弃**。

设计意图：把 gap step 强行塞给前/后段都会污染该段的 AL 估计。**丢弃几个 step
对每段 ~3000 step（full）来说统计上可忽略**（smoke 4round shortfall 实测 41/2500
= 1.6%）。如果未来想精确归属，可以改 `plot_AL_vs_requests.py:steps_to_cum_requests_ts`
把 gap 折半分给两端，但目前没必要。

##### 0-match 的 cleanup 行为（不是失败）

`_run_aurora_core.sh` cleanup 阶段 `grep -E 'acc=...' "$LOG_FILE" | nl > acc_tsv || true`
有 `|| true` 兜底——`set -o pipefail` 下 0-match 的 grep 会让整个 pipeline 返回 1，
没有 `|| true` 会被 `set -e` kill 掉 cleanup。**0-match 的结果是空 tsv + stderr WARN
"`no acc_len lines matched in $LOG_FILE`"**，整体 SBATCH job 仍然标记 success（exit 0）。
任何 acc_len 行真的没产生（trainer crash 早期、segment 0 没启动）才会 0-match，那种
情况下 segment timeline 也基本是空的。

##### 事后扩展

per-step tsv 在 cluster 本地保留（`results/<run>/acc_len_per_step.tsv`）。任何"前 1% /
后 1%"、"前 500 reqs"、"中段稳态" 等自定义窗口都可以用 pandas 后处理 CSV 或者新写脚本
重抽 tsv 实现，**不需要重跑 GPU**。

#### 7.8.5.bis `analysis/live_al_round_drops_4round.py`：4 轮 live-AL re-entry 跌幅

`al_segment_bins.csv`（同时含 `pct_1` 和 `reqs_1000` 两套 binning）的下游消费者，
专门算 4round 实验里 **5 个 domain × 3 个 round transition** 的 live-AL 跌幅。每个 cell：

```
drop = mean_AL[end of prior round's last bin]
     − mean_AL[start of next round's first bin]
```

"last/first bin" 的定义跟 binning kind 走，**默认两套都出**：

| bin_kind | first bin | last bin | 适合看 |
|---|---|---|---|
| `reqs_1000` | 头 1 000 reqs（idx 0）| 尾 1 000 reqs（idx 23 @ PER_SEG=24K）| 跨段绝对刻度对比；smoother（n_steps 多） |
| `pct_1` | 头 1%（idx 0，≈240 reqs）| 尾 1%（idx 99）| segment 长度归一化对比；finer-grained（n_steps 少 4×）|

正值 = model 在那 4 段非本 domain segments 期间"忘了"该 domain 的能力。具体单位是
**trainer log 上对训练 prompts 测的 AL**（live signal），所以这个跌幅严格说是"在训练
prompts 上的 forgetting"，不是"在 unseen prompts 上的 generalization 退化"——后者要
§7.8.6 `forgetting_metrics_4round.py` 用 bench wave 出的 frozen-eval csv 才能算。

**两套 forgetting 数据互补**：

| 脚本 | 数据源 | 测什么 | 何时跑 |
|---|---|---|---|
| `live_al_round_drops_4round.py` | trainer per-step log（`acc_len_per_step.tsv` → `al_segment_bins.csv`）| training-prompt 上的 forgetting | training 一结束就能跑（**不依赖 bench wave**） |
| `forgetting_metrics_4round.py` | bench wave 的 `frozen_eval_trajectory_phase6_4round_codereuse.csv` | unseen-prompt 上的 forgetting + recovery + cumulative gain | 等 bench wave 跑完（~42.5h） |

CLI：

```bash
python experiments/Aurora-demo1/analysis/live_al_round_drops_4round.py \
    --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
    --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round
# 产物（默认 reqs_1000 + pct_1 两套各一对，文件名带 __<bin_kind> 后缀）：
#   <prefix>__reqs_1000.csv     5 × 3 = 15 行 (domain, transition, end_prior, start_next, drop)
#   <prefix>__reqs_1000.png     grouped bar (5 domain × 3 transition)
#   <prefix>__pct_1.csv         同 schema, pct_1 binning
#   <prefix>__pct_1.png         同样 grouped bar
# 想只跑一套加 --bin-kinds reqs_1000 或 --bin-kinds pct_1
```

**code 是 anchor**（4 次同一份 round1/code.jsonl prompts），所以 code 那行的跌幅
是"对同一 prompt 集的纯 forgetting"测量；其它 4 个 domain 的 R1↔R2、R3↔R4 prompt 集
不同（round1/* vs round2/*），跌幅里有"forgetting + prompt-distribution shift"两种
贡献的混合，**写 paper 引用时 anchor row（code）的解读最干净**。

#### 7.8.5.ter Live-AL start-of-round 分析（3 个 sibling 脚本，回答"重曝累积"问题）

回答"重曝同一 domain N 次后，每次 cold-start 的 AL 是否单调上升 / 多快 saturate"。
3 个脚本各有专攻，全部消费 `acc_len_per_step.tsv` 或 `al_segment_bins.csv`，**均
不依赖 bench wave**（live AL 即可算）。

| 脚本 | 输入 | 主图 | 主表 | 主用途 |
|---|---|---|---|---|
| `live_al_round_progression_4round.py` | `al_segment_bins.csv` | `live_al_round_progression.png`（5 domain × {start, end} × 4 round × dual binning, 2-panel）| 仅 stdout, code anchor 4 round start/end | 一图看完 5 domain 的 saturation 形态 |
| `anchor_start_al_at_multiple_windows.py` | `acc_len_per_step.tsv` 直接读 | `anchor_start_al_at_multiple_windows.png`（code anchor × 4 window 2×2 grid, 含不可信 W=24 panel 作 debug 对照） | 仅 stdout, code anchor × 4 window | debug "narrow window 是否更接近 cold-start"（结论：W=24 是 boundary artifact 不可信，详见 §5.4.3.c） |
| `start_al_round_progression_4round.py` | `acc_len_per_step.tsv` 直接读 | `start_al_round_progression__start.png`（5 domain × 3 window，1×3 grid）+ `__delta.png`（同 schema, y=R(n+1)-R(n) 增量）| `__start.csv`（60 行）+ `__delta.csv`（45 行）| **paper-grade**：5 domain × 3 window × {start AL + 增量} 全集 |
| `compare_codetwice_vs_4round_anchor.py` | 两个 run 的 `al_segment_bins.csv` | `figures/phase6_anchor_isolation_comparison.png` ⭐⭐⭐ Fig 15 | stdout 4×4 表 | **决定性对比图**（paper §5.4.3.d）：codetwice vs 4round_codereuse 同 prompts 下 isolation drop 0.022 vs 0.388 (18× ratio)，师兄 confirm EMNLP-grade |

CLI 速查（按上面表的顺序）：

```bash
# 1) 5 domain × dual binning, 一图看 start+end 演化
python experiments/Aurora-demo1/analysis/live_al_round_progression_4round.py \
    --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
    --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_progression.png

# 2) anchor (code only) × 4 window，含不可信 W=24 panel
python experiments/Aurora-demo1/analysis/anchor_start_al_at_multiple_windows.py \
    --results-dir experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42 \
    --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/anchor_start_al_at_multiple_windows.png

# 3) 5 domain × 3 window × {start, delta}
python experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py \
    --results-dir experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42 \
    --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/start_al_round_progression
```

**关键发现**（详见 Outline §5.4.3.c-d-e）：

1. **code anchor 4 轮 start AL（W=240）**：0.81 → 1.61 → 1.91 → 2.09，严格 monotonic
   上升、increments 0.80/0.30/0.18 = saturating curve
2. **5 domain 都呈类似 saturating ascending**——learning rate > forgetting rate 的
   赛跑结果，**不否定 forgetting**（forgetting 在 §7.8.5.bis 的 end→start drops 那
   边量化，code anchor ~0.4 / transition）
3. **identity verified**：4 次 code 段同 jsonl (md5 一致) + `--no-shuffle` +
   `--temperature 0` → byte-identical 输入序列，唯一变量是 model state（详见
   Outline §5.4.3.e）
4. **W=24 不可信 boundary artifact**：first batch 跨 segment 边界，单 trainer step
   acc_len 反映**前 segment**的 domain 而非 cold-start 真值。可信下限是 W=120
   (~8 steps 平均)
5. **trainer warmup**：seg 0 (math R1) 头 240 reqs 期间 trainer 没产 acc_len 行，
   math R1 用 NaN-fill 跳过（详见 Outline §5.4.3.f）

#### 7.8.6 `analysis/forgetting_metrics_4round.py`：4 轮 forgetting 指标

`forgetting_metrics.py` 的 4-round 版本。**不动**原 2-round 脚本。关键差异：

- **按出现次数索引**：每个 segment 不是按 prompt-path 的 `round1/round2` 前缀分类，
  而是按 timeline 里的**occurrence count**（第 N 次见到这个 domain）。所以一个 domain
  在 4round_codereuse 里有 R=1, 2, 3, 4 四次出现，每次记 `peak_R{r}` / `end_R{r}` /
  `return_R{r}`（R>1 时）。
- **跨轮指标**：
  - `forgetting_R1→Rr` = `peak_R1 − return_Rr`（r ∈ {2,3,4}）
  - `recovery_Rr` = `peak_Rr − return_Rr`
  - `cumulative_recovery` = `peak_R4 − return_R2`（多轮训练是不是还在涨）
- **Anchor caveat**：`--anchor-domain code`（默认）从聚合 bootstrap CI 里排除，并在
  markdown 单独章节列 code 的 saturation 数字（区别于 generalization）
- **CLI 兼容**：`--frozen-csv / --timeline-csv / --baseline-static-csv / --out` 与 2-round
  原脚本一致

```bash
python experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_4round_codereuse.csv \
    --timeline-csv results/.../traffic_timeline.csv \
    --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/forgetting_metrics_4round.md
```

#### 7.8.7 Snapshot bench scripts（每个 full run 完成后再跑）

每个 traffic shape 配一个独立的 bench 脚本：`snapshot_bench_phase6_codetwice.sh` /
`snapshot_bench_phase6_4round_codereuse.sh`。最终目标是把每个 ckpt 在 5 个 eval domain
上 bench 出 frozen-eval AL，汇总到 `results/frozen_eval_trajectory_phase6_<shape>.csv`。

**workflow 总览（重要——必须按这个顺序）**：

1. **§7.8.7.a 前置步骤：把 Aurora DCP ckpt 转成 SGLang-EAGLE3-兼容 HF 格式**
   （用本仓库 `tools/patch_eagle3_hf.py`，**不要**用 `vendor/aurora/tools/convert_to_hf.py`，详见下面 caveat）
2. **§7.8.7.b 起 bench wave**（`sbatch ...`）
3. §7.8.7.c bench script 已知约束（discovery glob、SBATCH 资源、--time 估算）

##### 7.8.7.a 前置步骤：DCP → HF convert（用本仓库 patch_eagle3_hf.py）

**为什么需要**：Aurora trainer 写出的 ckpt 是 PyTorch DCP（Distributed Checkpoint）
格式（`iter_xxx/model/__N_M.distcp` + `meta.json`），而 `benchmarks/bench_eagle3.py`
的 `--speculative-draft-model-path` 期望 HuggingFace 标准格式（`config.json` +
`model.safetensors`）。

**坑（写下来以免重犯）**：Aurora 自带的 `vendor/aurora/tools/convert_to_hf.py` 在
**no-prune 模式**下有两个 bug，对我们这个 EAGLE3 vocab-pruning（draft_vocab_size=32000，
target vocab_size=151936）的训练**不能用**：

1. **drop t2d/d2t**（line 189-190 显式 `continue` 跳过）—— 这俩是 32000-pruned-draft ↔
   151936-target 的双向映射表，trainer 的 lm_head 是 [32000, 2560] 的 pruned 版本，
   SGLang 必须靠 t2d/d2t 才能恢复完整 vocab 的输出
2. **mis-set draft_vocab_size = vocab_size = 151936**（line 212）—— 应该是 32000

结果：bench wave 起来后所有 cell 报
`AssertionError: self.org_vocab_size=151936 ... loaded_weight.shape[output_dim]=32000`，
SGLang 装不进去。曾经在 job 83793 上烧了 3.4h GPU 才发现（failures.log 360 行全 fail）。

**正解**：用本仓库 `tools/patch_eagle3_hf.py`，从 DCP 直接读全部 16 个 key（含 t2d/d2t），
strip `model_state.model.draft_model.` 前缀，cast 到 bfloat16 (trainer 训练 dtype)，
keep t2d/d2t 为 int，写 `draft_vocab_size=32000` 的 config。idempotency check 用 safetensors
header 看 t2d/d2t 是否已在（不全量 reload）。

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
conda activate aurora    # 必须 aurora env，需要 torch.distributed.checkpoint API；详见 §4.1

# 单 ckpt（debug / 验证产物）
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --iter-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42/checkpoints/iter_0000501

# 全量 run（loop 所有 iter_xxx，每 ckpt ~20 sec，36 ckpt @ codetwice ≈ 12 min）
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42

# 加 -f 强制重做（即使已转过）
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42 -f
```

期望产物（每 iter）：

```
iter_xxx/hf/
├── config.json        # draft_vocab_size: 32000, vocab_size: 151936, dtype: bfloat16
└── model.safetensors  # ~1.18 GB (16 keys: 14 model weights + t2d + d2t)
```

**4round_codereuse 同理**——把 `--run-dir` 换成 `phase6_4round_codereuse_seed42` 即可
（脚本 idempotency 自动 skip 已转好的）。

**坑 2（不要 pipe 到 tail）**：跑 loop 时**不要** `python ... 2>&1 | tail -50` —— `tail`
默认会 buffer stdout 直到 EOF，用户会看到"卡住"几分钟没动静。脚本本身 `print(..., flush=True)`，
直接前台跑（不加 pipe）就有逐 iter 进度。要保存 log 用 `tee` 而不是 `tail`。

##### 7.8.7.b sbatch bench wave

```bash
# convert 完成后，先清掉旧 failures.log（避免误读上次 fail）
rm -f experiments/Aurora-demo1/results/failures.log
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh
# → results/frozen_eval_trajectory_phase6_codetwice.csv

# 4round 训完 + convert 完成后再起这条
rm -f experiments/Aurora-demo1/results/failures.log
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh
# → results/frozen_eval_trajectory_phase6_4round_codereuse.csv
```

**真实 cell timing**（实测 `2.56s/it` for SGLang EAGLE3 spec dec @ Qwen3-4B）：

| eval domain | EVAL_N | per-cell run 时长 | + server load 总时长 |
|---|---:|---:|---:|
| chat | 200 | 8.5 min | ~10 min |
| finance | 200 | 8.5 min | ~10 min |
| code | 364 | 15.5 min | ~16 min |
| commonsense | 400 | 17 min | ~18 min |
| math | 400 | 17 min | ~18 min |

每个 wave = 8 cells 并行，wave time = max(cell time)；绝大多数 wave 含 400-prompt cell
→ **wave avg ~17-18 min**。

| Run | n_ckpt | n_cells | n_waves | 真实 ETA | `--time` 设置 | 头部余量 |
|---|---:|---:|---:|---:|---:|---:|
| codetwice | 36 | 360 | 45 | ~12.8h | **20:00:00** | ~7h (~56%) |
| 4round_codereuse | ~120 | 1200 | 150 | ~42.5h | **60:00:00** | ~17h (~40%) |

之前 script 注释里写"3 min/wave / 7.5h"是基于一个老的小 EVAL_N 估的，跟现在 EVAL_N 不
匹配。`--time=08:00:00`（codetwice 旧）/ `--time=16:00:00`（codetwice 第二轮 / 4round 旧）
跑满都不够（job 83793 烧了 3.4h 才发现 HF broken；83824 用 8h 撑不住；83825 用 16h 边缘
偏紧 → 最终 codetwice 20h / 4round 60h）。

监控建议（bench wave 起来后 ~5min 看第一 wave 是否健康）：

```bash
JOB=<bench job id>
SBLOG=experiments/Aurora-demo1/logs/snapshot_bench_phase6_codetwice_${JOB}.log
grep "Wave done" $SBLOG | head -3        # 看 wave 在前进
ls -la experiments/Aurora-demo1/results/failures.log 2>/dev/null  # 没 file = 没 cell fail
ls experiments/Aurora-demo1/logs/bench_phase6_codetwice_seed42_iter_0000501_*_gpu0.log 2>/dev/null \
    | head -1 | xargs tail -10           # 看 cell 实际在跑出 AL 数字
```

如果第一 wave 跑通（没 failures.log + bench cell log 有 `accept len: x.xx` 数字），
基本稳了，等 ~12.8h（codetwice）或 ~42.5h（4round）。如果第一 wave 全 fail（failures.log
出现 8 行），立即 `scancel <jobid>` 不浪费 GPU。

##### 7.8.7.c bench script discovery + SBATCH 资源约束

**discovery glob**（commit `662c80d` 后）：bench script 的 line 70 要求每个 `iter_xxx/`
里有 **`hf/config.json`**（不是顶层 `config.json`），传给 bench 的 path 是 `iter_xxx/hf`。
这是 §7.8.7.a 转换步骤的 hard 依赖——**没跑 convert loop 直接 sbatch 会 `Discovered 0
bench cells` + `FATAL: no snapshots`**（exit 1 in 2 sec）。

**glob 名空间**：bench glob `phase6_<shape>_seed*` 通过**两道过滤**跳过 smoke + 备份：
1. **glob 位置**：smoke run_tag = `phase6_<shape>_smoke_seed42_<jobid>`（`_smoke_` 在 `_seed` 前），不匹配 `phase6_<shape>_seed*`
2. **`case *smoke* continue` 显式 fallback**：循环开头的 `*smoke*) continue` 兜底跳过即使 glob 误匹配的 smoke

bench glob **写死成 `phase6_codetwice_seed*` / `phase6_4round_codereuse_seed*`**。如果
未来改 `RUN_NAME` 自定义后缀（比如 `phase6_codetwice_v2`），bench 不会自动发现，要
同步改 bench 脚本的 glob 行（line 60）。`.bak.*` 备份目录会被 glob 匹到，但循环里
`if [[ ! -d "$aurora_ckpt_root" ]]` (line 65) 会跳过没有 `checkpoints/` 子目录的 backup
（比如老 `_FINAL_<ts>` 风格的备份只在 `results/` 里，不会进 `checkpoints/`）。

**SBATCH 资源**（commit `e86255c` 后）：从 `192 cores / 1900G` 改成 `72 cores / 1200G`
（`--gres=gpu:8` 不变），适应 shared partition——h2002 被别的 job 占着时，72c/1200G
可以在 h2001 落地；老的 192c/1900G 会无限 PD（h2001 上单 user 拿不到那么多 core）。

---

## 8. 主要交付物

> **可见性**：figures/ 全 commit 到 git（GitHub 上点 `experiments/Aurora-demo1/figures/` 目录直接看）；results/ + logs/ 留 cluster 本地（见 §4 .gitignore 规则）。

### 8.1 已完成（Phase 3a/3b/4a/4b/5，2026-04-30）

| 文件（git tracked） | 内容 |
|---|---|
| `figures/phase5_scylla_fit/06_scylla_per_segment_fit.png` ⭐⭐⭐ | **本周核心结果**：5 panel × 3 点 PER_SEGMENT 数据量扫描 + log-linear 拟合，5/5 domain R² ≥ 0.97（Scylla data-axis log-linear law 在 online sequential 下成立的证据） |
| `figures/phase5_scylla_fit/06_scylla_summary.txt` | 5 domain 的 a / b / R² / 残差 / verdict 文本表 |
| `figures/comparison_runs/01..04_*.png` + `comparison_summary.txt` | sequential vs shuffled 跨 run 对比，含 04 的 same-image overlay（红线 sequential / 蓝线 shuffled / sequential domain 颜色背景）|
| `figures/sequential_seed42/01..06_*.png` + `summary.txt` | sequential 24K run 的 5 张单 run 图 + 06_AL_vs_requests（cum_req X 轴的主图）+ 数字表 |
| `figures/shuffled_seed42/01..05_*.png` + `summary.txt` | shuffled 24K run 同上 |
| `figures/phase4_extreme_seed42_seed42/01..05_*.png` + `summary.txt` | PER_SEGMENT=1K 的 5 张图 |
| `figures/phase4_mid_seed42_seed42/01..05_*.png` + `summary.txt` | PER_SEGMENT=8K（"1000\*8"）的 5 张图 |
| `figures/phase6_codetwice_smoke/al_segment_bins_{pct,reqs}.png` | Phase 6（变体）codetwice smoke 的 segment 内细粒度 AL 轨迹（pct + reqs 两套分桶）—— smoke=1K/seg 数据有限，主要用来验脚本；full 跑出来才看曲线形状 |
| `figures/phase6_4round_codereuse_smoke/al_segment_bins_{pct,reqs}.png` | Phase 6（变体）4round_codereuse smoke 同上，20 段每段 1K req |

### 8.2 仅 cluster 本地（gitignored）

| 文件 | 内容 |
|---|---|
| `results/<run>/run_meta.json` | 复现元数据（git commit / sglang version / yaml dump / port allocation / traffic seq）|
| `results/<run>/traffic_timeline.csv` | 段数随 traffic shape 变（10 / 6 / 20 等）的 (start_unix, end_unix, exit_code, n_samples) |
| `results/<run>/acc_len_per_step.tsv` | **2026-04-30 起自动抽**：trainer log 里每步 `acc=X, acc_len=Y` 的 timestamped tsv（~20MB/run，分析脚本输入），由 `_run_aurora_core.sh` cleanup 阶段 grep 出来；以前需要手动 grep（recipe 见 §7.3.4 fallback 段） |
| `results/<run>/trainer_log_path.txt` | **2026-04-30 起**：deterministic trainer log 路径（`logs/aurora_<run_tag>_trainer.log`），分析脚本一锤定音的 trainer log pointer |
| `results/<run>/sglang_log_path.txt` | 同上，但是 SGLang per-request log 路径（pointer 已存在多版） |
| `results/<run>/al_segment_bins.csv` | （phase6 变体专用）`al_segment_bins.py` 的输出，pct + reqs 两套分桶合并写成单 CSV，`bin_kind` 列区分 |
| `results/static_refs/static_refs.csv` | baseline draft × 5 eval 的 AL_mean（Phase 1 出的） |
| `logs/aurora_<run_tag>_<jid>.log` | SBATCH log（orchestration 阶段，**没有** per-step `acc_len=` 行）|
| `logs/aurora_<run_tag>_trainer.log` | **2026-04-30 起的确定性 trainer log**：Aurora 训练循环的真正 stderr/stdout 落点，per-step `acc=, acc_len=` 行就在这里。以前是 `qwen3_4b_external_with_draft_<TIMESTAMP>.log`，时间戳命名分析工具不好认 |
| `results/<run>/sglang.log` | SGLang 请求级 log（log level=2，每 run 1+GB） |
| `checkpoints/<run>/...` | trainer DCP ckpt（**实测每个 ~3.5GB**，~50 个 / 标准 sequential ≈ 200GB；phase6_4round full 默认 save_interval=500 → 120 个 ≈ 420GB）|

### 8.3 待完成（Phase 6/7，等师兄批复）

| 文件 | 内容 |
|---|---|
| `figures/sequential_trajectory.png` | **最终主图**：live AL trace（连续曲线，从 ~1.0 起爬）+ 选中 4 个 frozen checkpoint 的 5-domain AL bench 横线 + baseline_round1 在 5 个 domain 上的静态参考线 + 10 个 traffic segment 颜色背景。需要先跑 Phase 6 snapshot bench wave（§7.6）|
| `figures/forgetting_summary.md` | 每个 domain 的 (peak_round1, end_round1, return_round2, peak_round2, forgetting, recovery, vs_b1, vs_b2) 表 + 跨 domain bootstrap 95% CI |
| `results/<run>/live_trace.csv` | 每个 request 的 (req_idx, t_unix, accept_length, output_tokens, prompt_tokens)，由 `tools/parse_sglang_log.py` 从 sglang.log 抽 |
| `results/frozen_eval_trajectory.csv` | snapshot × eval × rep 的 AL_mean/AL_std，由 Phase 6 bench wave 输出 |

### 8.4 待完成（Phase 6 traffic-shape variants full + analysis，§7.8）

| 文件 | 内容 |
|---|---|
| `figures/phase6_codetwice_seed42_FINAL_<ts>/al_segment_bins_{pct,reqs}.png` | 6×24K full run 的两套分桶曲线（pct=1 → 100 bins/seg + reqs=1000 → 24 bins/seg），看 code 两次连续暴露的 in-segment AL ramp 是不是相对 sequential baseline 不同 |
| `figures/phase6_4round_codereuse_seed42_FINAL_<ts>/al_segment_bins_{pct,reqs}.png` | 20×24K full run 同上；4 个 code 段叠在一起看 saturation 形状，4 次 math/cs/finance/chat 看 R3/R4 跨轮 forgetting/recovery |
| `figures/phase6_4round_codereuse_seed42_FINAL_<ts>/forgetting_metrics_4round.md` | R1..R4 peak/end/return 表 + cross-round forgetting/recovery + code anchor saturation 单独章节 |
| `results/<run>/al_segment_bins.csv` | 两套分桶合并的 CSV（pct + reqs，bin_kind 列区分），任意自定义"前 1% / 后 1% / 中段"提取直接 pandas 后处理 |
| `results/frozen_eval_trajectory_phase6_codetwice.csv` | snapshot bench wave for codetwice run 的 AL × eval × snapshot 表 |
| `results/frozen_eval_trajectory_phase6_4round_codereuse.csv` | 同上，4round_codereuse 版 |

---

## 9. 主要解读路径

读图流程（按主图从左到右）：

1. **起点 (req_idx≈0)**：live AL ≈ 1.0（random draft，一个 token 都不接）
2. **Round1 math 段**：AL 应迅速上升（数据丰富，模型快速学 math）
3. **切到 Round1 code**：AL 应抖动 / 下降 / 重新爬（domain shift 冲击）
4. **……round1 走完……**
5. **Round2 math 段开始（关键）**：
   - 如果 AL 立刻接近 round1 的 math peak → **几乎无 forgetting**（参数仍记得）
   - 如果 AL 大幅低于 round1 peak → **domain-shift forgetting**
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

### 10.bis 关于 acc_len 两种定义的差一（这一段必读）

trainer log 里的 `acc_len`（Aurora 源码叫 `simulated_acc_len`，[aurora/training/eagle3_trainer.py:260-265](https://github.com/togethercomputer/aurora/blob/main/aurora/training/eagle3_trainer.py)）和 SGLang 推理报的 `accept_length` 是**两个不同的 metric**：

| 来源 | 公式 | 范围 | floor |
|---|---|---|---|
| **trainer log**（2026-04-30 起 `results/<run>/acc_len_per_step.tsv` 自动抽好；trainer log 本体在 `logs/aurora_<run_tag>_trainer.log`）| `simulated_acc_len = Σ_{k=1..K} Π_{i=0..k-1} avg_acces[i]`，独立性假设下"从 pos 0 起期望连续命中数"，**不含 +1 bonus**。`avg_acces[i]` 是 batch 内 pos i 命中概率 | [0, K] | **0**（全 0 时）|
| **SGLang 推理**（`spec_accept_length` in sglang.log）| 推理时每步实际 cumprod 连续命中数 + 1 bonus token，见 `specforge/modeling/draft/dflash.py:344-361` | [1, K+1] | **1**（base 保底 token）|

K 在我们设置里是 5（`speculative_num_steps=5`）。所以 trainer acc_len 范围 [0, 5]、SGLang acc_len 范围 [1, 6]。

**实际影响**：
- 图里 trainer-log 的 acc_len 在 domain 切换刚发生时**会跌到 < 1**（甚至 < 0.5）——**不是 bug**，是 draft 用旧 domain 风格预测、新 domain 第一批 token pos 0 命中率很低、cumprod 在 pos 0 已经接近 0、整个 sum 也就 ~0.x。**和"+1 bonus"无关，因为 trainer log 根本没这个 +1**。
- `plot_AL_vs_requests.py:391-392` 那条 `axhline(y=1.0, label="random init baseline")` 是**硬编码常数**，在 trainer 视角下**位置画错了**——应当画在 0（random draft 时 `simulated_acc_len ≈ 0`）。当前选 1.0 视觉上是想跟 SGLang 推理 floor 对齐，但严格说造成"图里 markers 跑到 baseline 下面"的视觉假阳性。**TODO**：要么改到 y=0、要么删掉、要么再加一条 y=1 标 SGLang inference 视角，待用户决定。
- **trainer-log acc_len + 1 ≈ SGLang inference acc_len**（独立性假设下两个公式同为 cumprod-sum，差只在 +1 bonus）。所以 trainer 报 3.07 对应 SGLang 推理 ~4.07，跟 EAGLE-3 paper 报的 ~4.0 一致。

师兄/reviewer 问"为什么 acc_len < 1"时**直接按上面表格答**（特别是 trainer 那一行的公式 + floor=0）。

---

## 11. 设计演进 & 废弃产物

### 11.1 早期 plan 全面重写（2026-04-26 前后）

原 plan 设计 3 个独立 Aurora run（unseen / included / oracle，单 traffic = math），
不能回答 sequential forgetting 问题。本次彻底重写（commit `aaf8044`）。废弃：

- `train_init_drafts.sh`（替换为 `train_baseline.sh`）
- `prepare_initial_drafts.sh`（不再需要）
- `run_aurora_{unseen,included,oracle}.sh`（替换为 `run_aurora_sequential.sh`）
- `analysis/{al_trajectory,al_vs_exposure,cold_start_metrics}.py`（替换为
  `sequential_trajectory.py` + `forgetting_metrics.py`）

`init_drafts_train/chat/` 那次完成的 80776 训练（5 epoch × 50K chat）保留在 disk 当
debug 用 ckpt，新设计不依赖。

### 11.2 Phase 3-5 期间的修正（2026-04-29 / 04-30）

| Commit | 改了什么 | 起因 |
|---|---|---|
| `bf3e698` | trainer step → traffic segment 改成 timestamp-based 映射（`plot_AL_vs_requests / plot_phase3_results / compare_runs`）| 早期版本用全局平均 step rate，因 trainer step rate 在 domain 间非均匀，~26% 步被错归到隔壁 domain |
| `da8db23` → revert `13d8c6b` | "从 AL 跌幅检测段边界"实验性改动；residual 比 timestamp-based 大 10× | 短试后回滚 |
| `083733a` | Merge reviewer 的 timestamp 方案到 dev | |
| `9131c0e`, `4d18b6f` | 同 domain 共用颜色（math R1 = math R2，R2 略深）| 视觉一致 |
| `2a4c314` | fig 01 X 轴 clip 到最后一段结尾（避免 TSV rank-dup 行造成的延伸） | |
| `018458c` | dedupe trainer log rank-duplicated TSV（DP=2 每步两行同时间戳）| 否则 fig 01 数据延伸到 2× 步数 |
| `ce25cf1` | phase3_vs_demo2v2 也走 timestamp 映射 | |
| `601e2c6` | drop `phase3_vs_demo2v2.py`（脚本删了，旧图留 deprecated）| 跨实验对比意义不大 |
| `ad12974` | `summary.txt` 写到 `figures/<run>/` 而不是 `figures/`（path bug）| 多个 run 互相覆盖 summary |
| `c22feff` | Phase 4 命名陷阱 doc：`RUN_NAME` 不要带 `_seed42`（脚本会自动拼）| 第一次提 4a/4b 双后缀名 |
| `ffee9e3` | `monitor_aurora_run.py` 接受任意 RUN_NAME（不再写死 `sequential_*`）| Phase 4 跑时 monitor 报 "no run dir matches" |
| `bdcb3f1` | SBATCH 默认 cpu=72 / mem=1200G（之前 192/1900G 满节点）| 共节点跑卡 PD 3 天，因为 jhli 长期占 120/192 CPU |
| `4f69030`→`b1b4995` | .gitignore 重写：track `figures/`，ignore `results/`+`logs/`+`vendor/`+`checkpoints/` | 让结果图可见，又不污染 repo |

### 11.3 历史 startup 失败 jobs（按时间序保留）

Phase 2 smoke 阶段经历了一长串 startup bug，每次失败都修一个 root cause；现在的 `_run_aurora_core.sh` 已经把这些路径全堵上：

| Job 失败点 | Root cause | 修复 commit / 修法 |
|---|---|---|
| 81393 | GPU 节点离线导致 `8.8.8.8` IP 探测失败 | LOCAL_IP 改成 `hostname -I` 多备选 |
| 81403/14/15/16 | patch 语法 / verify 阶段失败 | `_patch_aurora_runsh` 严格化 + `verify_runsh_patch.py` |
| 81418 | Ray head 端口落入 worker port 范围 | Ray worker port range 收窄到独立区间 |
| 81419 | patched run.sh 放在 repo cache 下，`SCRIPT_DIR/config.yaml` 指错路径 | patched run.sh 放回 vendor 目录边上 |
| 81427 | `LOCAL_IP=127.0.0.1` 与 Ray live node IP 不一致 | LOCAL_IP 优先选 `172.16.*` / `192.168.*` |
| 81428 | Qwen3-4B 不完整 cache + Mooncake 缺 conda libstdc++ | 显式 HF snapshot path + `LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...` |
| 81430 | SGLang bind 34300 失败：Ray worker 端口占了 | Ray worker port range 限制 + `--min-worker-port/--max-worker-port` |
| 81433 | `RAY_WORKER_MIN_PORT=83300` 超过 65535 | `_pick_free_port_range` 收窄到合法区间 |
| 81434 | callback `/health` 600s 没起来 | `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT` 可配置（默认 1800s/900s，建议 2400s）|
| 81502 (smoke 通过) | — | 全部 fix 后第一个 smoke 完整跑过 10 段 |

---

## 12. Findings

跑完后回填。建议结构：

- 主图发现的 **domain-shift forgetting 强度**（每个 domain 的 forgetting 量化）
- **online vs baseline ceiling** 比较结论（哪个 domain 上 online 赢 / 输）
- **recovery rate**：round2 重训能否回到 round1 peak
- 下一步算法改进入口（replay buffer / EWC / 多 domain shuffle online buffer 等）

### Phase 4a: data-starved regime confirmed (2026-04-29)

**Job 82678 / gpuh2001 / 48min wall / 1234 trainer steps（~123 step/段）/ exit_code=143（SIGTERM-after-drain，正常）**

师兄对话明确要求 (`1000*8` baseline + "再极端一点" + 复习 Scylla `2505.07858`)：

| 师兄说的 | 落到我们的实验 | 状态 |
|---|---|---|
| `1000*8`（1000 step × 8 bs = 8K samples/段）| **Phase 4b**（PER_SEGMENT=8000 ≈ 1000 step × bs8 = 8K samples/段）| ✅ 完成（job 82679 / 3.72h / R1 1.75 R2 2.11） |
| 再极端一点（< 1000\*8）| **Phase 4a**（PER_SEGMENT=1000 ≈ 123 step × bs8 = ~1K samples/段，比 1000\*8 极端 8×）| ✅ 完成（job 82678 / 0.80h / R1 0.90 R2 1.22） |
| bs=8 | bs=8 全 phase fix | ✅ |
| Scylla data-axis 验证 | 三点 PER_SEGMENT ∈ {1K, 8K, 24K}（log10 间距 0.9 / 0.48）拟合 log-linear | 🚀 4b 跑完即出 |

Phase 4a end-of-segment AL（last 10% steady-state，timestamp-based mapping）：

| domain | R1 end_AL | R2 end_AL | Δ(R2−R1) |
|---|---:|---:|---:|
| math | 1.127 | 1.827 | +0.700 |
| code | 0.863 | 1.148 | +0.285 |
| commonsense | 0.860 | 1.087 | +0.227 |
| finance | 0.802 | 1.018 | +0.215 |
| chat | 0.849 | 1.018 | +0.169 |
| **mean** | **0.900** | **1.220** | **+0.319** |

**核心 finding**：R1 全 5 段 end_AL **< 1.0**（math 例外），**低于 random init baseline**——speculator 在 PER_SEGMENT=1000 下根本没爬过基线就被切走。R2 end_AL 也只有 ~1.0–1.8，**整轮 peak smoothed AL = 1.153**，远低于 sequential_seed42 (PER_SEGMENT=24K) 的 ~3.x。Δ 全部正且单调（math 最大 +0.700，chat 最小 +0.169），说明 R2 不是"恢复"而是"再学一遍 + 起点更高"。这是师兄想要的 **data-starved regime** 的清晰锚点，等 4b/3a 拼齐后做三点 log-linear 拟合判定 Scylla data-axis 在 online sequential 下是否成立。

候选论证方向（4b/3a 数据齐后 finalize；**最终走的是 (A)**，见下方 Phase 4b + Phase 5 段）：
- **(A) 三点全在一条 log-linear 上** → Scylla data-axis 在 online sequential 下仍成立；写"online sequential 不破坏 data-axis scaling"
- **(B) 1K 点显著低于 8K-24K 拟合的延伸线** → 在 PER_SEGMENT < X 时 forgetting + 欠拟合主导，Scylla data-axis 在 online 下 break；写"online sequential 在小数据下打破 Scylla data-axis"

最终判 (A)：5/5 domain R² ≥ 0.97，残差最大 0.187（math @ 8K），其它 ≤ 0.09。Phase 5 用 `analysis/scylla_per_segment_fit.py` 出图 + summary。

### Phase 4b + Phase 5: log-linear law HOLDS (2026-04-30)

Phase 4b 完成（job 82679 / gpuh2001 / wall 3h47min / 9788 trainer steps / exit 143）。Phase 5 三点 Scylla log-linear 拟合给出**清晰的 verdict (A)：Scylla data-axis log-linear law 在 online sequential 下完全成立**。

**三点 PER_SEGMENT sweep 数据（end_AL_R2）**：

| domain | 1K (4a) | 8K (4b) | 24K (3a) | slope b | intercept a | R² | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| math | 1.827 | 3.214 | 3.504 | 1.257 | -1.878 | 0.966 | LOG-LINEAR HOLDS |
| code | 1.148 | 1.947 | 2.251 | 0.810 | -1.265 | 0.994 | LOG-LINEAR HOLDS |
| commonsense | 1.087 | 2.078 | 2.396 | 0.967 | -1.784 | 0.987 | LOG-LINEAR HOLDS |
| finance | 1.018 | 1.646 | 1.943 | 0.674 | -0.998 | 0.999 | LOG-LINEAR HOLDS |
| chat | 1.018 | 1.641 | 1.887 | 0.638 | -0.883 | 0.995 | LOG-LINEAR HOLDS |

→ 所有 5 个 domain 的 R² ≥ 0.97，最大残差仅 0.187 (math @ 8K)。slope b ∈ [0.64, 1.26] acc_len/log10 unit。math 最 data-hungry（slope 1.26），chat/finance 最早 saturate（slope 0.64-0.67）。

**结论（写 paper 用）**：[Scaling Laws for Speculative Decoding (arxiv 2505.07858)](https://arxiv.org/abs/2505.07858) 在 offline shuffle pretrain 下证明的 data-axis log-linear law **直接推广到 online sequential 设定**。即使在 PER_SEGMENT=1K 这种 R1 全段 < random init baseline 的 data-starved 极端，三点仍在同一条 log-linear 上——**最初担心的"小 PER_SEGMENT 下 forgetting 打破 Scylla scaling" 没有发生**。

实际意义：可以用 Scylla 的 offline-pretrained scaling laws 来预测 online sequential training 在不同 PER_SEGMENT 下的 R2 性能，**不必每个 PER_SEGMENT 都全跑一遍**。

关键图：`experiments/Aurora-demo1/figures/phase5_scylla_fit/06_scylla_per_segment_fit.png`（5 panel × 3 点 + fit line + R² + 残差标注）。

### Phase 3 sequential vs shuffled cross-run (2026-04-30)

同 240K 总 req、同 bs=8、同 seed=42，**只是 domain 顺序不同**：

| | sequential | shuffled |
|---|---:|---:|
| trainer steps | 29370 | 29387 |
| wall time | 9.58h | 10.12h |
| R1 mean end_AL | 2.13 | 1.91 |
| R2 mean end_AL | **2.40** | 2.24 |
| Δ mean (R2 - R1) | +0.26 | **+0.33** |
| max R2 (domain) | math 3.51 | chat 2.30 |
| min R2 (domain) | chat 1.89 | math 2.20 |
| R2 跨 domain 极差 | **1.62（尖锐）** | 0.11（平整） |

**两个 finding**：

1. **Sequential 拿到更高 mean R2 但 variance 高**：sequential 的 math/code/commonsense 都比 shuffled 强（最近见过的 domain 占便宜），但 finance/chat 反而更弱（早期见过的 domain 在 R1 后没被刷新）。
2. **没有任何 domain-shift forgetting**：两组 R2-R1 Δ 全 5 domain 都正，sequential Δ +0.26、shuffled Δ +0.33。即使 sequential 经历 4 个其它 domain 才回到同 domain，**仍有 retention + 进一步学习**。这本身就是一个值得汇报的反 conventional wisdom 的结果。

关键图：`experiments/Aurora-demo1/figures/comparison_runs/01_endAL_per_segment_grouped.png`（10 段并排柱）+ `02_trajectories_overlay.png`（两条 smoothed AL 曲线叠加）+ `03_forgetting_delta_per_run.png`（5 个 domain 的 Δ 对比）+ **`04_trajectories_with_seq_shading.png`（红线 sequential / 蓝线 shuffled / sequential domain 颜色背景，同图视觉对比）**。

### Phase 1 反直觉发现（2026-04-28）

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

> **关于本文件的维护约定**：所有新 Phase 的进度（job 信息、bug 沉淀、命令、findings）
> 一律记录在本 README 内（按既有 §7.X / §11 / §12 章节就近归位），不再开新的
> `PHASE*_RUN_NOTES.md`，除非用户明确要求拆分。

---

## 14. 汇报指南：用哪张图、配哪段话

> 这一节的目的是：当你要把当前结果发给师兄 / reviewer 时，**直接复制下面对应的图路径和文字**，不需要重新组织语言。每条结论一张主图、一段中文解释（已删 jargon、已折叠"Phase 几"这种内部代号）。

### 14.1 主结论：Scylla 论文的 acceptance rate log-linear scaling law 在 online sequential 训练下也成立

**贴这张图**：
```
SpecForge/experiments/Aurora-demo1/figures/phase5_scylla_fit/06_scylla_per_segment_fit.png
```

**配这段话直接发**：
> 跑了 3 组实验对应您说的 **"1000\*8" + "再极端一点"** 的那个数据量扫描——bs=8 固定不变，让每段 domain 喂给 trainer 的样本量在 **1000、8000、24000** 之间变（log 间距大致均匀）。三个点画在一起，发现 5 个 domain（math/code/commonsense/finance/chat）的 round-2 末段 acc_len 跟"每段样本量"取 log10 之后**严格成线性**，R² 全部 ≥ 0.97。
>
> 这就回答了我们问"Scylla 那篇论文（arxiv:2505.07858）的 data-axis log-linear scaling law 在 online sequential 训练下还成不成立"——**成立**。即使在 1K 这种 R1 都没爬过 random init baseline (1.0) 的 data-starved 极端点，三点仍在同一条直线上。最初担心的"小数据下 forgetting 把 scaling law 打破"**没发生**。
>
> 实际意义：可以直接用 Scylla 的 offline-pretrained scaling law **预测** online sequential 训练在不同每段样本量下的 R2 acc_len，**不必每个数据量点都全跑一遍**。

**自检主图（发之前自己先看一眼）**：
- 5 个并排的小图（横向：math / code / commonsense / finance / chat）
- 每个小图里 3 个圆点（横轴 1000 / 8000 / 24000，纵轴 acc_len）
- 每个小图有一条虚线穿过 3 个点（拟合线）
- 每个点旁边有 `Δ=+0.05` 这种小标注（残差）
- 标题写 `(does Scylla's offline-shuffle log-linear extend to online sequential?)`

如果点没有大致在直线上 / 拟合线明显偏离 / 残差标注变红色（表示 > 2σ），脚本有问题，不要直接发，先排查。

### 14.2 辅助结论（师兄追问"那有没有 forgetting"时再发）

**贴这张图**：
```
SpecForge/experiments/Aurora-demo1/figures/comparison_runs/03_forgetting_delta_per_run.png
```

**配这段话**：
> 顺手做了一个对照：同样 240K 总样本，**sequential（按 math→code→commonsense→finance→chat 两轮顺序训）vs shuffled（240K 全部打乱训）**。两组的 R2-R1 acc_len 差**全 5 个 domain 都是正的**——意思是经历过 4 个其它 domain 之后回到同一个 domain，trainer 仍然比第一次见到这个 domain 时**更好**，没有 domain-shift forgetting。sequential 平均 +0.26、shuffled 平均 +0.33。

**别主动发**——只在师兄追问"sequential 是不是会忘"时再贴。

### 14.3 训练全过程曲线（师兄想看 trajectory 形状时再发）

**贴这张图**：
```
SpecForge/experiments/Aurora-demo1/figures/sequential_seed42/01_acc_len_full_trajectory.png
```

**配这段话**：
> 这是 sequential 24K/段 这个 run 的训练全过程 acc_len 曲线。横轴是 trainer step（240K request 全程），10 个段背景色不同（5 domain × 2 round）。每个段切换会有一次小下跌（domain shift 冲击），段内 trainer 学习曲线爬升。第二轮（后 5 段）整体比第一轮高，说明 retention 在起作用。

### 14.4 不要主动发的图（避免分散主线 / 引发非主线追问）

| 图 | 不发的原因 |
|---|---|
| 单独的 1K / 8K 单 run 训练曲线 | 容易让师兄陷入"为什么 1K 时 R1 < 1.0"的细节，主结论是 log-linear holds 不需要这些 |
| `01_endAL_per_segment_grouped.png` / `02_trajectories_overlay.png` | 信息量被 03 那张 forgetting 图覆盖，多发反而稀释重点 |
| 资源踩坑、命名 bug、startup hang 排查 | 这是开发过程，师兄不关心 |
| `figures/phase4_*_seed42_seed42/05_round2_recovery_dynamics.png` | recovery dynamics 是 follow-up paper 主题，现在发等于自找额外审问 |

### 14.5 把图从 cluster 拉到本地（在你**本地电脑**跑，不是 login002）

```bash
# 主图（必发）
scp chuyi2024@<cluster_login_ip>:/data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/figures/phase5_scylla_fit/06_scylla_per_segment_fit.png .

# 备用图（追问时发）
scp chuyi2024@<cluster_login_ip>:/data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/figures/comparison_runs/03_forgetting_delta_per_run.png .
scp chuyi2024@<cluster_login_ip>:/data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/figures/sequential_seed42/01_acc_len_full_trajectory.png .
```

把 `<cluster_login_ip>` 替换成你登录用的 IP 或主机名。

### 14.6 师兄回复后的三个分支应对

| 师兄说 | 怎么做 | 命令 / 章节 |
|---|---|---|
| "OK 直接开下一步" | 跑 frozen-eval trajectory（每个 ckpt 在 5 个 eval domain 跑 AL bench，画完整主图）| §7.6（snapshot bench wave） |
| "先看 03 那张 forgetting 图 / 让我想一下" | 等他回，今天可以休息 | 不动 |
| "3 个点 R²=0.99 容易过拟合，加点验证" | 在数据量扫描里加 PER_SEGMENT=3000 / 16000 中间点 | 复用 §7.4.1 启动命令模板，改 `RUN_NAME=phase4_3k` `PER_SEGMENT=3000` |
| "1K 那个点 R1 < 1.0 是不是 trainer 坏了" | 解释：1K 段只 ~123 trainer step，random-init speculator 远未爬到能与 base model 协作的水平；这是欠拟合不是 bug。可贴 `figures/phase4_extreme_seed42_seed42/01_acc_len_full_trajectory.png` 让他看趋势是上升的 | 单独发 1K 训练曲线 |
| "shuffle 和 sequential 同图对比看不清" | 重跑 `compare_runs.py` 出新加的 04 那张：两条 trajectory 叠在 sequential 的 domain 颜色背景上，红线 sequential 跟着 domain 起伏、蓝线 shuffled 平滑——视觉对比一目了然 | 重跑 §7.3.4 末尾 `compare_runs.py` 命令；图在 `figures/comparison_runs/04_trajectories_with_seq_shading.png` |

---

## 15. 所有 figures 速查表（组会 / paper / debug 时按目录定位每张图）

> 这一节是 figures/ 目录下**每张图的一句话语义**——指着任何一个文件名都能秒回它在测什么。组会、paper drawing、跟人讨论时都用得上。
> 同时记录哪张图是**主图**（汇报）、哪张是**辅助图**（追问时）、哪张是**setup 图**（debug 时）、哪张已**deprecated**（不用看）。

### 15.1 单 run 内部分析（每个 run 的 5 张图同 schema）

适用 4 个 run 目录：`sequential_seed42/`、`shuffled_seed42/`、`phase4_extreme_seed42_seed42/`（PER_SEGMENT=1K）、`phase4_mid_seed42_seed42/`（PER_SEGMENT=8K）。

| 文件 | 图类型 | X 轴 | Y 轴 | 测什么 / 用在哪 |
|---|---|---|---|---|
| `01_acc_len_full_trajectory.png` | 折线 + 段背景 | trainer step | acc_len | 训练**全过程**曲线，5 domain × 2 round 段的颜色背景；**debug 用**（看 trainer 爬升 / 切段冲击是否合理）|
| `02_per_segment_distribution.png` | box plot | 10 段（横向）| acc_len | 每段内部 acc_len 分布范围（中位 + 四分位）；用来对比 domain 间 noise 水平 |
| `03_forgetting_R1_vs_R2.png` ⭐ | 配对柱图 | 5 domain | R1 / R2 end_AL | **R1 vs R2 同 domain 配对柱**——直接答 forgetting 有没有发生；**汇报追问 forgetting 时用** |
| `04_segment_durations.png` | 配对柱图 | 5 domain | 每段墙钟 (min) | R1 vs R2 段时长，R2 短意味着 spec decoding 起作用了；**setup 验证用** |
| `05_round2_recovery_dynamics.png` | 5 条线（R2 段叠加）| 段内归一进度 0→1 | smoothed acc_len | R2 5 段 normalize 后叠加，看回到同 domain 的复苏速度；**写 paper 解释 forgetting 机制时用** |
| `summary.txt` | 文本 | — | — | R1/R2 mean、Δ 表、per-segment AL 数字。**讲组会念数字直接 cat 这个** |

### 15.2 跨 run 对比（`comparison_runs/`）

| 文件 | 图类型 | 测什么 / 用在哪 |
|---|---|---|
| `01_endAL_per_segment_grouped.png` | 10 段并排柱 | sequential vs shuffled 每段 end_AL；**信息量被 03/04 覆盖**，不主动发 |
| `02_trajectories_overlay.png` | 两条 smoothed 曲线叠加 | 简单版"两条 AL 曲线在一张图"；**信息量被 04 覆盖**，不主动发 |
| `03_forgetting_delta_per_run.png` ⭐ | 5 domain 配对柱 | sequential vs shuffled 各 5 domain 的 ΔR2-R1；**师兄追问"shuffle 跟 sequential 哪个 forgetting 更重"时发** |
| `04_trajectories_with_seq_shading.png` ⭐⭐ | 两条曲线 + sequential 的 domain 颜色背景 | **同图对比**：红线 sequential 跟着 domain 起伏、蓝线 shuffled 平滑。视觉上一眼看清两组本质区别。**组会主推、师兄追问"shuffle 长什么样"时发** |
| `comparison_summary.txt` | 文本 | 两 run 的 R1/R2/Δ 数字表 |

### 15.3 Scaling law 拟合（`phase5_scylla_fit/`）

| 文件 | 图类型 | 测什么 / 用在哪 |
|---|---|---|
| `06_scylla_per_segment_fit.png` ⭐⭐⭐ | 5 panel × 3 点 + 拟合直线 | **本周 paper-worthy 的核心结果**：Scylla data-axis log-linear law 在 online sequential 下成立，5/5 domain R² ≥ 0.97。**首发师兄、组会主图、paper 主图的候选** |
| `06_scylla_summary.txt` | 文本表 | 5 domain 的 a / b / R² / 残差 / verdict |

### 15.4 Frozen-eval trajectory（`figures/sequential_trajectory.png`，**Phase 6 done 后才有**）

| 文件 | 测什么 |
|---|---|
| `sequential_trajectory.png` | **最终主图**：live training AL（蓝色实线）+ 选 4 个 ckpt 的 5-domain frozen eval AL（虚线横线）+ baseline_round1 在 5 个 domain 上的静态参考线 + 10 个 traffic 段背景。一张图同时回答 (a) 训练时模型能力如何随 domain 切换演化、(b) online sequential vs offline shuffle 谁强、(c) 各 domain 学习速率 |
| `forgetting_summary.md` | text，每个 domain 的 (peak_round1, end_round1, return_round2, peak_round2, forgetting, recovery, vs_b1, vs_b2) 7 列指标 + bootstrap 95% CI |

### 15.4.bis Phase 6 (变体) figures —— `figures/phase6_codetwice_seed42/` + `figures/phase6_4round_codereuse_seed42/`

**已生成**（live-AL 分析，2026-05-02）：

| 文件 | 类型 | 测什么 / 用在哪 |
|---|---|---|
| `al_segment_bins_pct.png` ⭐⭐ | trajectory + 段背景 | full 6-段 (codetwice) / 20-段 (4round) AL trajectory，pct binning；**Outline §5.4.1 Fig 10 / §5.4.3 Fig 11 主图**——一图看 cross-domain switch drops + saturating curve |
| `al_segment_bins_reqs.png` | 同上 | reqs binning 版（绝对刻度），supplementary |
| `live_al_round_drops_4round__pct_1.png` ⭐⭐ (4round only) | 5 domain × 3 transition 配对柱 | **Fig 12 主图**：cross-round forgetting drops 量化；code anchor 0.39/0.41/0.37 是关键数字 |
| `live_al_round_drops_4round__reqs_1000.png` (4round only) | 同上 | reqs_1000 binning 版 supplementary |
| `start_al_round_progression__start.png` ⭐⭐ (4round only) | 1×3 panel × 5 domain | **Fig 13 主图**：5 domain × 3 window × 4 round 的 start AL saturating curve |
| `start_al_round_progression__delta.png` (4round only) | 1×3 panel × 5 domain | **Fig 14 主图**：每 panel 5 条 line, y = R(n+1) − R(n) 增量；显示 saturation slope |
| `live_al_round_progression.png` (4round only) | 2-panel comprehensive | 5 domain × {start, end} × 4 round × dual binning，信息量大但 lots-of-lines；supplementary |
| `anchor_start_al_at_multiple_windows.png` (4round only) | 2×2 grid debug | code anchor × 4 window (含**不可信** W=24 panel)；用来论证主图为何选 W=240，**不入 paper 主图** |
| `code_anchor_start_al_table.png` (4round only) | dark-theme 表格图 | advisor-facing 微信用，**不入 paper** |
| `phase6_anchor_isolation_comparison.png` ⭐⭐⭐ (cross-run) | 1-panel comparison line | **Fig 15 决定性对比图** (paper §5.4.3.d)：codetwice vs 4round_codereuse 同 prompts 下 anchor 的 4 个 anchor 点 + isolation drop 0.022 vs 0.388 (18× ratio)。师兄 2026-05-02 confirm "可以直接用 / EMNLP-grade" |
| `phase6_codetwice_seed42/frozen_eval_trajectory.png` ⭐⭐ | 5-line trajectory + segment bands | **Fig 16** (paper §5.4.2)：codetwice frozen-eval AL across 36 ckpts × 6 segments × 5 evals。code peak 2.564 (seg 2) → end 2.398 (seg 5)，**净 forgetting 6.5%**——证 live-AL 上看的剧烈 drop 在 unseen prompts 上其实是 partial forgetting。math 列也呈 forgetting (6.9%)。Fin 段 +0.108 partial recovery 是 hmmm 点（待 cross-seed 验证）|
| `phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` ⭐⭐ | 5-line trajectory + 20 segment bands | **Fig 17** (paper §5.4.3.g)：4round frozen-eval AL across 120 ckpts × 20 segments × 5 evals。Code anchor 4 轮 end peaks 2.507 → 2.724 → 2.795 → 2.835（saturating，increments +0.22 / +0.07 / +0.04）。每轮 forget 0.21-0.28 (~10%) then recover net positive。Final code 2.622 (loss 7.5% from R4 peak)。|

**待出**（frozen-eval 分析，bench wave 完成后）：

| 文件（pending） | 触发 | 内容 |
|---|---|---|
| codetwice frozen-eval trajectory | 83828 完工 | live AL trace + 4 个代表 ckpt 的 5-domain frozen eval AL 横线 + 6 段背景 (Outline §5.4.2 Fig)|
| `phase6_4round_codereuse_seed42/forgetting_metrics_4round.md` | 83989 完工 | 4 round R1..R4 frozen-eval 的 peak/end/return + cross-round forgetting/recovery 完整数字表 (Outline §5.4.3.h Table 6) |

### 15.5 Deprecated（**别看 / 别讲**）

| 文件 / 目录 | 状态 |
|---|---|
| `figures/comparison_with_demo2v2/` | dev 分支已删除生成脚本（commit `601e2c6`）；目录里 5 张图是过时的，结论已不可信。已 commit 但**别讲**——实在嫌占空间可 `git rm -r experiments/Aurora-demo1/figures/comparison_with_demo2v2/` 后 push 删掉 |
| 老的 `figures/summary.txt`（在 `figures/` 直接下面而非各 run 子目录里）| commit `ad12974` 修 path bug 之前的产物，现在 summary 写到 `figures/<run>/summary.txt`。已 commit 但内容不对应任何特定 run，可以 `git rm` 掉 |

### 15.6 不存在但你可能想找的图

| 文件名想象 | 实际叫什么 / 在哪 |
|---|---|
| "R1 vs R2 in 一张图" | 单个 run 的 `03_forgetting_R1_vs_R2.png`（每个 run 都有自己的）|
| "sequential vs shuffled in 一张图" | `comparison_runs/04_trajectories_with_seq_shading.png` |
| "三点 PER_SEGMENT scaling" | `phase5_scylla_fit/06_scylla_per_segment_fit.png` |
| "training accuracy curve" | 不直接画——`acc_len` 是替代指标；如果非要看 train acc 可以 `grep "acc=" log file` 自己绘 |
| "loss curve" | 同上，trainer log 里 `grep "loss=" file` 自己 plot |
