# Aurora-demo1: Sequential domain shift & catastrophic forgetting

> **当前状态（2026-04-28）**：Phase 0 + traffic segment 切片已完成；Phase 0.5 两条
> baseline 训练已 sbatch 提交（jobs 81189 on gpuh2001 + 81190 on gpuh2002）。预计
> ~6h 后两条都 COMPLETED。下一步是 Phase 1 静态 bench → Phase 2 smoke → Phase 3 full
> sequential run。详见 [README.md](README.md) "立即下一步"。

## 1. Research questions

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个待研究的问题：

1. **Catastrophic forgetting**：online sequential traffic shift 下，trainer 在某个
   domain 学到的能力，切走再切回时能恢复多少？
2. **Online 训练 vs offline shuffle pretrain**：等量数据下，把同一批样本 shuffle
   起来离线 pretrain 的 static draft，AL 是高于还是低于 online sequential 训出来的
   draft？

## 2. 实验设计（一图回答两个问题）

**ONE Aurora online run（random-init draft + 1K bootstrap seed + sequential 2-轮
traffic）VS 两条 offline-shuffle 静态参考线（120K + 240K，严格匹配 online 的数据
曝光量）。**

主图：x = request index（0 到 240K），叠三层信息：
- **Live training 曲线**：SGLang per-request log 抓 accept_length，画连续蓝线
- **Frozen-checkpoint eval 横线**：选几个代表性 snapshot（如 50K / 120K / 200K），
  静态 bench 在 5 个 domain eval 上，画为水平参考
- **Offline shuffle baseline 横线**：2 条 baseline × 5 个 eval = **10 条**水平参考
  线（baseline-1 dashed / baseline-2 dotted），整张图横贯，作 equal-data control 的
  ceiling reference

### ⚠ 控制变量设计（**关键，请仔细读**）

Aurora trainer 是 "offline dataset dispatch + online callback" 双源训练，
`dataset.train_data_path` 必须非空。我们这样切分：

- **Random-init draft**：trainer 从 `draft_config.json` 架构现造（`unset DRAFT_MODEL`
  触发 Aurora scratch 模式）。
- **Bootstrap seed = `aurora_bootstrap_seed_1k.jsonl`**（5 domain × 200 samples = 1K，
  shuffled）：仅供 trainer 启动时的 offline dispatch 路径。1K 样本几分钟跑完，之后
  trainer 完全靠 SGLang callback 驱动。这是接近 "纯 sequential online" 的最小妥协。
- **Sequential traffic via SGLang callback**：10 段 × 24K = 240K serving requests，
  按 math → code → commonsense → finance → chat × 2 轮顺序切。每段是 pool 的连续
  非重叠切片，round1=`pool[0:24K]`, round2=`pool[24K:60K]`。

### 控制变量对照（2-tier baseline）

为了严格控制变量，offline baseline 用的样本 = online 看过的样本，只是 shuffle 顺序不同：

| 参考线 | 数据 | 训练对象 | 对应 online 时间点 |
|---|---|---|---|
| **baseline-1**（120K shuffled）| round1 五个 domain segments cat'd shuffled | 一个静态 draft | online 走完 round 1 时（segment 5 末尾）|
| **baseline-2**（240K shuffled）| round1 + round2 全部 segments cat'd shuffled | 一个静态 draft | online 走完 round 2 时（segment 10 末尾）|

→ 两条参考线在主图上以**水平虚线**画出。比较 online 末端 vs baseline 同数据量的离线
shuffle，直接回答 "online sequential 是否打得过 offline shuffle pretrain"，equal-data
control 干净。

### 2.1 Init draft

**完全随机初始化**（draft 权重）。Aurora 的 `external-with-draft` 模式不设
`DRAFT_MODEL` 环境变量时，trainer 从 `draft_config.json` 架构现造一个 random-init
draft 写到 `$OUTPUT_DIR/scratch_draft_model/`，SGLang 等它出来再 load。

→ live AL trace 起点 ≈ 1.0（参考图所示），1K bootstrap 上几分钟 warmup 后开始随
sequential traffic 上升。

### 2.2 Traffic 2 轮 sequential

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

### 2.3 测量

**两层 AL 数据 → 一张主图（参考用户的"Per-Request AL"参考图）**：

1. **Live training trace**（蓝色实线）：SGLang `--log-requests --log-requests-level 2`
   输出每个 completed request 的 `accept_length`。`tools/parse_sglang_log.py` 提取，
   按 request_index 画连续曲线。**这就是图里波动剧烈的那条 Training 线**。
2. **Frozen-checkpoint eval lines**（虚线，多色）：trainer 每 500 步 dump snapshot 到
   `output_dir/checkpoints/<iter_name>/`。Phase 6 wave bench 把每个 snapshot × 5 eval
   domain × 2 reps 都跑一遍，画在主图上作 "step_X" 那种水平线参考。
3. **Static baseline reference**（点线）：Phase 0.5 的 shuffle multi-domain pretrained
   draft 在 5 个 eval 上的 AL，5 条点状水平线，回答 "online vs offline shuffle pretrain"。

### 2.4 Baseline drafts（Phase 0.5，**两条**）

**TWO** offline pretrained drafts，对应 online 在 round1 末和 round2 末的数据曝光量：

| 变体 | 数据 | 样本数 | epochs | 时长（8×H200）|
|---|---|---:|---:|---:|
| `baseline_round1` | `aurora_baseline_round1_shuffled.jsonl` | 120K | 5 | ~3h |
| `baseline_round1_2` | `aurora_baseline_round1_2_shuffled.jsonl` | 240K | 5 | ~6h |

| 训练管道 | SpecForge 的 `scripts/train_eagle3.py`（demo2 验证过的同一管道）|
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

## 4. 时间预算

| 阶段 | 时长（serial）| 时长（2节点并行）| 资源 |
|---|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ~1h | ~1h | 登录节点（已完成）|
| **Phase 0.5：两条 baseline 训练**（round1=~3h, round1_2=~6h）| **~9h** | **~6h** | 8×H200 / 节点 |
| Phase 1：static refs bench（2 baselines × 5 eval = 10 cells）| ~30 min | ~30 min | 8×H200 |
| Phase 2：smoke run（10 segments × 1K request = 10K total）| ~1h | ~1h | 8×H200 |
| Phase 3：full sequential run（10 × 24K = 240K request）| ~3.5h | ~3.5h | 8×H200 |
| Phase 6：snapshot bench wave（~50 snapshots × 5 evals × 2 reps = 500 cells）| ~3.3h | ~3.3h | 8×H200 |
| Phase 7：analysis | ~10 min | ~10 min | 登录节点 |
| **N=1 合计** | **~16h** | **~13h** | |

> N=2 可选扩展：再跑一遍 Phase 3（seed=1337）+ 再 bench wave，加 ~7-8h。仅当 N=1 出现
> "趋势但 CI 跨 0" 才触发。

## 5. 端到端执行

详见 [README.md "立即下一步"](README.md#立即下一步按顺序提交即可)。

总流程（按顺序）：
```bash
# Phase 0（已完成）
bash experiments/Aurora-demo1/setup_aurora.sh
bash experiments/Aurora-demo1/preflight.sh

# Phase 0.5（两条 baseline，并行最优）
python experiments/Aurora-demo1/tools/build_traffic_segments.py
sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/train_baseline.sh round1_2
sbatch --nodelist=gpuh2002 --cpus-per-task=24 --mem=800G \
       experiments/Aurora-demo1/train_baseline.sh round1

# Phase 1（baseline 出来后）
sbatch experiments/Aurora-demo1/static_refs_bench.sh

# Phase 2 smoke 必跑
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42

# Phase 3 full
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42

# Phase 6
sbatch experiments/Aurora-demo1/snapshot_bench_wave.sh

# Phase 7
python experiments/Aurora-demo1/tools/parse_sglang_log.py \
    --log "$(cat experiments/Aurora-demo1/results/sequential_seed42/sglang_log_path.txt)" \
    --out experiments/Aurora-demo1/results/sequential_seed42/live_trace.csv \
    --fallback-mtime
python experiments/Aurora-demo1/analysis/sequential_trajectory.py \
    --live-csv     experiments/Aurora-demo1/results/sequential_seed42/live_trace.csv \
    --frozen-csv   experiments/Aurora-demo1/results/frozen_eval_trajectory.csv \
    --timeline-csv experiments/Aurora-demo1/results/sequential_seed42/traffic_timeline.csv \
    --baseline-static-csv experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/sequential_trajectory.png
python experiments/Aurora-demo1/analysis/forgetting_metrics.py \
    --frozen-csv     experiments/Aurora-demo1/results/frozen_eval_trajectory.csv \
    --timeline-csv   experiments/Aurora-demo1/results/sequential_seed42/traffic_timeline.csv \
    --baseline-static-csv experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/forgetting_summary.md
```

## 6. 主要交付物

| 文件 | 内容 |
|---|---|
| `figures/sequential_trajectory.png` | **主图**：live AL trace（连续曲线，从 ~1.0 起爬）+ 选中 4 个 frozen checkpoint 的 5-eval bench 横线 + 10 条 baseline 静态参考线（2 baselines × 5 evals，dashed/dotted 区分）+ 10 个 traffic segment 颜色背景 |
| `figures/forgetting_summary.md` | 每个 domain 的 (peak_round1, end_round1, return_round2, peak_round2, forgetting, recovery, vs_b1, vs_b2) 表 + 跨 domain bootstrap 95% CI |
| `results/sequential_seed42/run_meta.json` | 复现元数据（git commit / sglang version / yaml dump / port allocation / traffic seq）|
| `results/sequential_seed42/traffic_timeline.csv` | 10 个 segment 的 (start_unix, end_unix, exit_code, n_samples) |
| `results/sequential_seed42/live_trace.csv` | 每个 request 的 (req_idx, t_unix, accept_length, output_tokens, prompt_tokens) |
| `results/frozen_eval_trajectory.csv` | snapshot × eval × rep 的 AL_mean/AL_std |
| `results/static_refs/static_refs.csv` | baseline draft × 5 eval 的 AL_mean |

## 7. 主要解读路径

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

## 8. 已知风险 & 监控点

- **Aurora trainer 在 traffic 切换时是否抗住**：每段切换有 `kill -0 training_pid` liveness
  check；如训练进程在切段中死，整 run abort 并报段号。
- **Random init AL 起点**：参考图从 1.0 起爬到 ~2.5 用了 ~5K request；预计我们也是这个量级。
  smoke 的 ~10K request × 10 段 × 1K 应该足以观察到第一段开始爬升的形状。
- **snapshot 落盘**：Aurora 真实 dump 子目录命名（iter_N / step_N / ckpt_N）由 Aurora
  trainer 决定；我们的 scan 代码用 "任何含 config.json 的子目录" 兼容。
- **磁盘空间**：~50 snapshots × ~2 GB（draft 全量）= 100 GB，加上 SGLang log（log
  level 2 较大）~5-10 GB。preflight 检查 100 GB 空闲。

## 9. 与原计划的差异 & 废弃产物

原 plan 设计 3 个独立 Aurora run（unseen / included / oracle，单 traffic = math），
不能回答 sequential forgetting 问题。本次彻底重写。废弃：
- `train_init_drafts.sh`（替换为 `train_baseline.sh`）
- `prepare_initial_drafts.sh`（不再需要）
- `run_aurora_{unseen,included,oracle}.sh`（替换为 `run_aurora_sequential.sh`）
- `analysis/{al_trajectory,al_vs_exposure,cold_start_metrics}.py`（替换为
  `sequential_trajectory.py` + `forgetting_metrics.py`）

`init_drafts_train/chat/` 那次完成的 80776 训练（5 epoch × 50K chat）保留在 disk 当
debug 用 ckpt，新设计不依赖。

## 10. Reviewer 入口

代码 review 见 [CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)。
