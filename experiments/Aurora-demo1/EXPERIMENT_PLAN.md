# Aurora-demo1: Sequential domain shift & catastrophic forgetting

> **执行状态（2026-04-27）**：Phase 0 setup + preflight 已完成。原 Phase 0.5 三个
> per-domain 重训作业被废弃（设计变更）；新 Phase 0.5 是 ONE 多 domain shuffle baseline 训练。

## 1. Research questions

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，回答两个问题：

1. **Online RL 训练在 sequential domain shift 下会不会出现 catastrophic forgetting？**
   即：trainer 在 domain A 训出来的能力，被切到 B/C/D 后是否衰减；切回 A 时能否恢复。
2. **Online 训练的 ceiling 是否低于 randomly shuffled multi-domain offline pretrained
   draft？** 即：等量数据下，"先 shuffle 训完静态部署" 是否优于 "online 顺序学"。

## 2. 实验设计（一张图回答）

**ONE Aurora online run，random-init draft + balanced offline bootstrap dataset
+ sequential 2-轮 traffic，全程实时 + 离线 bench AL。**

### ⚠ 实验定义（不是实现细节）

Aurora trainer 是 "offline dataset dispatch + online callback" 双源训练。我们
**不是纯 callback-only from random**，而是：

- **Random-init draft**：trainer 从 `draft_config.json` 架构现造（`unset DRAFT_MODEL`
  触发 Aurora scratch 模式）。
- **Offline bootstrap dataset = `aurora_baseline_5x50k_shuffled.jsonl`**（Phase 0.5
  baseline 训练用的同一份 250K samples，5 domain × 50K，shuffled 平衡）：trainer 把
  这个 dataset 当作 offline-side dispatch 来源，与 SGLang 在线 callback 的样本同时
  进入训练 pool。
- **Sequential traffic via SGLang callback**：10 段 × 30K = 300K serving requests，
  按 math → code → commonsense → finance → chat × 2 轮顺序切。

**这套定义的研究含义**：观察的 forgetting / recovery 是 **"在 balanced offline
warmup 之上叠加 sequential online shift 时"** 的现象，**不是"完全没见过任何 domain"
的纯 cold-start**。论文叙述、图注、reviewer 答辩都按这个定义写。

> 选这个定义的理由：Aurora 的 `dataset.train_data_path` 必须非空（trainer 启动需要），
> 用 round1/math 当 seed 会偏置 math，用最小空 jsonl 又会让 trainer 启动行为偏离 Aurora
> 默认假设。balanced 5-domain shuffle 是**对所有 domain 对称、无偏置**的折衷，且与
> baseline 训练数据完全重合，便于"online vs offline shuffle pretrain"的清晰对比。

### 2.1 Init draft

**完全随机初始化**（draft 权重）。Aurora 的 `external-with-draft` 模式不设
`DRAFT_MODEL` 环境变量时，trainer 从 `draft_config.json` 架构现造一个 random-init
draft 写到 `$OUTPUT_DIR/scratch_draft_model/`，SGLang 等它出来再 load。

→ live AL trace 起点是 random draft 在 balanced bootstrap 上 warm 起来后的水平
（不是参考图那种 ~1.0；预计 ~1.5-2.0）。warmup 时长由 `training.save_interval`
和 trainer 启动到 SGLang 健康的耗时决定，smoke 校准。

### 2.2 Traffic 2 轮 sequential

```
round1: math → code → commonsense → finance → chat
round2: math → code → commonsense → finance → chat
```

| 项 | 值 |
|---|---|
| 每段 sample 数 | 30,000 serving requests |
| 总 sample | 10 段 × 30K = 300,000 |
| 数据来源 | `cache/dataset/merged/merged_<domain>_train_shuffled.jsonl`（demo2 onlinesd 全量预 shuffle pool）|
| 不重样保证 | round1 取 pool [0:30K]，round2 取 pool [30K:60K]；各 pool ≥ 60K（finance 68K 刚好够，其他都 ≥ 100K）|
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

### 2.4 Baseline draft（Phase 0.5）

**ONE** offline pretrained draft：5 domain × 50K = 250K samples，shuffled，5 epochs。

| 组件 | 值 |
|---|---|
| 训练命令 | SpecForge 的 `scripts/train_eagle3.py`（demo2 验证过的同一管道）|
| draft_config | Aurora 的 `examples/qwen3-4b-external-with-draft/draft_config.json`（hidden=2560, heads=20/4, layers=1, ttt=5）|
| 数据 | `cache/dataset/aurora_baseline_5x50k_shuffled.jsonl`（确定性 shuffle，固定 key）|
| 时长预算 | demo2 50K×6epoch 是 1.5h，本次 250K×5epoch ≈ 7.5h on 8×H200 |

**关键副作用**：`aurora_baseline_5x50k_shuffled.jsonl` 同时被 Phase 3 当作 Aurora trainer 的
`dataset.train_data_path`（即 offline-side bootstrap dispatch 数据）。Aurora 是
"offline dataset dispatch + online callback" 双源训练，两边并行。我们用同一份 5-domain
shuffled 数据做 bootstrap，避免单 domain（如 round1/math）作为 seed 时的预热偏置。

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

| 阶段 | 时长 | 资源 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ~1h | 登录节点（已完成）|
| **Phase 0.5：baseline 训练** | **~7.5h** | 8×H200 |
| Phase 1：static refs bench（baseline × 5 eval）| ~30 min | 8×H200 |
| Phase 2：smoke run（10 segments × 1K request = 10K total）| ~1h | 8×H200 |
| Phase 3：full sequential run（10 × 30K = 300K request）| ~4h | 8×H200 |
| Phase 6：snapshot bench wave（~50 snapshots × 5 evals × 2 reps = 500 cells）| ~3.3h | 8×H200 |
| Phase 7：analysis（出主图 + 遗忘量化）| ~10 min | 登录节点 |
| **N=1 合计** | **~17h** | |

> N=2 可选扩展：再跑一遍 Phase 3（seed=1337）+ 再 bench wave，加 ~7-8h。仅当 N=1 出现
> "趋势但 CI 跨 0" 才触发。

## 5. 端到端执行

详见 [README.md "立即下一步"](README.md#立即下一步按顺序提交即可)。

总流程（按顺序）：
```bash
# Phase 0（已完成）
bash experiments/Aurora-demo1/setup_aurora.sh
bash experiments/Aurora-demo1/preflight.sh

# Phase 0.5
python experiments/Aurora-demo1/tools/build_traffic_segments.py
sbatch experiments/Aurora-demo1/train_baseline.sh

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
    --log experiments/Aurora-demo1/logs/aurora_sequential_seed42_<jobid>.log \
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
| `figures/sequential_trajectory.png` | **主图**：live AL trace（连续曲线，从 ~1.0 起爬）+ 选中 4 个 frozen checkpoint 的 5-eval bench 横线 + 5 条 baseline 静态参考线 + 10 个 traffic segment 颜色背景 |
| `figures/forgetting_summary.md` | 每个 domain 的 (peak_round1, end_round1, return_round2, peak_round2, forgetting, recovery, vs_baseline) 表 + 跨 domain bootstrap 95% CI |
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
