# Aurora-demo1

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）online speculator
training-serving 闭环，回答两个问题：

1. **catastrophic forgetting**：sequential domain shift 下，trainer 在 A 学的能力切到
   B/C/D 后衰减多少？切回 A 时能否恢复？
2. **online ceiling vs offline shuffle pretrain**：等量数据下，"先离线 shuffle 多
   domain pretrain → 静态部署"能否打过"online 顺序学"？

设计：**ONE Aurora online run，random init，sequential 2 轮 traffic（math → code →
commonsense → finance → chat → math → code → commonsense → finance → chat），全程
~250K serving requests**。Live AL 从 ~1.0 爬起，参考用户提供的"Per-Request AL"图。

详细方案见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。codex review prompt 见
[CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)。

## 当前进度

| Phase | 状态 | 备注 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ✅ 已完成 | aurora env (py3.12) + `_sglang` fork @ `0f2df937` + sglang.patch + Qwen3-4B HF cache 复用 |
| **Phase 0.5：两条 baseline 训练**（设计变更后重做）| ⏳ 待 sbatch | round1=每 domain 25K (125K total) + round1_2=每 domain 50K (250K total)，5 epoch each；并行 ~6h on 2×8 H200 |
| Phase 1：static refs bench（baseline × 5 eval）| ⏳ 待 | Phase 0.5 done 后 |
| Phase 2：smoke run | ⏳ 待 | Phase 1 done 后 |
| Phase 3：full sequential run | ⏳ 待 | smoke 通过后 |
| Phase 6：snapshot bench wave | ⏳ 待 | Phase 3 done 后 |
| Phase 7：analysis 出主图 | ⏳ 待 | Phase 6 done 后 |

> 设计变更纪录：原 plan 的 3 独立 Aurora run（chat/mixed/math init × 单 math traffic）
> 不能回答 sequential forgetting，已废弃。详见 EXPERIMENT_PLAN.md §9。

## 目录

```
experiments/Aurora-demo1/
├── EXPERIMENT_PLAN.md             # 实验方案
├── README.md                      # 本文件
├── CODEX_REVIEW_PROMPT.md         # 代码 review prompt
├── setup_aurora.sh                # Phase 0 vendor + env setup（不变）
├── preflight.sh                   # Phase 0 sanity（更新到 5 domain pool + 5 eval）
├── train_baseline.sh              # Phase 0.5：takes round1 | round1_2 arg, trains the corresponding offline-shuffle baseline
├── static_refs_bench.sh           # Phase 1：baseline × 5 eval bench
├── _run_aurora_core.sh            # Aurora run 共享 core（sequential traffic + scratch init + log level 2 sed-patch）
├── run_aurora_sequential.sh       # Phase 2/3：sequential run wrapper
├── snapshot_bench_wave.sh         # Phase 6：5 evals × all snapshots × 2 reps
├── tools/
│   ├── build_traffic_segments.py  # 把 5 个 onlinesd_<domain>_50k_with_resp.jsonl shuffle + 切 2×25K = 10 段
│   ├── parse_sglang_log.py        # SGLang request log → live AL CSV
│   ├── stable_id.py               # leakage 检查（hash 全 conversation）
│   ├── dump_run_meta.py           # 落 run_meta.json（含 traffic_seq / per_segment）
│   ├── ingest_event_log.py        # snapshot bench wave → frozen_eval_trajectory.csv
│   └── aggregate_static_refs.py   # static refs bench → static_refs.csv
├── analysis/
│   ├── sequential_trajectory.py   # 主图：live + frozen + 5 baseline + 10 段背景
│   ├── forgetting_metrics.py      # peak/return/forgetting/recovery + bootstrap CI
│   └── alpha_k_per_snapshot.py    # final snapshot 的 α₀..α₅
├── baseline_train_round1/         # Phase 0.5 round1 输出（125K shuffled）
├── baseline_train_round1_2/       # Phase 0.5 round1+round2 输出（250K shuffled）
├── checkpoints/                   # Aurora run 输出（sequential_seed42/checkpoints/...）
├── results/                       # bench cells / static_refs / run_meta / live_trace / timeline
├── figures/                       # 出图
├── logs/                          # SLURM stdout/stderr
└── vendor/aurora/                 # togethercomputer/aurora clone（gitignored）
```

## 立即下一步（按顺序提交即可）

### 0. 准备：scancel 旧的 Phase 0.5 残留 + 切 traffic

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# Phase 0.5 旧设计废弃；如还有跑着的 in-progress job 全部 scancel
squeue -u $USER -o "%.10i %.20j %.8T"
# 看到 aurora_train_init_dr 的全 scancel：
# scancel <jobid_mixed> <jobid_math>

# 切 traffic 段（无 GPU，~1 分钟）
python experiments/Aurora-demo1/tools/build_traffic_segments.py
ls experiments/Aurora-demo1/../../cache/dataset/aurora_segments/round{1,2}/
```

### 1. Phase 0.5：训练**两条** baseline（~6h 并行 / ~9h 串行）

两条 baseline 对应 online 走完 round1（125K）和 round2（250K）的数据曝光量。两节点
并行最优：

```bash
# baseline_round1_2 跑得久（~6h），扔 gpuh2001 满核满内存
sbatch --nodelist=gpuh2001 \
       experiments/Aurora-demo1/train_baseline.sh round1_2

# baseline_round1 跑得快（~3h），扔 gpuh2002 限核限内存（jhli 占了一部分）
sbatch --nodelist=gpuh2002 --cpus-per-task=24 --mem=800G \
       experiments/Aurora-demo1/train_baseline.sh round1

squeue -u $USER -o "%.10i %.20j %.8T %.10M %.6D %R"
```

完成后两个都得 COMPLETED：

```bash
sacct -j <jobid_r1>,<jobid_r1_2> --format=JobID,State,Elapsed,ExitCode
ls -d experiments/Aurora-demo1/baseline_train_round1/epoch_*_step_*
ls -d experiments/Aurora-demo1/baseline_train_round1_2/epoch_*_step_*
```

### 2. Phase 1：bench baseline 在 5 个 eval 上（~30 分钟）

```bash
sbatch experiments/Aurora-demo1/static_refs_bench.sh
# 完成后:
cat experiments/Aurora-demo1/results/static_refs/static_refs.csv
# 把这张表贴回来，看 baseline 的 5 个 AL 数字合理性
```

### 3. Phase 2：smoke run（~1h，10 段 × 1K request）

**必跑**，验证 sequential traffic + scratch init + log level 2 sed-patch + 全管道：

```bash
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42
# 等 ~1h，然后:
ls -d experiments/Aurora-demo1/checkpoints/sequential_smoke_seed42_*/checkpoints/*/
cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/traffic_timeline.csv
grep -E 'spec_accept_length|loss' "$(cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/sglang_log_path.txt 2>/dev/null | tail -1)" | head -30
```

通过判据（必须全部 pass）：
- 至少 5 个 snapshot 落到 `checkpoints/<run>/checkpoints/<sub>/config.json`
- traffic_timeline.csv 有 10 行（10 段都跑完）
- SGLang log 中能 grep 到 `accept_length=` 字段（log level 2 patch 生效）
- live AL trace 起点 ~1.0，第一段（math）末尾爬到 ≥1.5

### 4. Phase 3：full sequential run（~4h）

```bash
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

如要 force 覆盖已有 output_dir（除非很确定，否则别用）：
```bash
sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

### 5. Phase 6：snapshot bench wave（~3.3h）

```bash
sbatch experiments/Aurora-demo1/snapshot_bench_wave.sh
```

### 6. Phase 7：analysis 出主图（登录节点，~10 min）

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

## 时间预算

| Phase | 时长 |
|---|---|
| 0.5 baseline 训练 | ~6h 并行 / ~9h 串行 |
| 1 static refs bench | ~30 min |
| 2 smoke | ~1h |
| 3 full sequential | ~4h |
| 6 snapshot bench wave | ~3.3h |
| 7 analysis | ~10 min |
| **N=1 合计** | **~17h** |

## 数据流

```
cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl  (5 files, 50K each)
        │
        ├─→ build_traffic_segments.py
        │      └─→ aurora_segments/round{1,2}/{chat,code,...}.jsonl  (10 files)
        │             └─→ run_aurora_sequential.sh sequential traffic driver
        │
        └─→ train_baseline.sh
               └─→ aurora_baseline_5x50k_shuffled.jsonl
                      └─→ baseline_train/epoch_5_step_<final>/   (the offline reference draft)

cache/dataset/onlinesd_eval_<domain>.jsonl  (5 files)
        │
        ├─→ static_refs_bench.sh   (baseline × 5 eval) ──→ static_refs.csv
        └─→ snapshot_bench_wave.sh (~50 snap × 5 eval × 2 rep) ──→ frozen_eval_trajectory.csv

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

## Findings

跑完后回填。建议结构：

- 主图发现的 **catastrophic forgetting 强度**（每个 domain 的 forgetting 量化）
- **online vs baseline ceiling** 比较结论（哪个 domain 上 online 赢 / 输）
- **recovery rate**：round2 重训能否回到 round1 peak
- 下一步算法改进入口（replay buffer / EWC / 多 domain shuffle online buffer 等）

## 给师兄的问题

`EXPERIMENT_PLAN.md §9` 列了 1 个仍未确认的问题（snapshot dump 子目录命名格式）。
smoke run 第一次成功后能直接看到答案，不阻塞实验启动。
