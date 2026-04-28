# Aurora-demo1

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个问题：

1. **Catastrophic forgetting**：sequential domain shift 下，trainer 在某 domain 学到
   的能力，切走再切回时 AL 能恢复多少？
2. **Online vs offline shuffle pretrain**：同数据量下，online sequential 训出来的
   draft 能否打过 offline shuffle pretrain 的 static draft？

**实验设计**：
- 一次 Aurora online run：random init draft + 1K bootstrap seed，traffic 按
  math → code → commonsense → finance → chat × 2 轮，每段 24K serving requests
  （总 240K）
- 两条 offline shuffle baseline：用 online 看过的同一批样本（120K / 240K），
  shuffle 后 offline pretrain
- 主图：x = request index（0–240K），叠 live training 曲线 + frozen-checkpoint
  eval 横线 + 10 条 baseline 静态参考线（2 baselines × 5 evals）

详细方案见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。codex review prompt 见
[CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)。

**新 session 入口**：从下面的 "当前进度" 表看哪个 Phase 是 🚀 RUNNING / ⏳ pending，
然后到 "立即下一步" 那节找对应命令。代码 issue → CODEX_REVIEW_PROMPT.md 让
codex 跑一轮再决定要不要改。

## 当前进度（2026-04-28）

| Phase | 状态 | 备注 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ✅ 已完成 | aurora env (py3.12) + `_sglang` fork @ `0f2df937` + sglang.patch + Qwen3-4B HF cache 复用 |
| Phase 0.5a：build_traffic_segments.py | ✅ 已完成 | 10 segments（5 domain × 2 round × 24K）+ baseline_round1.jsonl (120K) + baseline_round1_2.jsonl (240K) + bootstrap_seed_1k.jsonl |
| **Phase 0.5b：两条 baseline 训练** | 🚀 **运行中** | jobs 81189 (round1_2 on gpuh2001) + 81190 (round1 on gpuh2002)，并行 ~6h |
| Phase 1：static refs bench（2 baselines × 5 eval）| ⏳ 待 | Phase 0.5 done 后；~30 min |
| Phase 2：smoke run（10 段 × 1K 请求）| ⏳ 待 | Phase 1 done 后；~1h |
| Phase 3：full sequential run（10 × 24K = 240K 请求）| ⏳ 待 | smoke 通过后；~3.5h |
| Phase 6：snapshot bench wave（~50 snapshot × 5 eval × 2 rep = 500 cells）| ⏳ 待 | Phase 3 done 后；~3.3h |
| Phase 7：analysis 出主图 | ⏳ 待 | Phase 6 done 后；~10 min |

**设计**：random init draft + 1K bootstrap seed + sequential 2-轮 traffic（math →
code → commonsense → finance → chat × 2，每段 24K）VS 两条 offline-shuffle 静态
baseline（120K + 240K，严格匹配 online 的数据曝光量）。详见
[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。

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
│   ├── build_traffic_segments.py  # 把 5 个 onlinesd_<domain>_50k_with_resp.jsonl shuffle + 切 2×24K = 10 段
│   ├── parse_sglang_log.py        # SGLang request log → live AL CSV
│   ├── stable_id.py               # leakage 检查（hash 全 conversation）
│   ├── dump_run_meta.py           # 落 run_meta.json（含 traffic_seq / per_segment）
│   ├── ingest_event_log.py        # snapshot bench wave → frozen_eval_trajectory.csv
│   └── aggregate_static_refs.py   # static refs bench → static_refs.csv
├── analysis/
│   ├── sequential_trajectory.py   # 主图：live + frozen + 5 baseline + 10 段背景
│   ├── forgetting_metrics.py      # peak/return/forgetting/recovery + bootstrap CI
│   └── alpha_k_per_snapshot.py    # final snapshot 的 α₀..α₅
├── baseline_train_round1/         # Phase 0.5 round1 输出（120K shuffled）
├── baseline_train_round1_2/       # Phase 0.5 round1+round2 输出（240K shuffled）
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
```

### 0. Phase 0.5a：切 traffic segments（已完成）

```bash
python experiments/Aurora-demo1/tools/build_traffic_segments.py
ls cache/dataset/aurora_segments/round{1,2}/
ls -lh cache/dataset/aurora_baseline_round1*_shuffled.jsonl cache/dataset/aurora_bootstrap_seed_1k.jsonl
```

期望 5 × 2 = 10 个 24K segment + 120K baseline-1 + 240K baseline-2 + 1K bootstrap。

### 1. Phase 0.5b：训练**两条** baseline（运行中 / ~6h 并行）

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
- SGLang log 中能 grep 到 `spec_accept_length` 字段（log level 2 patch 生效）
- live AL trace 起点 ~1.0，第一段（math）末尾爬到 ≥1.5

### 4. Phase 3：full sequential run（~3.5h）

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
