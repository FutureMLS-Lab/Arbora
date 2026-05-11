# Aurora-demo1 — Sequential domain shift & online speculator forgetting

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化 sequential domain shift 下的 forgetting。EMNLP
submission（投稿目标 2026-05-02 确认）。

**Paper truth source**：`Outline.md`。本 README 主要跟 phase tracking、命令、bug
沉淀；所有结果数字 / figure 路径 / per-experiment finding 都以 `Outline.md` §5
为准；冲突时 Outline 胜。

**新 session 入口**：
1. 读 `AGENTS.md` §0（项目状态、SSH、conda、commit format）
2. 读 `Outline.md`（paper 结构 + 量化结果）
3. 看下面"当前进度"表 → 找需要的命令小节

---

## 当前进度（2026-05-10）

| Phase | 状态 | 备注 |
|---|---|---|
| 0：setup_aurora.sh + preflight | ✅ | aurora env (py3.12) + `_sglang` fork @ `0f2df937` |
| 0.5a：build_traffic_segments | ✅ | 10 segments (5 dom × 2 round × 24K) + baselines + 1K bootstrap |
| 0.5b：两条 baseline pretrain (5 ep) | ✅ | round1: `epoch_4_step_37500` (job 81190, 2h17m) / round1_2: `epoch_4_step_75000` (81189, 4h35m) |
| 1：static refs bench (2 × 5 = 10 cells) | ✅ | job 81279。round1_2 在 5/5 domain 反低于 round1 |
| 0.5b-bis / 1-bis：round1_2 续训 5→8 ep + 重测 | ✅ | jobs 81299 / 81366。仍 4/5 domain 低于 round1 → 主图只画 baseline_round1 |
| 2：smoke (10 × 1K) | ✅ | 经多轮 startup bug 修复后通过（详见 §5 startup bug 表） |
| 3a：sequential_seed42 (10 × 24K = 240K) | ✅ | job 81622 / gpuh2001 / 9.58h |
| 3b：shuffled_seed42 | ✅ | job 82186 / gpuh2002 / 10.12h |
| 4-5：PER_SEGMENT scaling | 🟦 split-out | Phase 4/5 figures 已存档（不进 forgetting paper） |
| 6 (变体) full：codetwice / 4round | ✅ | jobs 83542 (codetwice 6h) / 83541 (4round 18h22m) |
| 6 (变体) DCP→HF convert | ✅ | `tools/patch_eagle3_hf.py`（绕开 vendor t2d/d2t bug，详见 §4） |
| 6 (变体) bench wave (codetwice + 4round) | ✅ | jobs 83828 / 83989 / 360 + 1200 cells |
| **Fig 15 决定性对比图** | ✅ | `figures/phase6_anchor_isolation_comparison.png`：codetwice −0.022 vs 4round −0.388 = **18× \|drop\| ratio** |
| Cross-seed seed=43 (codetwice + 4round + sequential + shuffled) | ✅ | jobs 84541-84833。ratio **16.5×** (vs seed=42 18×) |
| Phase 7 Llama-3.1-8B (sequential / codetwice / 4round) | ✅ | jobs 86046 / 90438 / 90439 / etc。Fig 15-Llama \|Δ\| = 2.5× Qwen |
| Phase 7 Llama 4round bench wave (8 missing ckpts iter_56501-60001) | ✅ 5/10 | 93894 失败 (49 ckpts unpatched) → patch_eagle3_hf.py 修完 → 94129 跑 80 cell 全 exit=0，trajectory CSV 1200/1200 rows 完整，Fig 22 已 refresh |
| Per-layer Frobenius (§7.1) + throughput cost bars (§7.2) + engineering ablation (§7.3) | ✅ | refresh after sign-flip |
| Sign convention sweep | ✅ 5/10 | drop = next − prev (drop < 0 = forgot) 整套 sweep 完成；Fig 15 / 15-Llama / 15-bis / 36 + all 4round drops *_pct_1.csv 全部 refresh |
| Independent paper audit (REVIEW_PROMPT.md → REVIEW_REPORT.md) | ✅ 5/10 | 2 BLOCKER + 4 MAJOR + 5 MINOR；BLOCKER + MAJOR 全部修完 |
| **Phase 8 MoS specialist data 重采样** | ✅ 5/10 | `tools/build_specialist_data.py`：HF source seed=42 shuffle [50K:74K] 切片，与 §4.2 240K bench 不重叠。chat 23997 / code 24000 / cs 24000 / **finance 18712** (HF source 上限) / math 24000 = total 114709 reqs |
| Phase 8 MoS response generation (specialists + b2_mix) | 🏃 RUNNING | jobs **94123** (specialists, 5×24K，gpuh2002，5/10 03:36 启动) + **94125** (b2_mix 115K，PENDING) |
| Phase 8 MoS specialist + B2 training (SpecForge offline) | ✅ 5/11 | 5 specialist (~25min/each) + b2_mix (78min) 全 epoch_2_step_*/{config,safetensors} 落盘，verify_specialist_training.py 6/6 OK |
| Phase 8 MoS-Oracle bench (94640) | ✅ 5/11 19:47 | 20 cells, **OVERALL mean AL = 2.83** (math 4.04 / code 2.71 / cs 2.81 / fin 2.29 / chat 2.27, **raw SGLang scale**)。VS B1 §4.2 R2 live-AL 2.38 高 **+0.45 on 5/5 domains** (+0.37 to +0.56 each)。Independent audit + V2 audit 确认这是真实 mitigation 信号，aggregate.csv 里的低值是 `-1.0` over-correction（已在 plot + Outline 修正，详 `REVIEW_REPORT_MOS.md` + `REVIEW_REPORT_MOS_V2.md`） |
| Phase 8 B2 frozen-pretrained-on-all bench (94641) | 🏃 RUNNING | 20 cells × 3 wave，ETA ~17-20:00 5/12 |
| Phase 8 finalize (94781) | ⏸ Dependency afterany:94640:94641 | 自动 aggregate + plot 当 b2 完成 |

详细数字、figure 路径、per-experiment finding 全部在 `Outline.md` §5。本表只跟踪
SLURM job 状态。

---

## 1. 实验设计（一图回答两个问题）

ONE Aurora online run（random-init draft + 1K bootstrap + sequential 2-轮 traffic）
对 TWO offline-shuffle 静态 baseline（120K + 240K，匹配 online 数据曝光量）。

主图：x = request index（0 → 240K），叠：
- **Live training 曲线**：SGLang per-request log
- **Frozen-checkpoint eval 横线**：选代表 ckpt × 5 domain
- **Offline shuffle baseline 横线**：仅 baseline-1 × 5 domain（baseline-2 8 epoch 续训后仍 4/5 domain 低于 baseline-1，作 secondary finding）

### 1.1 控制变量

Aurora trainer 是 "offline dataset dispatch + online callback" 双源训练，
`dataset.train_data_path` 必须非空：

- **Random-init draft**：`unset DRAFT_MODEL` → trainer 从 `draft_config.json` 现造
- **Bootstrap seed = `aurora_bootstrap_seed_1k.jsonl`**（1K，几分钟跑完）：仅供
  trainer 启动时的 offline dispatch 路径
- **Sequential traffic via SGLang callback**：10 段 × 24K = 240K，按 math → code
  → commonsense → finance → chat × 2 轮顺序切。round1=`pool[0:24K]`,
  round2=`pool[24K:48K]`

### 1.2 Baseline 设计

| 参考线 | 数据 | 对应 online 时间点 |
|---|---|---|
| baseline_round1（120K shuffled）| round1 五 domain cat'd shuffled | online round 1 末 |
| baseline_round1_2（240K shuffled）| round1 + round2 全部 cat'd shuffled | online round 2 末 |

baseline-1 在主图上以水平虚线画出。baseline-2 8 epoch 续训后仍未整体超过
baseline-1 → 仅作 secondary finding（详见 §6）。

### 1.3 硬约束

- **Architecture**：draft_config 用 Aurora 的（hidden=2560, heads=20/4）。demo2 默认
  32/8 头 ckpt 不能用
- **Spec config**：(BS=1, num_steps=5, topk=1, num_draft_tokens=6) → bench
  config-list `"1,5,1,6"`
- **Traffic data**：`export DATASET=...` 覆盖 Aurora 默认 `merged_train_data.jsonl`，
  否则实验失效
- **AL floor=0**：trainer convention（不含 bonus token）；frozen-eval 原始 SGLang
  值已减 1 转成 trainer 约定（详见 §7）

### 1.4 Conda env

两套 env，用错 `ModuleNotFoundError`。详细见 `AGENTS.md` §0.7。判断规则：脚本入口
import `aurora.*` / `_sglang` → `aurora` env；其它 → `specforge` env。

| 步骤 | env |
|---|---|
| Aurora 训练（脚本内自动 activate） | aurora |
| `tools/convert_to_hf.py` 或 `tools/patch_eagle3_hf.py`（DCP→HF） | aurora |
| 所有 analysis / 出图 / `benchmarks/bench_eagle3.py` | specforge |
| Cluster ad-hoc git/sbatch/squeue | specforge |

---

## 2. 目录结构

```
experiments/Aurora-demo1/
├── README.md                     # 本文件（phase 跟踪 + 命令 + bug 沉淀）
├── Outline.md                    # paper 大纲 + 完整 figure 索引（truth source）
├── setup_aurora.sh               # Phase 0 vendor + env setup
├── preflight.sh                  # Phase 0 sanity
├── train_baseline.sh             # Phase 0.5
├── static_refs_bench.sh          # Phase 1
├── _run_aurora_core.sh           # Aurora run 共享 core
├── run_aurora_sequential.sh      # Phase 2/3 wrapper
├── run_phase6_codetwice.sh       # Phase 6 codetwice
├── run_phase6_4round_codereuse.sh# Phase 6 4round
├── snapshot_bench_wave.sh        # generic bench wave
├── snapshot_bench_phase6_*.sh    # Phase 6 变体专用 bench wave
├── tools/
│   ├── build_traffic_segments.py
│   ├── parse_sglang_log.py       # SGLang log → live AL CSV
│   ├── patch_eagle3_hf.py        # DCP → HF（绕开 vendor convert bug，§4）
│   ├── ingest_event_log.py       # bench wave → frozen_eval_trajectory.csv
│   ├── monitor_aurora_run.py     # 只读进度监控
│   ├── doctor_aurora_demo1.py    # 一键体检 + 冗余清理建议
│   ├── verify_runsh_patch.py     # vendor run.sh patch 验证
│   └── track_sequential_job.py   # SLURM 视角只读状态检查
├── analysis/
│   ├── al_segment_bins.py                  # segment 内 AL 分桶
│   ├── live_al_round_drops_4round.py       # 4round live-AL drops
│   ├── start_al_round_progression_4round.py# 5 domain × 3 window × 4 round
│   ├── compare_codetwice_vs_4round_anchor.py # Fig 15 决定性对比
│   ├── forgetting_metrics_4round.py        # 4-round occurrence-based metrics
│   ├── frozen_eval_trajectory.py           # bench wave → trajectory plots
│   ├── plot_AL_vs_requests.py
│   ├── plot_phase3_results.py
│   ├── compare_runs.py
│   └── sequential_trajectory.py            # 主图 (legacy 2-round)
├── checkpoints/, results/, figures/, logs/, vendor/aurora/  (gitignored except figures/)
```

---

## 3. 常用命令速查

### 3.1 进度监控（只读，读 `traffic_timeline_live.csv`）

```bash
# 直接锁定 jobid（推荐 — 避免选到上一轮残留 dir）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --job-id <JOBID> --watch 30

# 或一次性快照
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --run-dir experiments/Aurora-demo1/results/<run_tag>
```

`monitor_aurora_run.py` 输出 PHASE / SEGMENTS / HANG?，读 `traffic_timeline_live.csv`
（在 `_run_aurora_core.sh::run_aurora_core` 第一步就建立）。

### 3.2 一键体检 + 冗余清理建议

```bash
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py --repo-root "$(git rev-parse --show-toplevel)"
```

依次跑：所有 `*.sh` 的 `bash -n`、`tools/`+`analysis/` 全量 `py_compile`、
`verify_runsh_patch.py`、最后输出建议删除的冗余文件 `rm` 命令（只打印不删）。

### 3.3 跨 run 对比 + 主图（Phase 3）

```bash
RUN=experiments/Aurora-demo1/results/sequential_seed42
SGLANG_LOG=$(cat "$RUN/sglang_log_path.txt")

python experiments/Aurora-demo1/tools/parse_sglang_log.py \
    --log "$SGLANG_LOG" --out "$RUN/live_trace.csv" --fallback-mtime

python experiments/Aurora-demo1/analysis/plot_phase3_results.py "$RUN"
python experiments/Aurora-demo1/analysis/compare_runs.py \
    --runs sequential_seed42 shuffled_seed42 \
    --out experiments/Aurora-demo1/figures/comparison_runs
```

### 3.4 Phase 6 变体启动

```bash
# Smoke 验证
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh smoke 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh smoke 42

# Full：codetwice 6 × 24K = 144K req ~6h；4round 20 × 24K = 480K req ~18-30h
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 42

# Cross-seed seed=43（已跑）
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 43
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 43
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 43
AURORA_SEGMENTS_DIR=cache/dataset/aurora_segments_shuffled RUN_NAME=shuffled \
    sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 43
```

TRAFFIC_SEQ：

```
# phase6_codetwice (6 段)
round1/math round1/code round1/code round1/commonsense round1/finance round1/chat

# phase6_4round_codereuse (20 段)
round1/math round1/code round1/commonsense round1/finance round1/chat \
round2/math round1/code round2/commonsense round2/finance round2/chat \
round1/math round1/code round1/commonsense round1/finance round1/chat \
round2/math round1/code round2/commonsense round2/finance round2/chat
```

所有 code 槽都是 `round1/code` (anchor，4 次 byte-identical)；md5 验证 +
`--no-shuffle` + `--temperature 0` → byte-identical 输入。

### 3.5 Phase 6 bench wave（DCP → HF → bench → 出图）

**前置：DCP → HF convert**（必须用 `patch_eagle3_hf.py`，**不要**用 vendor
`convert_to_hf.py` — 详见 §4）：

```bash
conda activate aurora    # DCP 读 API 在 aurora env

# 单 ckpt（debug）
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --iter-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42/checkpoints/iter_0000501

# 全量 run（每 ckpt ~20s；36 ckpts ≈ 12 min）。-f 强制重做
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42
```

期望产物：`iter_xxx/hf/{config.json, model.safetensors}`（draft_vocab_size=32000，
含 t2d/d2t）。**别 pipe 到 `tail`**（buffer 卡住，看着像挂了）。

**Bench wave**（先清旧 failures.log）：

```bash
rm -f experiments/Aurora-demo1/results/failures.log
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh
```

资源/时长：72 cores / 1200G / `--gres=gpu:8`。Wave avg ~17 min（限于 400-prompt
cell）。实测：codetwice 360 cells / 45 waves = **9h09m** (job 83828) → `--time=20:00:00`
仍预留宽裕；4round 1200 cells / 150 waves = **30h+** (job 83989) → `--time=60:00:00`。

监控（启动后 ~5min 看 first wave 是否健康）：

```bash
JOB=<bench job id>
SBLOG=experiments/Aurora-demo1/logs/snapshot_bench_phase6_codetwice_${JOB}.log
grep "Wave done" $SBLOG | head -3
ls -la experiments/Aurora-demo1/results/failures.log 2>/dev/null  # 没文件 = 没 fail
```

第一 wave 全 fail（failures.log 出现 8 行）→ 立即 `scancel` 不浪费 GPU。

### 3.6 分析 pipeline（live AL + frozen-eval）

```bash
RUN=experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42

# (1) segment 内分桶（pct + reqs 两套）
python experiments/Aurora-demo1/analysis/al_segment_bins.py \
    --results-dir $RUN --bin-pct 1 --bin-reqs 1000 \
    --out-csv $RUN/al_segment_bins.csv \
    --out-plot-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/al_segment_bins

# (2) 4round live-AL drops（5 × 3）
python experiments/Aurora-demo1/analysis/live_al_round_drops_4round.py \
    --csv $RUN/al_segment_bins.csv \
    --out-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/live_al_round_drops_4round

# (3) start AL × 4 round saturating
python experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py \
    --results-dir $RUN \
    --out-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/start_al_round_progression

# (4) Fig 15 决定性对比图
python experiments/Aurora-demo1/analysis/compare_codetwice_vs_4round_anchor.py \
    --codetwice-csv experiments/Aurora-demo1/results/phase6_codetwice_seed42/al_segment_bins.csv \
    --fourround-csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
    --out experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png

# (5) frozen-eval trajectory（bench wave 完成后）
python experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_4round_codereuse.csv \
    --timeline-csv $RUN/traffic_timeline.csv \
    --out-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/frozen_eval_trajectory

# (6) 4round forgetting metrics（occurrence-based round indexing）
python experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_4round_codereuse.csv \
    --timeline-csv $RUN/traffic_timeline.csv \
    --out experiments/Aurora-demo1/figures/$(basename $RUN)/forgetting_metrics_4round.md
```

### 3.7 Run backup recipe（完成的 run）

```bash
for RUN in sequential_seed42 shuffled_seed42 phase6_codetwice_seed42 phase6_4round_codereuse_seed42; do
  TS=$(date +%Y%m%d_%H%M%S)
  BD=experiments/Aurora-demo1/results/${RUN}_FINAL_$TS
  SRC=experiments/Aurora-demo1/results/$RUN
  [[ -d "$SRC" ]] || continue
  mkdir -p "$BD"
  cp "$SRC/traffic_timeline.csv" "$BD/"
  cp "$SRC/run_meta.json"        "$BD/" 2>/dev/null
  [[ -f "$SRC/acc_len_per_step.tsv" ]] && cp "$SRC/acc_len_per_step.tsv" "$BD/"
done
```

`acc_len_per_step.tsv` 由 `_run_aurora_core.sh` cleanup 阶段自动抽（2026-04-30
起）；`results/<run>/trainer_log_path.txt` 是 trainer log 路径的单一来源。

---

## 4. 命名约定 + 关键 gotchas

### 4.1 RUN_NAME 不要带 `_seed42` 后缀

`_run_aurora_core.sh` 里 `run_tag="${RUN_NAME}_seed${SEED}"` 自动追加 `_seed<S>`。
**RUN_NAME 不要自带 `_seed42` 后缀**，否则 run_tag 出现 `*_seed42_seed42` 双后缀。

2026-04-29 第一次提 4a/4b 用了 `RUN_NAME=phase4_extreme_seed42` 导致 82678/82679
两个 run 的 dir 名是 `phase4_*_seed42_seed42`——data 没事，路径丑。修：以后 RUN_NAME
只写 base（`phase4_extreme`），seed 让脚本自己拼。

### 4.2 DCP → HF：必须用 `patch_eagle3_hf.py`，不能用 vendor `convert_to_hf.py`

Aurora 自带的 `vendor/aurora/tools/convert_to_hf.py` 在 **no-prune 模式**下两个 bug，
对我们这个 EAGLE3 vocab-pruning（draft_vocab_size=32000，target=151936）训练**不能用**：

1. **drop t2d/d2t**（line 189-190 显式 `continue` 跳过）—— 这俩是 32000-pruned-draft
   ↔ 151936-target 的双向映射表，SGLang 装载必需
2. **mis-set draft_vocab_size = vocab_size = 151936**（line 212）—— 应该是 32000

结果：bench wave 起来后所有 cell `AssertionError: self.org_vocab_size=151936 ...
loaded_weight.shape[output_dim]=32000`。job 83793 烧了 3.4h GPU 才发现。

正解：`tools/patch_eagle3_hf.py` 从 DCP 直接读全部 16 个 key（含 t2d/d2t），strip
`model_state.model.draft_model.` 前缀，cast bfloat16，写 `draft_vocab_size=32000`
config。idempotency check 用 safetensors header 看 t2d/d2t 是否已在。

### 4.3 SBATCH log vs trainer log

| 文件 | 内容 | 怎么找 |
|---|---|---|
| **SBATCH log** `logs/aurora_<run_tag_base>_<jobid>.log` | orchestration：`[traffic] segment N`, `segment N done` | 按 jobid 拼路径，**别用 glob `_*.log`** |
| **trainer log** `logs/aurora_<run_tag>_trainer.log` | per-step `acc=X, acc_len=Y` 行 | `cat results/<run>/trainer_log_path.txt` 一锤定音 |

注意 `<run_tag_base>`（`phase6_4round_codereuse`）vs `<run_tag>`
（`phase6_4round_codereuse_seed42`）不同。变量大小写易混：
- `LOG_FILE`（全大写，**export**给 patched run.sh）= trainer log 路径
- `$log_file`（小写 local）= wrapper 自己的 SBATCH log 路径

所有分析脚本只吃 trainer log（`LOG_FILE`），通过 `trainer_log_path.txt` 一锤定音；
或读 cleanup 阶段抽好的 `acc_len_per_step.tsv`。

### 4.4 Bench script 限制

- **glob 写死**为 `phase6_codetwice_seed*` / `phase6_4round_codereuse_seed*`。改
  RUN_NAME 后缀（如 `phase6_codetwice_v2`）需同步改 bench 脚本 line 60
- **`*smoke* continue` fallback**：循环开头的 `case` 兜底跳过 smoke runs
- **SBATCH 资源**：`72 cores / 1200G / --gres=gpu:8`（commit `e86255c`）。h2002
  被占时也能在 h2001 落地；老的 `192c/1900G` 单 user 拿不到那么多 core 会无限 PD

### 4.5 `0-match` 的 cleanup 行为

`_run_aurora_core.sh` cleanup 阶段 `grep -E 'acc=...' "$LOG_FILE" | nl > acc_tsv ||
true` 有 `|| true` 兜底。0-match 结果是空 tsv + stderr WARN，整体 SBATCH job 仍
exit 0。任何 acc_len 行真的没产生（trainer crash 早期）才 0-match。

---

## 5. 事故记录 / Bug fix table

### 5.1 Aurora run startup（Phase 2 smoke 阶段长串 startup bug）

`_run_aurora_core.sh` 已把这些路径全堵上：

| Job | Symptom | Root cause | Fix |
|---|---|---|---|
| 81393 | `8.8.8.8` IP 探测失败 | GPU 节点离线 | LOCAL_IP 改 `hostname -I` 多备选 |
| 81403/14/15/16 | patch 语法/verify 失败 | sed/python rewrite 漏命中 | `_patch_aurora_runsh` 严格化 + `verify_runsh_patch.py` |
| 81418 | Ray head 端口落入 worker port 范围 | range 规划错 | Ray worker port range 收窄独立区间 |
| 81419 | `SCRIPT_DIR/config.yaml` 指错路径 | patched run.sh 放在 cache 下 | patched run.sh 放回 vendor 边上 |
| 81427 | `LOCAL_IP=127.0.0.1` 与 Ray live IP 不一致 | LOCAL_IP 选错 | 优先选 `172.16.*` / `192.168.*` |
| 81428 | Qwen3-4B 不完整 cache + Mooncake 缺 conda libstdc++ | repo cache 缺 shard / 子进程拿系统 libstdc++ | 显式 HF snapshot path + `LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...` |
| 81430 | SGLang bind 34300 失败 | Ray worker 端口占了 SGLang port | `--min-worker-port`/`--max-worker-port` 限 Ray worker range |
| 81433 | `RAY_WORKER_MIN_PORT=83300` 超 65535 | port_seed 算法错 | `_pick_free_port_range` 收窄到合法区间 |
| 81434 | callback `/health` 600s 没起来 | 默认 wait 偏小 | `AURORA_CALLBACK_MAX_WAIT`/`AURORA_SGLANG_MAX_WAIT` 可配置（建议 2400s） |
| 81502 | smoke 通过 | — | 全部 fix 后第一个 smoke 完整跑过 10 段 |

### 5.2 Phase 3 / 6 期间已修的 bug

| # | Bug | Symptom | Fix |
|---|-----|---------|-----|
| 1 | Stale artifacts protection | `FATAL: rerun would mix old+new` | 2026-05-01 起 smart auto-FORCE：上次 run 不完整 → 自动 archive；完整完成 → 仍要 `FORCE=1` |
| 2 | 8h 时限 | run 16h，slurm 8h 默认上限被 kill | `--time=72:00:00`（cluster cap = 3 天） |
| 3 | `SGLANG_GPUS=4` 误用 | `CUDA error: invalid device ordinal` | `SGLANG_GPUS` 是 `CUDA_VISIBLE_DEVICES` 值，不是数量 |
| 4 | Per-segment timeout 30 min | full PER_SEG=24K 段长 ~57 min → exit=124。phase6_4round 第一次提交 (83528) 踩此坑 | `_run_aurora_core.sh` 默认改 14400s（commit `e0839a0`） |
| 5 | Ray dashboard_agent_http 52365 collision | `worker_ports trying to use port 52365` | `_run_aurora_core.sh` patch 跳过含 52365 的 range |
| 6 | Mooncake 端口被占 | `bind 56210: Address already in use` → mooncake self-shutdown | 重提（不同 jobid → 不同 port_seed） |
| 7 | trainer step → segment 映射错 | 早期 ~26% 步错归到隔壁 domain | timestamp-based 映射（commit `bf3e698`） |
| 8 | DP=2 trainer log rank duplicated TSV | 每步两行同时间戳 → fig 01 数据延伸到 2× 步数 | dedupe（commit `018458c`） |
| 9 | summary.txt path bug | 多 run summary 互相覆盖 | 写到 `figures/<run>/`（commit `ad12974`） |
| 10 | Bench wave `--time` 估算偏小 | 老注释 "3 min/wave" 基于旧 EVAL_N，实测 ~17 min/wave | codetwice=20h / 4round=60h（详见 §3.5） |
| 11 | DP=2 vendor convert_to_hf no-prune mode 双 bug | 见 §4.2 | `tools/patch_eagle3_hf.py` |
| 12 | seed=43 shuffled (84544) seg 6 cache-flush race | SGLang `scheduler_update_weights_mixin.py:72` `AssertionError: Cache flush failed after updating weights`，`update_weights` 与 in-flight request 的 `cache_flush` 竞争 | race 在 retry (84833) 未复发，10/10 segments exit=0；route-1 fork patch 文档化为 fallback（见 §5.2.1） |
| 13 | Frozen-eval ckpt→seg 映射 even-split heuristic 错 17% | 早期 `frozen_eval_trajectory.py` 按 ckpt index 等分推 segment，trainer step rate 跨 domain 不均 → segment 边界附近 ~17% ckpt 错归 | timeline-based 映射：用 `traffic_timeline.csv` 的 `(start_unix, end_unix)` 与 ckpt mtime 二分定位（commit `e3c6c99`） |
| 14 | Pre-commit + shebang executable bit | 20 个带 shebang 的脚本未 `chmod +x` → CI hook `check-shebang-scripts-are-executable` 在大 PR 阶段集体报错 | `chmod +x` 全部（commit `8c16d5e`）；lesson：大 PR push 前先 `pre-commit run --all-files`，避免 CI 阶段才发现 |

### 5.2.1 SGLang weight-update cache-flush race — 处理状态

Job 84544 失败模式：seg 6 trainer 推送新权重，SGLang scheduler 调用
`scheduler_update_weights_mixin.update_weights` → `cache_flush`，但 KV cache 仍持有
in-flight request（`#running-req: 1`），触发 `AssertionError`。84833 重提（同 commit、
不同 jobid → 不同 port_seed / 时序窗口）通过，race 未复发——窗口窄、非确定性。

**当前策略**：监测，不主动 patch。复现率经验上低（4/4 cross-seed 中 1 次首发失败、retry 即过）。

**Deferred — 若再次复发**（按优先级 fallback；当前不实施）：route-1 root-cause patch
（fork `vendor/aurora/_sglang` 在 `update_weights` 前 drain in-flight request）；
route-2 trainer-side `pause-serving` 协议；route-3 scheduler 端 bounded retry。

### 5.3 已经被否的假设（避免重跑）

- **lr=3e-5 ablation**：lower lr → 学得更慢，**不**改善稳定性。smoke 里看到的"震荡"
  是正常 stochastic noise。结论：保持 `lr=1e-4`
- **trainer DP=4（8-GPU full）**：调试期间风险太高，未尝试
- **revert `13d8c6b`**："从 AL 跌幅检测段边界"实验性改动；residual 比 timestamp-based
  大 10× → 回滚
- **Per-token α_k metric**：原计划用 bench wave 输出每 K-th 位置的 accept rate
  ([0,1] per pos) 做细粒度 ablation。本轮没跑——live-AL drop + frozen-eval AL 已经
  够覆盖 RQ1/2/3，α_k 收益边际，不进 paper。Outline §4.3 metrics 表已对应去掉这一行。

---

## 6. Findings（README-local，纯数字 / 反 conventional）

> **本节只放 README-local 的反常发现 + setup-relevant 数字**。Paper-grade
> findings 全在 `Outline.md` §5-§6。

### 6.1 Phase 1：5-epoch 反直觉

baseline_round1_2 (240K shuffled) 在 5/5 eval domain 上 AL **反低于** baseline_round1
(120K shuffled) 0.03–0.12（详见 below 表）。

| domain | round1 (5ep) | round1_2 (5ep) | round1_2 (8ep, job 81366) | Δ8ep − round1_5ep |
|---|---:|---:|---:|---:|
| chat | 2.32 | 2.26 | 2.275 | -0.05 |
| code | 2.58 | 2.58 | 2.612 | +0.03 |
| commonsense | 2.34 | 2.31 | 2.329 | -0.01 |
| finance | 2.29 | 2.22 | 2.252 | -0.03 |
| math | 3.60 | 3.48 | 3.520 | -0.08 |

排除：data shuffle bug ❌、DataLoader 不 shuffle ❌、bench config 不一致 ❌、draft
load 失败 ❌。候选解释：N=200 prompts × 1 rep 噪声 / 240K 在 5 epoch 下欠训 / 真发现
"more shuffle data 不一定 helps"。

判定：续训到 8 epoch 后仅 code 一项超过，4/5 domain 仍低 → **主图只画
baseline_round1，baseline_round1_2 作 secondary finding**。

### 6.2 Phase 4 / 5：Scylla data-axis split-out

5/5 domain 三点 PER_SEGMENT log-linear 拟合 R² ≥ 0.97，slope b ∈ [0.64, 1.26]。
**Scylla 论文（arxiv:2505.07858）的 data-axis log-linear law 直接推广到 online
sequential 设定**。详细数字见 Phase 4/5 archive figures。

**这条研究线属另一篇 paper（Scylla data-axis），不进 forgetting paper**。
phase4/5 figures 已存档不再继续。

---

## 7. AL Convention（post-audit 2026-05-11 已修正）

> 历史背景：曾按 EAGLE-3 论文的理论关系 `SGLang_AL = trainer_AL + 1`（bonus
> token formula）默认在 `frozen_eval_trajectory.py` / `forgetting_metrics*.py`
> / `aggregate_mos_bench.py` 中减 1.0 把 SGLang 转回 "trainer floor=0"。
> 2026-05-11 audit 经实测发现：本项目的 SGLang fork 里两者 *已* 同 scale，
> `−1.0` 是 over-correction by ~1.0。

### 实测证据（phase6_codetwice math，同 draft）

| 来源 | 数值 |
|---|---:|
| Live trainer `simulated_acc_len`（`al_segment_bins.csv` math seg0 last 50% bins） | **3.042** |
| 同 draft frozen SGLang `accept_length` raw（math iter_17501 eval rep1 JSON） | **3.075** |

→ 两者 essentially equal (diff 0.033)。`−1.0` 会把 SGLang 压低 ~1.0 → over-correction。

### 当前 convention（已修复）

| 来源 | Where to read | Convention |
|---|---|---|
| Aurora trainer log (`acc_len_per_step.tsv`) → `al_segment_bins.csv` | live-AL 表 §4.2-§4.5 / §4.6 / §7.3 | **raw**，已是 paper "floor=0" scale |
| SGLang bench JSON `accept_length` | `*_results_*.jsonl` 原始 | **raw**，跟 trainer log 同 scale（empirically verified） |
| `ingest_event_log.py` → `frozen_eval_trajectory_*.csv` `AL_mean` 列 | frozen-eval 表 §4.4 / §4.5 / §5.2 / §5.3 | **raw**，无减法 |
| `aggregate_static_refs.py` → `static_refs/static_refs.csv` `AL_mean` 列 | static refs Phase 1 | **raw**，无减法 |
| `aggregate_mos_bench.py` → `mos_bench_*/aggregate.csv` `mean_AL` 列 | MoS-Oracle §6.2 | **raw − 1.0**（脚本 unchanged for 确定性 reruns；下游 +1.0 还原） |
| `plot_mos_comparison.py:read_aggregate` | comparison_3way.png + §6.2 表 | 读 aggregate.csv 后 **+1.0** 还原 → raw scale |
| `frozen_eval_trajectory.py` (script default) | 出图 + 衍生 csv | `--subtract-bonus` default **0.0**（was 1.0；audit 2026-05-11 改） |
| `forgetting_metrics.py` / `forgetting_metrics_4round.py` | metric 报告 | default **0.0**（was 1.0；audit 同时改） |

**所有 paper figures + Outline / README 表都按 raw SGLang ≈ trainer floor=0 同 scale 报数**。

### Note on `plot_AL_vs_requests.py:391-392` `axhline(y=1.0)`

历史 hardcoded baseline 红线；表示意义是 "random init 之上的 chance accept_length"。
跟 floor convention 无关，**保留不变**。

---

## 8. 输出物索引

> figures/ 全 commit 到 git，GitHub 上点 `experiments/Aurora-demo1/figures/`
> 直接看；results/ + logs/ + checkpoints/ + vendor/ gitignored。

详细 figure 索引（按 paper 章节序、所有路径）见 `Outline.md` Appendix A。这里只
给 cluster-only artifacts：

| 文件 | 内容 |
|---|---|
| `results/<run>/run_meta.json` | 复现元数据（git commit / sglang version / yaml dump / port allocation / traffic seq） |
| `results/<run>/traffic_timeline.csv` | (start_unix, end_unix, exit_code, n_samples) per segment |
| `results/<run>/acc_len_per_step.tsv` | trainer log 抽出的 per-step `acc=X, acc_len=Y`（cleanup 自动产，~20MB/run） |
| `results/<run>/al_segment_bins.csv` | `al_segment_bins.py` 输出，pct + reqs 两套 binning 合并（`bin_kind` 列区分） |
| `results/<run>/trainer_log_path.txt` / `sglang_log_path.txt` | log 路径单一来源 |
| `results/static_refs/static_refs.csv` | baseline draft × 5 eval AL（Phase 1） |
| `logs/aurora_<run_tag>_<jid>.log` | SBATCH log（无 per-step `acc_len=`） |
| `logs/aurora_<run_tag>_trainer.log` | trainer log（per-step）。2026-04-30 起确定性命名（之前 `qwen3_4b_external_with_draft_<TIMESTAMP>.log`） |
| `results/<run>/sglang.log` | SGLang 请求级 log（log level=2，每 run 1+GB） |
| `checkpoints/<run>/...` | trainer DCP ckpt（每 ~3.5GB；标准 sequential ~50 个 ≈ 200GB；4round 120 个 ≈ 420GB） |
| `results/frozen_eval_trajectory_phase6_<shape>.csv` | bench wave 输出，snapshot × eval × rep |

---

## 9. 维护约定

新 Phase 进度（job 信息、bug 沉淀、命令、findings）一律记录在本 README 内（按
既有 §3-§6 章节就近归位），不开新的 `PHASE*_RUN_NOTES.md`，除非用户明确要求拆分。

---

## 10. Phase 7：Llama-3.1-8B 跨 target reproduction（2026-05-05 → 2026-05-07，COMPLETED）

EMNLP deadline 2026-05-25。Phase 7 关闭"single-target generalization"reviewer
质疑：把 Phase 6 全部实验在 Llama-3.1-8B 上 byte-identical 重跑（同 prompts、
同 seed=42、同 random init、同 hyperparameters）。**Replay traffic shape 移到
Phase 8**（同 logic 但只控制 isolation gap 这一个变量）。

### §10.0 Phase 7 Summary （TL;DR）

| 维度 | 结论 |
|---|---|
| **跨 target 主结论** | **Llama isolation 4round drop +0.893 vs Qwen +0.388；codetwice→4round abs Δ 0.925 vs Qwen 0.366 = 2.5× absolute** (Fig 15-Llama) — domain-shift forgetting 在大 target 上**更显著**，不是 Qwen-specific artifact |
| Sequential RQ1 | 5/5 domain RETAINED+IMPROVED 在两个 target 上，跨 target 一致；Llama R2-R1 +0.324 vs Qwen +0.234（last-1k-reqs 窗口，与 §5.4.3 统一）|
| Codetwice RQ2 | Llama code anchor peak +0.46（vs Qwen），段间衰减 2× Qwen |
| 4round saturation | code anchor R1→R4 累积 +0.58（Qwen +0.56），跨 target 几乎一致 |
| 4round 训练 | **20/20 segs full re-run**（job 90438 force_archive 14h06m，121 ckpts；最初 86046 partial 18/20 因 SGLang race + bug-10 RESUME 失败已 force_archive 替换）|
| 训练总时间 | sequential 7:33h + codetwice 4:54h（clean re-run）+ 4round 14h06m（90438 full）≈ 27h Llama on H200 |
| Bench 总时间 | codetwice 6h + 4round 19.5h+18h(并行) ≈ 25h end-to-end（注：bench wave 在 86046 partial training 上跑过，90438 full ckpts 重跑 bench wave 是 ~30h GPU 未做） |
| Bug count | 10 个（catalog §10.5：原 9 个 + bug 10 RESUME ckpt-loss），全部 fixed + lessons 入 AGENTS.md |

**13 张 figures 已落本地**（`figures/phase7_llama_*` + `figures/phase7_anchor_isolation_comparison_llama.png`）。
跨 target finding 写入 Outline §5.6 + Appendix A Fig 20-27。

**Phase 8 next**: replay shape RQ3 algorithmic mitigation（新 branch
`claude/phase8-replay-mitigation`，Qwen3-4B target + seed=42 直接对比 Phase 6
sequential 81622）。

### §10.1 Branch + 文件清单

- 工作 branch：`claude/phase7-llama-replay`（fork 自 Phase 6 wrap-up `405b1f2`）
- TARGET 参数化（`_run_aurora_core.sh`：`TARGET={qwen3-4b,llama3.1-8b}` 默认 qwen3-4b 保持 Phase 6 byte-compat）
- RESUME 模式（`RESUME_FROM_TIMELINE=1`）：跳过 `traffic_timeline.csv` 中 exit_code=0 的段，append-only 续训（用于 SLURM 3-day cap 超时恢复）

NEW 文件：

| Path | 用途 |
|---|---|
| `run_phase7_llama_sequential.sh` | Llama sequential（10 段）|
| `run_phase7_llama_codetwice.sh` | Llama codetwice（6 段）|
| `run_phase7_llama_4round.sh` | Llama 4round_codereuse（20 段）|
| `snapshot_bench_phase7_llama_codetwice.sh` | Llama codetwice bench wave |
| `snapshot_bench_phase7_llama_4round.sh` | Llama 4round bench wave（split 支持，`FILTER_ITER_MIN/MAX`）|
| `tools/auto_resubmit.sh` | sbatch lifecycle wrapper：终态 TIMEOUT/NODE_FAIL/OOM 自动 RESUME 重投，cap 3 次 |
| `tools/monitor_phase7.py` | read-only JSON 健康检查（squeue + sacct + traffic_timeline.csv + 错误模式 grep）|
| `vendor/aurora/examples/llama3.1-8b-external-with-draft/` | 由 `setup_aurora.sh` §6.5 幂等创建 |

MODIFIED：

- `_run_aurora_core.sh`：`_resolve_target_config` 函数 + RESUME 跳过逻辑（commits `3192f61`, `ac3d582`）
- `setup_aurora.sh`：§6.5 Llama HF prewarm + vendor patch hook（`3192f61`）
- `preflight.sh`：§1/2/6 改 TARGET-aware（`55290a0`）
- `AGENTS.md`：新增 §0.5.4 fix-and-replace 协议（`a77f0bc`）

### §10.2 Walltime 实测（Llama vs Qwen）

| Run | Qwen Phase 6 实测 | Llama Phase 7 实测 | 比值 |
|---|---|---|---|
| sequential 10×24K | 9.58h（job 81622）| **7:33h** (job 85090) | 0.79× |
| codetwice 6×24K | 6.0h（job 83542）| **4:54h** (job 86424 clean re-run) | 0.82× |
| 4round 20×24K | 18h22m（job 83541）| **14h06m** (job 90438, force_archive full 20/20) | 0.77× |
| bench wave codetwice (300 cells Qwen / 360 cells Llama) | 9h09m（job 83828）| ~6h（job 85924 broken）+ ~6h re-bench (manual ingest) | 间接对比 |
| bench wave 4round 1120 cells split | 30h+（job 83989）| half 1: 19h (87738) + half 2: 18h (87739, 并行 on gpuh2001) | 并行 ~19h end-to-end |

**关键发现**：Llama-3.1-8B 在 H200 上**比 Qwen3-4B 还快 ~20%**（per-step 时间），
预想的 1.7× slowdown 没出现。可能是 H200 内存带宽对 8B 模型 forward 的优化，或
EAGLE3 spec dec 在 Llama 上 batch 更高效。**重要的对 Phase 8 replay walltime 估算**：
Qwen replay 246K reqs ≈ Phase 6 sequential 9.58h × 1.025 = **~10h on Qwen**。

### §10.3 Job log

| Date | Job ID | Run tag | Status | 备注 |
|---|---|---|---|---|
| 2026-05-05 06:12 | 85081 | phase7_llama_sequential_smoke_seed42_85081 | FAILED 3:01 | sglang patch 部分 apply（§10.5 bug 1）|
| 2026-05-05 06:39 | 85088 | phase7_llama_sequential_smoke_seed42_85088 | FAILED 2:32 | draft fp16 vs target bf16 dtype mismatch（§10.5 bug 2）|
| 2026-05-05 06:46 | 85089 | phase7_llama_sequential_smoke_seed42_85089 | COMPLETED 35:25 | smoke 通过；10/10 segs exit=0；12 ckpts；end-of-train AL=0.85 |
| 2026-05-05 07:47 | 85090 | phase7_llama_sequential_seed42 | RUNNING @ gpuh2001 | full 10×24K，~16h ETA；auto_resubmit 包装 |
| 2026-05-05 07:49 | 85091 | phase7_llama_codetwice_seed42 | FAILED 47:31 | seg 0 done，seg 1 SGLang race（§10.5 bug 3）→ auto_resubmit 触发 |
| 2026-05-05 08:39 | 85092 | phase7_llama_codetwice_seed42 | COMPLETED 4:26:34 @ gpuh2002 | 30 ckpts (iter_0000501→0015001)；RESUME 后 5 段 + seg 0（85091）= 6/6 完整 |
| 2026-05-05 13:35 | (dcp2hf) | phase7_llama_codetwice DCP→HF convert | DONE 30/30 OK | 每 ckpt 1.90GB safetensors, draft_vocab=32000 |
| 2026-05-05 13:55 | 85700 | snapshot_bench_phase7_llama_codetwice | CANCELLED 25min in (1/300 fail cell `iter_0000501/code/rep=2`，port collision §10.5 bug 4) | scancel + resubmit patched (4e4db4f) |
| 2026-05-05 14:33 | 85924 | snapshot_bench_phase7_llama_codetwice | COMPLETED 6:01:21 @ gpuh2002 | 38/38 waves，**0 failures**；但发现 frozen_eval CSV 缺 seg 0 (round1/math) ckpt 行 → §10.5 bug 6 不只是 seg 0 缺 ckpt，**iter_501 step 是 85092 计的 step，对应 seg 1 中段，所有 ckpt 偏移半段**；frozen_eval_trajectory.png 6 段只画出 5 段 → 用户 catch 后判定不可用，archived |
| 2026-05-05 23:42 | 86424 | phase7_llama_codetwice_seed42 (clean re-run) | COMPLETED 4:54:28 @ gpuh2002 | **36 ckpts**（旧版 30 个，clean trainer step counter 多覆盖 seg 0-1）；**fix 3 条件全 verified** ✓ |
| 2026-05-06 04:24 | (dcp2hf) | phase7_llama_codetwice DCP→HF convert v2 | DONE 36/36 OK | 每 ckpt 1.90GB |
| 2026-05-06 04:30 | 86890 | snapshot_bench_phase7_llama_codetwice (v2) | CANCELLED 8h+ in @ gpuh2002 | bench glob 误匹配 archived `.resume_partial` 目录跑 660 cells（应 360）；前 360 clean ckpts cells 完后 scancel + 直接 ingest_event_log 拿 360-row CSV ✓ |
| 2026-05-06 12:55 | 86910 | snapshot_bench_phase7_llama_4round (half 1, iter ≤ 28000) | CANCELLED 1:08 in @ gpuh2002 | filter bug §10.5 bug 9 (bash octal interp 0028001 → ALL ckpts pass，1120 cells 跑会 TIMEOUT) → scancel 重投 patched |
| 2026-05-06 13:55 | 87738 | snapshot_bench_phase7_llama_4round (half 1) | RUNNING @ gpuh2002 | filter ✓ 550 cells (55 ckpts × 5 × 2)，~19.5h ETA |
| 2026-05-06 13:55 | 87739 | snapshot_bench_phase7_llama_4round (half 2) | PENDING (Resources) | 等 87738 完或 gpuh2001 维护结束；570 cells (57 ckpts × 5 × 2) |
| 2026-05-05 15:43 | (dcp2hf) | phase7_llama_sequential DCP→HF convert | DONE 60/60 OK | 每 ckpt 1.90GB safetensors |
| 2026-05-05 15:48 | 86046 | phase7_llama_4round_seed42 | CANCELLED 14:00 elapsed @ gpuh2001 | **18/20 segs done** (R1+R2+R3+R4 前 3 段, 112 ckpts iter_0000501→0056001), seg 18 r2finance SGLang race → SLURM HELD → 选择接受 partial（损失 R4 finance/chat ≈ 7% 数据，省 13h re-run） |
| 2026-05-06 06:50 | (dcp2hf) | phase7_llama_4round DCP→HF convert | DONE 112/112 OK | 每 ckpt 1.90GB |
| 2026-05-06 08:38 | 86910 | snapshot_bench_phase7_llama_4round (half 1) | PENDING @ h200 | iter ≤ 28000，56 ckpts × 5 × 2 = 560 cells，~14h ETA |
| 2026-05-06 08:39 | 86911 | snapshot_bench_phase7_llama_4round (half 2) | PENDING (Priority) | iter > 28000，56 ckpts × 5 × 2 = 560 cells，等 86890 完后上 gpuh2002 |
| 2026-05-05 — | sequential bench wave | NOT REQUIRED | sequential 分析用 live AL（与 Phase 6 sequential 一致），bench wave 只 codetwice + 4round 跑（Fig 15 anchor 对比）|
| 2026-05-08 18:00 | 89912 | phase7_llama_4round_seed42 RESUME (86046 partial → 20/20) | **FAILED — bug 10 RESUME ckpt-loss** | trainer 没读 ckpt → random-init re-train，写 12 个 corrupted iter dirs (501-6001) 覆盖 56001 之上。Detect via loss=10.47 acc_len=0 → scancel + clean-up TSV/timeline/iter dirs/`latest_checkpointed_iteration.txt` |
| 2026-05-08 14:08 | 90438 | phase7_llama_4round_seed42 force_archive | **COMPLETED 14h06m @ gpuh2001** | **Full 20/20 segs exit=0**，121 ckpts iter_501→60001。**This is the canonical Phase 7 4round run** replacing 86046 partial. Live-AL pipeline rerun on this data — Outline §5.6.3.b/c full 5-domain × 3-transition. Frozen-eval bench wave NOT re-run on these ckpts (~30h GPU not budgeted) |

### §10.4 Cross-target findings（FINAL — 2026-05-09 corrected with 90438 full data）

#### §10.4.1 Sequential — RQ1 retention/forgetting reproduces

> Source: `figures/phase7_llama_sequential_seed42/summary.txt`; Phase 6 baseline `figures/sequential_seed43/summary.txt` (live-AL trainer convention floor=0)

| Domain | Qwen Phase 6 R1 | R2 | Δ | Llama Phase 7 R1 | R2 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.112 | 3.514 | +0.402 | 2.940 | 3.492 | **+0.552** |
| code | 2.010 | 2.271 | +0.261 | 2.809 | 3.111 | **+0.302** |
| commonsense | 2.174 | 2.393 | +0.219 | 1.782 | 2.122 | **+0.340** |
| finance | 1.776 | 1.954 | +0.178 | 1.802 | 2.087 | **+0.285** |
| chat | 1.766 | 1.879 | +0.113 | 1.878 | 2.021 | **+0.143** |
| **Mean** | 2.168 | 2.402 | **+0.234** | 2.242 | 2.567 | **+0.324** |

> Window: last 1000 reqs of each segment（与 §5.4.3 W=1000 reqs / reqs_1000 binning 统一）

- 5/5 domain 全 RETAINED+IMPROVED 在两 target 上 → **RQ1 跨 target 一致**
- Llama R2-R1 +0.324 vs Qwen +0.234，code R1 末段 ceiling +40%

#### §10.4.2 Codetwice — frozen-eval AL (cleanly recovered from §10.5 bug 6)

> Source: `figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.csv` (86424 clean re-run)
>
> 数字 = raw SGLang accept_length（**已 +1.0 修正**，详 §12.4 audit note）：

| seg | domain | Qwen Phase 6 code AL | Llama Phase 7 code AL | Δ Llama-Qwen |
|---|---|---:|---:|---:|
| 0 | round1/math | 1.66 | 1.37 | -0.30 |
| 1 | round1/code (1st) | 2.43 | **2.79** | +0.36 |
| 2 | round1/code (2nd) | 2.55 | **3.01** | +0.46 |
| 3 | round1/cs | 2.36 | 2.63 | +0.27 |
| 4 | round1/finance | 2.43 | 2.85 | +0.42 |
| 5 | round1/chat | 2.40 | 2.75 | +0.35 |

- Llama code anchor peak +0.46，段间衰减 (seg 2→3) Llama drop 0.38 vs Qwen 0.19 = 2×

#### §10.4.3 4round — code anchor saturation (4 round × 5 domain × pct_1 binning)

> Source: `figures/phase7_llama_4round_seed42/{frozen_eval_trajectory,start_al_round_progression__start}.csv`

| Round | Llama code start AL | Llama code end AL | within-seg gain | Qwen end AL (Phase 6) |
|---|---:|---:|---:|---:|
| R1 | 0.504 | 2.766 | +2.26 | 2.00 |
| R2 | 1.943 | 3.122 | +1.18 | 2.31 |
| R3 | 2.582 | 3.345 | +0.76 | 2.46 |
| R4 | 2.974 | 3.517 | +0.54 | 2.56 |

- 跨 round end-of-round saturation pattern Llama 与 Qwen 一致（marginal gain 收敛）
- Llama R1→R4 累积 +0.58 vs Qwen +0.56，**双 target 几乎一致 saturation**

#### §10.4.4 Fig 15-Llama — anchor isolation comparison (THE headline)

> Source: `figures/phase7_anchor_isolation_comparison_llama.png` ← `analysis/compare_codetwice_vs_4round_anchor.py --codetwice-csv results/phase7_llama_codetwice_seed42/al_segment_bins.csv --fourround-csv results/phase7_llama_4round_seed42/al_segment_bins.csv`

|  | codetwice (0 isolation) | 4round (4 non-code segs) | absolute Δ |
|---|---:|---:|---:|
| Qwen Phase 6 seed=42 | +0.022 | +0.388 | 0.366 |
| Qwen Phase 6 seed=43 | +0.024 | +0.396 | 0.372 |
| **Llama Phase 7 seed=42** | **-0.032** | **+0.893** | **0.925** (2.5× Qwen) |

**Llama isolation forgetting 是 Qwen 的 2.5× absolute**（0.925 vs 0.366）。
codetwice (0 隔离) 时 Llama 几乎无 drop（-0.032，code 完全 retained），4 段
非 code 介入后 drop 暴涨到 +0.893。**byte-identical 同 prompts 唯一变量是
isolation gap，跨 target reproduction 加强而非削弱 paper 主结论**。

### §10.5 Bug fix table

按 §5 风格记录 Phase 7 期间踩坑。

| Date | Bug | Fix commit | 影响 |
|---|---|---|---|
| 2026-05-05 | Llama smoke 85081 fail：`launch_server.py: error: unrecognized arguments: --enable-spec-training-mooncake`（trainer 启动 165s 后 sglang server 立即退出，整个 job FAILED elapsed=3:01）。Root cause：vendor `_sglang/python/sglang/srt/speculative/spec_training_info.py` 早期 partial patch 残留（4月27 untracked），导致 `git apply --check` 因新文件冲突失败，setup_aurora.sh fall through 到 WARN 但没真正 apply patch；server_args.py 的 `--enable-spec-training-mooncake` 等参数注册都没生效 | `20e3a42`（setup_aurora.sh 加 auto-recover：从 patch 抽 `+++ b/` 路径，删除 untracked 同名再重试 apply）| Llama smoke 第 1 次 FAIL；fix 后 server-side 手动重 apply patch 成功 |
| 2026-05-05 | Llama smoke 85088 fail：`RuntimeError: expected mat1 and mat2 to have the same dtype, but got: float != c10::Half` 在 `sglang/srt/models/llama.py:199 qkv_proj` 触发（EAGLE3 draft cuda graph capture 时）；trainer FATAL elapsed=2:32。Root cause：`configs/llama3-8B-eagle3.json` `torch_dtype: "float16"`，但 Llama-3.1-8B target 默认加载为 bf16，draft hidden states (fp32 在 forward 内) → target qkv_proj (fp16) → mat1/mat2 dtype 不匹配。Qwen3-4B 配置为 bf16 所以 Phase 6 没踩到 | `e09813d`（configs 改 bfloat16 + setup_aurora.sh §6.5 vendor patch hook 加 `torch_dtype=bfloat16`）| Llama smoke 第 2 次 FAIL；server-side 改完 vendor draft_config |
| 2026-05-05 | Llama codetwice 85091 seg 1 fail：seg 0 (round1/math) 干净 done，但段间切换时 SGLang server 死亡，seg 1 send_requests `Server not reachable after 300s` 退出 exit=1；trainer 跟着 die，整个 job FAILED elapsed=47:31。Root cause：与 Phase 6 §5.2.1 同一 SGLang cache-flush race（segment 切换时的内部 cleanup 偶发死锁，~10-20% 概率）。**这次是 Phase 7 第一次验证 auto_resubmit + RESUME_FROM_TIMELINE 工作正常**：auto_resubmit poll sacct → 检测 FAILED → 用 `RESUME_FROM_TIMELINE=1` 重投 85092 → 新 trainer 读 `traffic_timeline.csv` 看 seg 0 exit=0，resume_skip=1 直接跳过 seg 0 → 全新 sglang process restart 干净 → seg 1 重跑成功 | 不需要代码 fix（known race，自动恢复路径 已验证）| 损失 ~10min 切换开销，全程 user 0 介入 |
| 2026-05-05 | snapshot bench wave 85700 wave 1 fail 1/8：cell `iter_0000501/code/rep=2/gpu=3` 报 `torch.distributed.DistNetworkError: ... port: 39841, useIpv6: false, code: -98, name: EADDRINUSE`，offline launch 被 SIGQUIT cascade kill (`exit code -9`)，online retry 在 GPU 节点失败因无外网。**Audit 后发现是 2 个随机端口**：(a) `MASTER_PORT`（torch.distributed rendezvous，未设则随机）(b) `nccl_port`（sglang server_args.py:5627 `get_free_port()` 当 `--nccl-port` 未指定）。`--port`+`dist_init_addr` 已是 `port + ZMQ_DELTA` 的确定偏移，安全。8 个 sglang 并行 boot 同时挑随机 → 偶发碰撞，每 wave ~1/8 概率 | `4e4db4f`（bench_eagle3.py 读 `NCCL_PORT_OVERRIDE` env 转为 `--nccl-port`；4 个 snapshot_bench_phase{6,7}_*.sh wrapper 都设 `MASTER_PORT=$((40000 + gpu * 1000))` + `NCCL_PORT_OVERRIDE=$((50000 + gpu * 100))`）。85700 scancel + 85924 重投 patched 版本 | 单 cell fail = 0.33% 数据点缺失，趋势图不破坏；user 选 cleanly 重投省 retry pass 复杂度。**Phase 6 codetwice/4round bench 也防御性 patch 了**（Qwen 短加载 ~10s 没踩到，Llama ~30s 长窗口才踩） |
| 2026-05-05 | 分析脚本 `al_segment_bins.py` 对 phase7_llama_codetwice 报 "7 segments" 而 codetwice 只有 6 段：`load_segments` 没过滤 traffic_timeline.csv 里 RESUME 残留的 exit_code=1 行（85091 的 seg 1 fail row 与 85092 的 seg 1 retry row 共存）| `8058245`（3 处 `load_segments` + `per_seg_requests_from_timeline` 加 `exit_code != 0` 过滤）| 修后正确 6 segments；通用 fix 对所有 RESUME-recovered run 都对（Phase 6 没 RESUME 不受影响）|
| 2026-05-05 | **【SERIOUS】** Phase 7 codetwice frozen_eval_trajectory 表整列 seg 0 (round1/math) 缺失 + 所有 ckpt 偏移：85091 在 seg 0 跑完但 save_interval=500 没到没存 ckpt，85092 RESUME 时 trainer **新开 step 1**（不携带 85091 的 step counter），所以 iter_0000501 step 是 85092 自己的第 501 步 = 85092 seg 1 中段，**所有后续 ckpt 都比对应 segment 名晚半段**。我最初判定为"非阻塞 known tradeoff"是错的：(a) frozen_eval_trajectory.png 出图缺 seg 0；(b) §10.5 跨 target 对比表缺 math 列；(c) ckpt-段映射偏移污染 frozen-eval 趋势的 segment 边界判读 | clean re-run 86424（archived 旧数据 `.resume_partial.1777987338`）。未来 RESUME 应保留 trainer step counter（trainer-side fix，未实施）或 segment-bookend save | 旧 frozen-eval 数据 INVALID（live-AL 在 acc_len_per_step.tsv 完整无此问题）。Lesson: RESUME 路径要在分析层 surface 结构性影响，不能只算"少 1 个数据点"|
| 2026-05-06 | bug 7：snapshot_bench glob `phase7_llama_codetwice_seed*` 在 86890 启动时匹配了 archived dir `phase7_llama_codetwice_seed42.resume_partial.1777987338` → 实际 660 cells（应 360）。GPU 时间浪费 + ingest_event_log 也会污染 CSV（archived dir 的 ckpts 含错位数据）| (a) 中途 mv archived dir 到 `.archive_ckpts/` 让 glob 不再匹配 (b) scancel 86890 + 用 ingest_event_log 直接生成 360-row CSV（已完成的 clean cells 都在 results/phase7_llama_codetwice_seed42/）| ckpt 数据完整 (clean 360 cells); 浪费 ~15min GPU 在已 ingested 的 archived 8 cells 上 |
| 2026-05-06 | bug 8：trainer log file `aurora_phase7_llama_codetwice_seed42_trainer.log` 文件名不带 jobid，3 次 run（85091/85092/86424）trainer log **append 到同一个文件** → tsv extraction 抓到 3 个 step-1 + step-2 + ... → step→time dict 用 first occurrence 拿 85091 timestamp → 86424 ckpts 的 step→time 映射全错（mapped to 85091 windows，CSV 表只显示 seg 0 + seg 5）| tail -n +15284 截到 86424 的 step 1 line 起 → tsv 17745 行干净；regen frozen_eval + al_segment_bins。tsv backup `acc_len_per_step.tsv.contaminated` 留备查 | 6/6 segments 都正确显示在 frozen_eval table，跨 target 对比可用。Future fix: trainer log 文件名加 jobid 防 append，或 tsv 提取时按 pid/timestamp 去重 |
| 2026-05-06 | bug 9：snapshot_bench_phase7_llama_4round.sh `FILTER_ITER_MIN/MAX` 不生效。Bash `[[ "0028001" -gt "$MAX" ]]` 把 leading-zero 数字当 octal，"8"/"9" 是 invalid octal → bash silently 返回 false → filter skip 不触发 → 全 1120 cells 全 pass。86910 dispatch 后 discovered 1120 cells (应 560)，~40h 跑会超 36h SLURM cap | `1638a74`：用 `$((10#$inum))` base-10 prefix 强制 decimal，所有 [[ -gt/-lt ]] 用 prefix。验证：discovered 550 cells = 55 × 5 × 2 ✓ | 86910/86911 scancel 浪费 ~1h GPU；87738/87739 resubmit with patched filter；defensive：未来所有 bash arith 用 leading-zero 数字都加 10# prefix |
| 2026-05-08 | **【SERIOUS】 bug 10：RESUME_FROM_TIMELINE catastrophic ckpt-loss**：89912 用 RESUME 模式补 86046 partial 18→20 segs。Trainer init 时**不读 `latest_checkpointed_iteration.txt`**，只看 `traffic_timeline.csv` 跳过 done segs，新 trainer 从 random init 开 step 1（loss=10.47, acc_len=0）。dispatch 写新 ckpts iter_501-6001 → 覆盖 56001 之上 12 个 iter dirs；若不发现就把 random-init 数据当 R4 chat 后期加进 trajectory。Discovery：trainer log 第一段 acc_len 应该 ≈3.0（接续 R4 chat），实际 0.0 → 立即 scancel | clean-up: 删 12 corrupted iter dirs (501-6001)，TSV truncate 到 line 55254（最后正确 iter），删除 RESUME 自带 exit=0 timeline rows，restore `latest_checkpointed_iteration.txt`=56001。**Decision: RESUME_FROM_TIMELINE 模式 DEPRECATED（AGENTS.md §0.5.5），所有 partial run 必须 force_archive 重跑**。90438 force_archive 14h06m 干净 20/20 替换 86046 数据 | 8h GPU + 1h debug 损失。Lesson: trainer step counter ≠ ckpt iter；RESUME 路径假设 trainer 自己接续是错的。Future: trainer-side fix 未实施；workaround 是 force_archive 总是 OK |

---

## 11. Phase 8：Replay shape — RQ3 algorithmic mitigation（COMPLETED 2026-05-07）

> **状态（2026-05-07 13:41 完成）**：Variant A (89372, 10h14m) + Variant B' (89377, 10h11m) 全部 COMPLETED, 15/15 segs 全 exit=0。
>
> **Headline (Qwen 4B baseline 修正后, commit dcd1d6e)**：
>
> | domain | seq baseline drop | stratified replay reduction | 1% reservoir reduction |
> |---|---:|---:|---:|
> | math | +0.617 | **−67.6%** | **−55.4%** |
> | code | +0.335 | −22.1% | −26.7% |
> | commonsense | +0.332 | −15.9% | −12.8% |
> | finance | +0.152 | −4.5% | −7.6% |
> | chat | +0.046 | −0.2% | +16.4% |
>
> 详细分析见 Outline §5.7。Reviewer feedback action items + per-layer / engineering ablation / theory anchoring 计划见 Outline §5.8。
>
> **Bug discovered post-run (commit 2bd15281 fixes)**: `_run_aurora_core.sh` 在 89372/89377 启动时 timeline.csv 把 short replay segs (240-2000 reqs) 错记为 n_samples=24000。训练数据正确（trainer 收到正确 reqs），仅 metadata 错。已 patch timeline.csv + al_segment_bins 重渲。

### §11.-1 双 variant 设计（user-confirmed 2026-05-07）

User raised key challenge: 实际 production 中 recap 数据来源 + 何时插入。详细 design 讨论见 chat history 2026-05-07 03:00-03:30。结论：跑 **2 个 variant 并行**，paper §5.7 双轨论点。

| Variant | replay 数据来源 | 触发位置 | replay size | 假设 production 能力 |
|---|---|---|---|---|
| **A — Stratified per-domain held-out** | 每 domain 的 `pool[48K:49991]` held-out buffer，400 reqs/prior-domain | 每 round-1 domain 完成后（5 个固定位置）| 400/800/1200/1600/2000 = 6K total = 2.5% of base | **有 domain labels + curated 数据池** |
| **B' — Reservoir 1% cumulative random** | 已见请求的 **uniform random sample**（无 domain awareness）| 同 A，5 个固定位置 | 1% × cumulative seen = 240/480/720/960/1200 = 3.6K total = 1.5% of base | **无 domain labels，FIFO/reservoir buffer 即可** |

**Why both**：A 是 with-labels 假设 paper 论点，B' 是 without-labels production-realistic 论点。两者一起 → "我们的 mitigation 在两种 production 部署 setup 下都有效" 更强结论。

**Why fixed positions (not adaptive AL-drop trigger)**：
- AL drop 来源不止 forgetting（cold-start, 难 domain, system noise, race），纯 AL-drop 触发会频繁误报
- 鲁棒 adaptive trigger 需要 maturity check + per-domain peak tracking + cooldown 三层，paper 引入太多 DOF
- Periodic schedule 匹配真实 production ops（cron-like 维护批，不是 reactive）
- adaptive trigger 写到 §5.8 future work / appendix discussion，**不投跑**

> **新 session 入口（如果当前 session 中断）**：进来 → 读 AGENTS.md §0.1 → 看到 Phase 8 → 读本 §11 拿到完整执行计划。当前 branch `claude/phase8-replay-mitigation`。

### §11.0 启动前 checklist（new session 进来后立即执行）

```bash
# 1. 在本地仓库根目录
cd "C:/Research/Projects/Domain Shift Forgetting/domain-shift-forgetting"
git fetch origin
git checkout claude/phase7-llama-replay
git pull --ff-only

# 2. fork 新 branch from current Phase 7 wrap-up HEAD
git checkout -b claude/phase8-replay-mitigation
git push -u origin claude/phase8-replay-mitigation

# 3. SSH 服务器同步
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git fetch origin && git checkout claude/phase8-replay-mitigation && git pull --ff-only"

# 4. 检查 GPU 节点状态
ssh gpupcy2 "bash /data/home/chuyi2024/rw/speculative-decoding/gpustat.sh | grep -E 'gpuh2001|gpuh2002'"

# 5. 读 AGENTS.md §0.5.5–§0.5.10（Phase 7 lesson catalog 必读，避免再踩 9 个坑）
```

### §11.1 实验设计（控制变量 + 与 Phase 6 sequential 81622 直接对比）

**Goal**：把 §5.5 / §10.4.4 Fig 15 的 "缩短 isolation gap = mitigation hint" 升级为
**algorithmic intervention**——在 sequential traffic 中**插入 replay 段**，看
forgetting drop 是否减小。

**控制变量**：
- Target = **Qwen3-4B**（与 Phase 6 sequential 81622 直接 1-to-1 控制变量；Llama
  cross-target 留作 future work，paper §5.7 写"在 Qwen 上证明 mitigation works"）
- seed = 42（同 Phase 6 sequential 81622）
- PER_SEGMENT = 24K（同）
- byte-identical round1+round2 prompt jsonl（不重新 build segments，复用 Phase 3）
- random init draft（unset DRAFT_MODEL，同 Phase 6 sequential）
- save_interval = 500（同）
- TRAFFIC_SEQ：在 sequential 10 段基础上**插入 5 mini-replay 段**

**Schedule**（15 段，比 sequential 多 5 个 mini-replay slots）：

```
TRAFFIC_SEQ:
  round1/math
  round1/replay_after_math       ← NEW (400 reqs random-shuffled from math[48K:50K] held-out)
  round1/code
  round1/replay_after_code       ← NEW (800 reqs: 400 each from math[48K:50K] + code[48K:50K], shuffled)
  round1/commonsense
  round1/replay_after_commonsense ← NEW (1200 reqs: 400 each from math/code/cs[48K:50K])
  round1/finance
  round1/replay_after_finance     ← NEW (1600: 400 each from math/code/cs/fin[48K:50K])
  round1/chat
  round1/replay_after_chat        ← NEW (2000: 400 each from all 5 domains[48K:50K])
  round2/math
  round2/code
  round2/commonsense
  round2/finance
  round2/chat
```

总 reqs = 10×24K + (400+800+1200+1600+2000) = **246K**（vs sequential 240K，+2.5%）

**Replay 段内容关键约束**：
1. **Source = [48K:50K] held-out buffer**（与任何 round1/round2 segment 不重合，零 contamination）
2. **Internal shuffle = SHA-deterministic random mix**（同 build_traffic_segments.py 的 shuffle key，但单独的 `aurora-demo1-replay-shuffle-v1-<unique-key>`）—— **paper claim：replay 段内 prompts 是 random-mixed 不按 domain 排序**，否则就退化为另一个 sequential mini-run

### §11.2 执行步骤（按顺序 strict）

**Step 1: 写 build_replay_segments.py**（复用 build_traffic_segments.py 模板）
- 读取 `cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl` 的 [48K:50K] held-out
- 每个 prior domain 抽 400 reqs（shuffled deterministically per replay_after_X with separate SHA key）
- 写到 `cache/dataset/aurora_segments_replay/round1/{math,code,cs,fin,chat,replay_after_X}.jsonl`
- 注意：round1 中的 5 base domain 段直接复用 `aurora_segments/round1/*.jsonl`（不重 build），仅 replay_after_X 是新生成

**Step 2: 写 run_aurora_replay.sh** sbatch wrapper
- 复制 `run_aurora_sequential.sh` 模板
- TRAFFIC_SEQ 改为 §11.1 的 15 段版
- `AURORA_SEGMENTS_DIR=$REPO_ROOT/cache/dataset/aurora_segments_replay`
- target 显式 unset Llama（默认走 qwen3-4b case）
- RUN_NAME=phase8_replay_seed42

**Step 3: 验证 segments 干净**

```bash
# 跑完 build_replay_segments.py 后 sanity check
python tools/build_replay_segments.py --verify-only
# 应输出：5 base + 5 replay = 10 jsonl 文件，各 lines 数符合预期，shuffle key SHA verified
```

**Step 4: sbatch + 监控**

```bash
ssh gpupcy2 "cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
  REPO=/data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
  nohup bash \$REPO/experiments/Aurora-demo1/tools/auto_resubmit.sh \
    \$REPO/experiments/Aurora-demo1/run_aurora_replay.sh full 42 \
    > /tmp/auto_resubmit_phase8_replay.log 2>&1 &
  disown"
```

**首 2h 频繁监控**（user 要求）：每 15-20min wake，确认 segments 切换都 clean、
trainer step counter 累积单调（防 §10.5 bug 6/8 重现）、auto_resubmit force_archive
默认正确。

### §11.3 Walltime 估计

| 阶段 | 估计 |
|---|---|
| build_replay_segments.py（CPU only）| ~5 min |
| sbatch wait + startup | ~3 min |
| 训练 246K reqs Qwen3-4B（base 9.58h × 1.025）| **~10h** |
| DCP→HF convert（~50 ckpts）| ~30 min |
| Live-AL + replay_drop_comparison analysis | ~10 min |
| **总计** | **~11h** end-to-end |

5/25 deadline 还充裕。

### §11.4 关键 metric（paper §5.7 核心 Table — 3-way comparison）

> **Source**（待 Phase 8 完）: `analysis/replay_drop_comparison.py` (NEW 脚本) 读取 sequential 81622 + Phase 8 A 89372 + Phase 8 B' 89377 三个 al_segment_bins.csv

R1 末段 → R2 起段 各 domain AL drop（pct_1 binning）对比：

| domain | sequential (81622) | Variant A (stratified) | Variant B' (1% reservoir) | A mitigation % | B' mitigation % |
|---|---:|---:|---:|---:|---:|
| math | +0.66 | TBD | TBD | TBD | TBD |
| code | +0.39 | TBD | TBD | TBD | TBD |
| commonsense | +0.32 | TBD | TBD | TBD | TBD |
| finance | +0.16 | TBD | TBD | TBD | TBD |
| chat | +0.05 | TBD | TBD | TBD | TBD |
| **mean** | **+0.32** | **TBD** | **TBD** | **TBD** | **TBD** |

**Success criterion**：
- A：with-labels assumption 下 mean mitigation ≥ 40%（A 用 6K replay，多预算）
- B'：without-labels production 下 mean mitigation ≥ 25%（B' 用 3.6K，少预算）
- **Paper 主 claim**："Periodic 1% replay of past requests (no domain labels needed) reduces R2 forgetting drop by Y% on Qwen3-4B (Variant B')；with explicit per-domain labels (Variant A) gain extra X% (B' → A)."

### §11.5 风险与防护（基于 Phase 6/7 lessons）

| 风险 | 来源 | 防护（已在 AGENTS §0.5.5-§0.5.10）|
|---|---|---|
| SGLang segment-switch race | Phase 6/7 都见 | auto_resubmit 默认 `force_archive`（不 RESUME，避 §10.5 bug 6 ckpt 偏移）|
| trainer log append 污染 tsv | Phase 7 §10.5 bug 8 | run_tag = `phase8_replay_seed42`（首次使用，log 文件全新）|
| archived dir 被 bench glob 误匹配 | §10.5 bug 7 | Phase 8 暂无 archive 风险（只 1 个 run），但 sbatch 前 verify CKPT_ROOT 干净 |
| 节点维护 / 抢占 | gpuh2001 5/6 出现过 drng | 提前 `bash gpustat.sh` check；多节点 backup |
| 跑过半发现 replay segment 设计有问题 | 设计阶段未发现 | Step 3 `--verify-only` sanity 必须通过；首 2h 频繁监控早发现 |

### §11.6 Job log

| Date | Job ID | Run tag | Variant | Status | 备注 |
|---|---|---|---|---|---|
| 2026-05-07 02:55 | 89372 | phase8_replay_seed42 | A — stratified per-domain held-out (6K reqs total) | **COMPLETED 10h14m** @ gpuh2001 | sglang_ready @ 280s; n_segments=15 全 exit=0; mitigation: math −67.6%, code −22.1%, cs −15.9%, fin −4.5%, chat −0.2% |
| 2026-05-07 03:30 | 89377 | phase8_replay_reservoir_seed42 | B' — 1% cumulative reservoir random shuffle (3.6K total) | **COMPLETED 10h11m** @ gpuh2002 | replay_after_chat composition 241/237/213/255/254 (~20% each)；mitigation: math −55.4%, code −26.7%, cs −12.8%, fin −7.6%, chat +16.4% |
| 2026-05-08 14:00 | 90274 | ablate_accumulate8_codetwice_seed42 | §5.8.4 Variant B — gradient accumulation=8 (engineering ablation) | **COMPLETED 7h08m** @ gpuh2002 | 6/6 segs exit=0；drop_btw +0.0275 vs control +0.0219 (delta +0.0056 = 3.1× cross-seed noise floor 0.0018) |
| 2026-05-08 14:08 | 90440 | ablate_l2reg_codetwice_seed42 | §5.8.4 Variant C — AdamW weight_decay=0.01 (L2 regularization) | **COMPLETED 5h17m partial 5/6 segs** @ gpuh2001 | seg 5 chat send_requests SGLang race (irrelevant to drop_btw, only needs segs 1+2)；drop_btw +0.0235 vs control +0.0219 (delta +0.0015 = within noise floor) |

### §11.7 完成后整理（Phase 8 wrap-up，待两 variant 都完成后）

1. README §11.6：填 Job log final + bug fix entries + 3-way metric 表（§11.4）✅ DONE
2. Outline §5.7：新 section "Active replay mitigation" ✅ DONE
   - §5.7.1 Variant A — labeled production
   - §5.7.2 Variant B' — unlabeled production (1% reservoir)
   - §5.7.3 3-way comparison + Fig 28 per-domain bar plot
3. Appendix A：Fig 28 (replay drop comparison) + Fig 29 (replay 3-way trajectory overlay) + Fig 30/31 (per-variant single-run trajectories) + Fig 32/33 (per-variant al_segment_bins) ✅ DONE
4. AGENTS.md §0.1：update to "Phase 8 done" ✅ DONE
5. 本地 ↔ 服务器双向同步 verify ✅ DONE
6. 进入 paper 写作阶段（5/8 后）✅ STARTING（见 §12 final inventory）

---

## 12. Final experiment inventory (paper-writing prep, 2026-05-09)

完整盘点所有实验 + 图，标注每项的状态、source、Outline section。Paper 写作直接 reference 此表。

### §12.1 实验运行总览

| Run tag | Target | TRAFFIC_SEQ | seg count | Job ID(s) | Status | Source dir |
|---|---|---|---|---|---|---|
| sequential_seed42 | Qwen 4B | 10×24K seq R1+R2 | 10 | 81622 | ✅ FULL | `figures/sequential_seed42/` |
| sequential_seed43 | Qwen 4B | 同上，seed=43 | 10 | 82105 | ✅ FULL | `figures/sequential_seed43/` |
| shuffled_seed42 | Qwen 4B | 240K shuffled | 10 | 82186 | ✅ FULL | `figures/shuffled_seed42/` |
| shuffled_seed43 | Qwen 4B | 同上，seed=43 | 10 | 82456 | ✅ FULL | `figures/shuffled_seed43/` |
| phase6_codetwice_seed42 | Qwen 4B | 6×24K math/code/code/cs/fin/chat | 6 | 83542 | ✅ FULL | `figures/phase6_codetwice_seed42/` |
| phase6_codetwice_seed43 | Qwen 4B | 同上，seed=43 | 6 | 84544 | ✅ FULL | `figures/phase6_codetwice_seed43/` |
| phase6_4round_codereuse_seed42 | Qwen 4B | 20×24K 4-round repeat | 20 | 83541 | ✅ FULL | `figures/phase6_4round_codereuse_seed42/` |
| phase6_4round_codereuse_seed43 | Qwen 4B | 同上，seed=43 | 20 | 84691 | ✅ FULL | `figures/phase6_4round_codereuse_seed43/` |
| phase7_llama_sequential_seed42 | Llama 8B | 10×24K seq R1+R2 | 10 | 85090 | ✅ FULL | `figures/phase7_llama_sequential_seed42/` |
| phase7_llama_codetwice_seed42 | Llama 8B | 同 phase6 codetwice | 6 | 86424 (clean) | ✅ FULL | `figures/phase7_llama_codetwice_seed42/` |
| phase7_llama_4round_seed42 | Llama 8B | 同 phase6 4round | 20 | 90438 (force_archive) | ✅ FULL | `figures/phase7_llama_4round_seed42/` |
| phase8_replay_seed42 | Qwen 4B | 15×var stratified replay | 15 | 89372 | ✅ FULL | `figures/phase8_replay_seed42/` |
| phase8_replay_reservoir_seed42 | Qwen 4B | 15×var 1% reservoir replay | 15 | 89377 | ✅ FULL | `figures/phase8_replay_reservoir_seed42/` |
| phase8_qwen_replay_mitigation | (3-way comparison) | seq vs A vs B' | — | — | ✅ FULL | `figures/phase8_qwen_replay_mitigation/` |
| ablate_accumulate8_codetwice_seed42 | Qwen 4B | §5.8.4 Variant B accum=8 | 6 | 90274 | ✅ FULL 6/6 | `results/ablate_accumulate8_codetwice_seed42/` |
| ablate_l2reg_codetwice_seed42 | Qwen 4B | §5.8.4 Variant C wd=0.01 | 5/6 | 90440 | ✅ partial (segs 1+2 used, sufficient for drop_btw) | `results/ablate_l2reg_codetwice_seed42/` |
| throughput_analysis | (4-run aggregate) | seq+codetwice+4round + Llama codetwice | — | — | ✅ FULL (3056 cells) | `figures/throughput_analysis/` |

**Bench wave (frozen-eval)**：
- `phase6_codetwice_seed42` bench wave 83828 ✅ 360 cells
- `phase6_4round_codereuse_seed42` bench wave 83989 ✅ 1200 cells
- `phase7_llama_codetwice_seed42` bench wave 86890→ingest_event_log ✅ 360 cells (clean)
- `phase7_llama_4round_seed42` bench wave: 初轮 87738+87739 跑 86046 partial (112/120 ckpts)；5/10 job 94129 补跑 missing iter_56501-60001 8 个 ckpts，120/120 现已完整 (`frozen_eval_trajectory_phase7_llama_4round.csv` 1200 rows)。

### §12.2 论文 Figure 索引（按 section 顺序）

paper Section 顺序的 figure 总表，详细 path + source + 状态：

| Fig | Outline § | Path | 状态 |
|---|---|---|---|
| 3 | §5.1 | `figures/sequential_seed42/06_AL_vs_requests.png` | ✅ |
| 4 | §5.1 | `figures/sequential_seed42/03_forgetting_R1_vs_R2.png` | ✅ |
| 5 | §5.1 | `figures/sequential_seed42/05_round2_recovery_dynamics.png` | ✅ |
| 6 | §5.2.2 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | ✅ 4-run |
| 7 | §5.2.2 | `figures/comparison_runs/03_forgetting_delta_per_run.png` | ✅ 4-run |
| 10 | §5.3 | `figures/phase6_codetwice_seed42/al_segment_bins_pct.png` | ✅ |
| 11 | §5.4.1 | `figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | ✅ |
| 12 | §5.4.1 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png` | ✅ |
| 13 | §5.4.3 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png` | ✅ |
| 14 | §5.4.3 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png` | ✅ |
| **15** | **§5.5** | **`figures/phase6_anchor_isolation_comparison.png`** | ✅ **HEADLINE Qwen** |
| 16 | §5.3.2 | `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` | ✅ |
| 17 | §5.4.4 | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` | ✅ |
| 18 | §5.4.2 | `figures/phase6_4round_codereuse_seed42/live_al_round_progression.png` | ✅ |
| 19 | §5.4.3 | `figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png` | ✅ |
| **20** | **§5.6.4** | **`figures/phase7_anchor_isolation_comparison_llama.png`** | ✅ **HEADLINE Llama，已 refresh w/ 90438** |
| 21 | §5.6.2 | `figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png` | ✅ |
| 22 | §5.6.3.a | `figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png` | ✅ 120/120 ckpts (refreshed 5/10 after job 94129) |
| 23 | §5.6.1 | `figures/phase7_llama_sequential_seed42/03_forgetting_R1_vs_R2.png` | ✅ |
| 24 | §5.6.2 | `figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png` | ✅ |
| 25 | §5.6.3 | `figures/phase7_llama_4round_seed42/al_segment_bins_pct.png` | ✅ refreshed (90438 full) |
| 26 | §5.6.1 | `figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png` | ✅ |
| 27 | §5.6.1 | `figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png` | ✅ |
| **28** | **§5.7.1** | **`figures/phase8_qwen_replay_mitigation/03_replay_mitigation_combined.png`** | ✅ **HEADLINE Mitigation** |
| 29 | §5.7.2 | `figures/phase8_qwen_replay_mitigation/02_trajectory_3way.png` | ✅ |
| 30 | §5.7.1 | `figures/phase8_replay_seed42/01_acc_len_trajectory.png` | ✅ |
| 31 | §5.7.1 | `figures/phase8_replay_reservoir_seed42/01_acc_len_trajectory.png` | ✅ |
| 32 | §5.7.1 | `figures/phase8_replay_seed42/al_segment_bins_pct.png` | ✅ |
| 33 | §5.7.1 | `figures/phase8_replay_reservoir_seed42/al_segment_bins_pct.png` | ✅ |
| (5.6.3.b/c Llama ΔR3→R4 + start AL) | §5.6.3.b/c | `figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png`, `live_al_round_progression.png`, `start_al_round_progression__start.png` | ✅ all refreshed (90438) |
| 30/31 (per-layer attn_k heatmap) | §5.8.2 | `figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png`, `figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png` | ✅ cross-seed |
| (throughput cross-domain heatmap + slope) | §5.8.3 | `figures/throughput_analysis/*.png` | ✅ 4-run aggregate |

跨 seed 同结构 figures (phase6_*_seed43)：均 ✅（10-bis、11-bis、12-bis、13-bis、14-bis、15-bis、18-bis）

**Cross-checked 2026-05-09**：59 figure refs in Outline+README，all exist on disk (full python script verification)。

### §12.3 已知 missing / not budgeted

| 项 | 状态 | 影响 | 决策 |
|---|---|---|---|
| ~~Llama 4round bench wave on 90438 ckpts~~ | ✅ DONE 5/10 | job 94129 补跑 missing 8 ckpts iter_56501-60001；120/120 ckpts 现已完整 | resolved |
| Per-layer Frobenius on Llama 8B 4round | NOT DONE | §5.8.2 cross-target | **不需要**：cross-seed Qwen <1% delta 已 nail artifact-defense；cross-target 是 nice-to-have，不是必需 |
| Phase 7 Llama replay variant (跨 target replay) | NOT DONE | §5.7 Llama replay supplement | OK：paper §5.7 写"Qwen 上证明 mitigation works"；Llama replay 列入 future work |
| Adaptive replay trigger | NOT DONE | §5.7 supplement | OK：固定 schedule paper claim 干净；adaptive 写到 future work |
| Qwen3-1.7B scaling sanity | NOT DONE | §5.8 supplement | OK：per-layer 已 deliver，不需要 scaling 替代 |

### §12.4 Headline numbers (paper writing reference)

度量约定：drop = next_round_start − prev_round_end，**drop < 0 = forgot**。
跨 target 比较用 \|drop\| 或 ratio = drop / R1_end，绝对数值不可直接比。

3 个 paper 主结论：

1. **HEADLINE Qwen 18× isolation \|drop\| ratio** (Outline §4.6 / Fig 15)：codetwice −0.022 / 4round −0.388 → **\|drop\| 18× ratio**（cross-seed seed=43 复测 16.5×）
2. **HEADLINE Llama 2.5× absolute \|Δ\|** (§5.4 / Fig 15-Llama)：codetwice +0.032 / 4round −0.893 → \|Δ\| 0.925 vs Qwen 0.366 = **2.5× absolute**。Cross-target ratio 上 Qwen mean −12.5% vs Llama mean −14.7%，gap 主要来自 code (Qwen −16.9% vs Llama −29.7%, 1.76×)
3. **HEADLINE Mix of Speculators (MoS) proposal** (Outline §6)：5 个 frozen specialist drafts (per-domain 24K 重新采样 + 多 epoch 训到 plateau) + Oracle label routing，把 forgetting 从训练问题转为 inference-time routing。Same-compute B2 baseline (5×24K mix) 做对照。实验数据待 specialists 训完 + bench 结果 aggregate（参考本 README §0 当前进度的 Phase 8 行）

> Phase 8 Replay 数据（Variant A −67.6%/B' −55.4% on math）保留在本 README §11
> 作为历史记录；由于测量位置 shift + production 不能注入合成请求，已不进
> paper Outline §6（paper 主推 MoS）。

3 个 reviewer-defense 主结论：

4. **Engineering artifact 反驳** (Outline §7.3)：accumulate=8 −0.0275, wd=0.01 −0.0235, control −0.0219 — \|Δ vs A\| 全部在 noise floor 0.0018 上 1-3×；isolation effect \|drop\| 0.388 = **14× larger** than max engineering effect
5. **Cross-seed reproducibility** (Outline §4.5 + §4.6 + Fig 15-bis)：seed42 vs seed43 attn_k <1% delta；4round drop_btw cross-seed std ~0.005；\|drop\| ratio 18× / 16.5× 都很稳
6. **Per-layer mechanism** (Outline §7.1 / Fig 34)：late training attn_k 是位移最大层（avg 0.132，> attn_q 0.120 > attn_v 0.057）+ 11-组总位移 1.60→0.64 整体衰减 + cross-seed reproducible → mechanism level evidence
