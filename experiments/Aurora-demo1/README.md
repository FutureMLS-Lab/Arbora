# Aurora-demo1 — Sequential domain-shift forgetting in online speculator training

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化 sequential domain shift 下的 forgetting。EMNLP 投稿。

**Paper truth source**：`Outline.md`（数据 / 表 / 图 / 实验设计）。本 README
只跟 phase tracking、命令、bug 沉淀；冲突时 Outline 胜。

**新 session 入口**：

1. 读 `AGENTS.md` §0（项目状态、SSH、conda、commit format）
2. 读 `Outline.md`（paper 结构 + 量化结果）和 / 或 `Summary.md`（advisor 精简版）
3. 看 §1 当前状态 → §4 命令速查

---

## §1 当前状态

| Phase | 状态 | 备注 |
|---|---|---|
| 0：setup_aurora.sh + preflight | ✅ | aurora env (py3.12) + `_sglang` fork @ `0f2df937` |
| 0.5：baseline pretrain (round1 / round1_2) | ✅ | 见 §9.2 archived（baseline_round1_2 反直觉细节） |
| 1：static refs bench | ✅ | job 81279 |
| 2：smoke (10 × 1K) | ✅ | 经多轮 startup bug 修复后通过（§6.1） |
| 3：sequential / shuffled seed=42 | ✅ | jobs 81622 (sequential 9.58h) / 82186 (shuffled 10.12h) |
| 4-5：PER_SEGMENT scaling | ✅ 不进 forgetting paper | 见 §9.3 archived (Scylla data-axis split-out) |
| 6：codetwice / 4round Qwen 4B | ✅ | jobs 83542 (codetwice 6h) / 83541 (4round 18h22m) + bench 83828/83989 |
| **Fig 15 — Qwen 18× isolation \|drop\| ratio** | ✅ | `figures/phase6_anchor_isolation_comparison.png` |
| 6-bis：cross-seed seed=43 | ✅ | jobs 84541-84833。ratio **16.5×** |
| 7：Llama-3.1-8B 跨 target | ✅ | jobs 86046 / 90438 / 等。**Fig 15-Llama \|Δ\| = 2.5× Qwen** |
| 7-补：Llama 4round bench missing ckpts | ✅ 5/10 | job 94129，120/120 ckpts 完整 |
| Per-layer Frobenius + throughput + engineering ablation | ✅ | §7.1-§7.3 Outline |
| Independent paper audit (3 轮 codex review) | ✅ 5/11 | V1/V2/V3 全部 resolved |
| **Phase 8 MoS retrain chain（5/12 凌晨事故后重训）** | 🏃 RUNNING | 见下方 |

**Phase 8 MoS（当前进行中）**：

| Item | Job | Status |
|---|---|---|
| 5 specialist + b2_mix 训练 | 97230 mos_train_all | ✅ COMPLETED 02:54:09 @ gpuh2002 + tar 备份 + chmod -R a-w |
| MoS-Oracle bench (20 cells) | 97231 | 🏃 RUNNING @ gpuh2002 |
| B2 same-compute bench (20 cells) | 97232 | ⏸ PENDING (dependency afterok 97230) |
| Finalize aggregate + plot | 97233 | ⏸ PENDING (dependency afterany 97231:97232) |

详细数字 / figure 路径 / per-experiment finding → `Outline.md` §4-§6。

历史 status 详 §7 per-phase log。

---

## §2 目录结构

```
experiments/Aurora-demo1/
├── README.md                     # 本文件（phase 跟踪 + 命令 + bug 沉淀）
├── Outline.md                    # paper 大纲 + 完整 figure 索引（truth source）
├── Summary.md                    # advisor review 精简版
├── REVIEW_PROMPT.md (repo root)  # codex review prompt
├── setup_aurora.sh               # Phase 0 vendor + env setup
├── preflight.sh                  # Phase 0 sanity
├── train_baseline.sh             # Phase 0.5
├── static_refs_bench.sh          # Phase 1
├── _run_aurora_core.sh           # Aurora run 共享 core
├── run_aurora_sequential.sh      # Phase 2/3 wrapper
├── run_phase6_*.sh               # Phase 6 codetwice / 4round wrappers
├── run_phase7_llama_*.sh         # Phase 7 Llama wrappers
├── run_aurora_replay.sh          # Phase 8 replay (archived, §9.1)
├── train_specialist.sh           # Phase 8 MoS specialist 训练
├── train_all_mos_with_backup.sh  # MoS 6-variant 串行训练 wrapper（含 tar 备份）
├── bench_mos.sh                  # MoS-Oracle / B2 bench wave wrapper
├── finalize_mos_bench.sh         # aggregate + plot
├── snapshot_bench_*.sh           # 各 phase bench wave
├── tools/
│   ├── build_traffic_segments.py
│   ├── build_specialist_data.py  # Phase 8 specialist data 采样
│   ├── parse_sglang_log.py       # SGLang log → live AL CSV
│   ├── patch_eagle3_hf.py        # DCP → HF (绕开 vendor bug, §5.3)
│   ├── ingest_event_log.py       # bench wave → frozen_eval_trajectory.csv
│   ├── monitor_aurora_run.py     # 只读进度监控
│   ├── doctor_aurora_demo1.py    # 一键体检 + 冗余清理建议
│   ├── aggregate_mos_bench.py    # MoS bench → per-domain AL
│   ├── verify_runsh_patch.py     # vendor run.sh patch 验证
│   ├── auto_resubmit.sh          # SLURM 自动 RESUME 重投
│   └── track_sequential_job.py   # SLURM 视角只读状态检查
├── analysis/
│   ├── al_segment_bins.py                  # segment 内 AL 分桶
│   ├── live_al_round_drops_4round.py       # 4round live-AL drops
│   ├── start_al_round_progression_4round.py# 5 domain × 3 window × 4 round
│   ├── compare_codetwice_vs_4round_anchor.py # Fig 15
│   ├── forgetting_metrics_4round.py        # 4-round occurrence-based metrics
│   ├── frozen_eval_trajectory.py           # bench wave → trajectory plots
│   ├── plot_mos_comparison.py              # MoS Fig 37
│   ├── plot_AL_vs_requests.py
│   ├── plot_phase3_results.py
│   ├── compare_runs.py
│   ├── per_layer_forgetting.py             # §7.1 Frobenius
│   └── sequential_trajectory.py            # 主图 (legacy 2-round)
├── specialist_train_*/           # MoS specialist ckpts (gitignored)
├── specialist_ckpt_backup/       # tar.gz 备份 (gitignored)
├── checkpoints/, results/, logs/, vendor/aurora/  (gitignored)
└── figures/                      # tracked PNG + summary.txt per run
```

---

## §3 环境约定 + 关键 gotchas

### §3.1 Conda env

两套 env，用错 `ModuleNotFoundError`。详细见 `AGENTS.md` §0.7。判断规则：脚本入口
import `aurora.*` / `_sglang` → `aurora` env；其它 → `specforge` env。

| 步骤 | env |
|---|---|
| Aurora 训练（脚本内自动 activate） | aurora |
| `tools/convert_to_hf.py` 或 `tools/patch_eagle3_hf.py`（DCP→HF） | aurora |
| 所有 analysis / 出图 / `benchmarks/bench_eagle3.py` | specforge |
| Cluster ad-hoc git/sbatch/squeue | specforge |

### §3.2 RUN_NAME 不要带 `_seed42` 后缀

`_run_aurora_core.sh` 里 `run_tag="${RUN_NAME}_seed${SEED}"` 自动追加 `_seed<S>`。
**RUN_NAME 不要自带 `_seed42` 后缀**，否则 run_tag 出现 `*_seed42_seed42` 双后缀。

### §3.3 DCP → HF：用 `patch_eagle3_hf.py`，不能用 vendor `convert_to_hf.py`

Aurora 自带 `vendor/aurora/tools/convert_to_hf.py` 在 **no-prune 模式**下有 2 个 bug
（EAGLE3 vocab-pruning, draft_vocab=32000, target=151936）：

1. drop t2d/d2t（line 189-190 显式 `continue` 跳过）——这两个是 32000-pruned-draft
   ↔ 151936-target 的双向映射表，SGLang 装载必需
2. mis-set draft_vocab_size = vocab_size = 151936（line 212，应该 32000）

结果：bench wave `AssertionError: self.org_vocab_size=151936 ... loaded_weight.shape[output_dim]=32000`。

正解：`tools/patch_eagle3_hf.py` 从 DCP 读全部 16 个 key（含 t2d/d2t），strip
`model_state.model.draft_model.` 前缀，cast bfloat16，写 `draft_vocab_size=32000` config。

### §3.4 SBATCH log vs trainer log

| 文件 | 内容 | 怎么找 |
|---|---|---|
| **SBATCH log** `logs/aurora_<run_tag_base>_<jobid>.log` | orchestration：`[traffic] segment N`, `segment N done` | 按 jobid 拼路径，**别 glob `_*.log`** |
| **trainer log** `logs/aurora_<run_tag>_trainer.log` | per-step `acc=X, acc_len=Y` 行 | `cat results/<run>/trainer_log_path.txt` 一锤定音 |

注意 `<run_tag_base>`（`phase6_4round_codereuse`）vs `<run_tag>`
（`phase6_4round_codereuse_seed42`）不同。所有分析脚本只吃 trainer log
（`LOG_FILE`），通过 `trainer_log_path.txt` 一锤定音；或读 cleanup 阶段抽好的
`acc_len_per_step.tsv`。

### §3.5 Bench script 限制

- glob 写死为 `phase6_codetwice_seed*` / `phase6_4round_codereuse_seed*`。改
  RUN_NAME 后缀（如 `phase6_codetwice_v2`）需同步改 bench 脚本 line 60
- `*smoke* continue` fallback：循环开头的 `case` 兜底跳过 smoke runs
- SBATCH 资源：`72 cores / 1200G / --gres=gpu:8`（commit `e86255c`）

### §3.6 AL convention（详 Outline Appendix B）

- 全文 AL = K' = **接受 draft tokens 数（不含 bonus token）**，范围 [0, K=5]
- 本仓库实测 SGLang `accept_length` 与 trainer `simulated_acc_len` 同 scale
  （phase6_codetwice math steady-state：trainer 3.042 ≈ SGLang 3.075）
- 所有 analysis pipeline 直接输出 raw scale，不做减法

| 来源 | Where to read | Scale |
|---|---|---|
| Aurora trainer log → `al_segment_bins.csv` | live-AL §4.2-§4.6, §7.3 | raw |
| SGLang bench JSON `accept_length` | `*_results_*.jsonl` 原始 | raw |
| `ingest_event_log.py` → `frozen_eval_trajectory_*.csv` | frozen-eval §4.4/§4.5/§5.2/§5.3 | raw |
| `aggregate_mos_bench.py` → `mos_bench_*/aggregate.csv` | MoS §6.2 | raw |
| `plot_mos_comparison.py` → `comparison_summary.csv` / `comparison_3way.png` | §6.2 对比图 | raw |

> `plot_AL_vs_requests.py:391-392` 的 `axhline(y=1.0)` 是 random init chance accept_length 红线，跟 floor convention 无关。

### §3.7 输出物（cluster-only artifacts）

| 文件 | 内容 |
|---|---|
| `results/<run>/run_meta.json` | 复现元数据（git commit / sglang version / yaml dump / port allocation / traffic seq） |
| `results/<run>/traffic_timeline.csv` | (start_unix, end_unix, exit_code, n_samples) per segment |
| `results/<run>/acc_len_per_step.tsv` | trainer log 抽 per-step `acc=X, acc_len=Y`（cleanup 自动产，~20MB/run） |
| `results/<run>/al_segment_bins.csv` | `al_segment_bins.py` 输出，pct + reqs 两套 binning 合并 |
| `results/<run>/trainer_log_path.txt` / `sglang_log_path.txt` | log 路径单一来源 |
| `logs/aurora_<run_tag>_<jid>.log` | SBATCH log |
| `logs/aurora_<run_tag>_trainer.log` | trainer log per-step（2026-04-30 起确定性命名） |
| `results/<run>/sglang.log` | SGLang 请求级 log（log level=2，每 run 1+GB） |
| `checkpoints/<run>/...` | trainer DCP ckpt（每 ~3.5GB；sequential ~50/run；4round 120/run） |
| `specialist_train_<v>/epoch_*_step_*/{config,model.safetensors}` | Phase 8 MoS HF ckpts（385MB each） |
| `specialist_ckpt_backup/all_specialists_<jid>_<ts>.tar.gz` | 防御性 tar 备份（~1.9GB） |

> figures/ 全 commit 到 git；results/ + logs/ + checkpoints/ + vendor/ + `specialist_train_*` 全 gitignored。完整 figure 索引在 `Outline.md` Appendix A。

### §3.8 `0-match` 的 cleanup 行为

`_run_aurora_core.sh` cleanup 阶段 `grep -E 'acc=...' "$LOG_FILE" | nl > acc_tsv || true` 有 `|| true` 兜底。0-match 结果是空 tsv + stderr WARN，整体 SBATCH job 仍 exit 0。

---

## §4 命令速查

### §4.1 进度监控

```bash
# 直接锁定 jobid（推荐）
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --job-id <JOBID> --watch 30

# 或一次性快照
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --run-dir experiments/Aurora-demo1/results/<run_tag>
```

### §4.2 一键体检

```bash
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py --repo-root "$(git rev-parse --show-toplevel)"
```

跑 `bash -n` + `py_compile` + `verify_runsh_patch.py`，最后打印建议 `rm` 命令（只打印不删）。

### §4.3 Phase 3 sequential / shuffled

```bash
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42
AURORA_SEGMENTS_DIR=cache/dataset/aurora_segments_shuffled RUN_NAME=shuffled \
    sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42

# 主图 + 跨 run 对比
RUN=experiments/Aurora-demo1/results/sequential_seed42
python experiments/Aurora-demo1/tools/parse_sglang_log.py \
    --log $(cat "$RUN/sglang_log_path.txt") --out "$RUN/live_trace.csv" --fallback-mtime
python experiments/Aurora-demo1/analysis/plot_phase3_results.py "$RUN"
python experiments/Aurora-demo1/analysis/compare_runs.py \
    --runs sequential_seed42 shuffled_seed42 \
    --out experiments/Aurora-demo1/figures/comparison_runs
```

### §4.4 Phase 6 codetwice / 4round

```bash
# Smoke
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh smoke 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh smoke 42

# Full：codetwice 6×24K ~6h；4round 20×24K ~18-30h
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 42
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 42

# Cross-seed
sbatch experiments/Aurora-demo1/run_phase6_codetwice.sh full 43
sbatch experiments/Aurora-demo1/run_phase6_4round_codereuse.sh full 43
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

所有 code 槽都是 `round1/code`（anchor，4 次 byte-identical）；md5 验证 +
`--no-shuffle` + `--temperature 0` → byte-identical 输入。

### §4.5 Phase 6 bench wave（DCP → HF → bench → 出图）

```bash
conda activate aurora    # DCP 读 API 在 aurora env

# 单 ckpt debug
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --iter-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42/checkpoints/iter_0000501

# 全量 run（每 ckpt ~20s；36 ckpts ≈ 12 min；-f 强制重做）
python experiments/Aurora-demo1/tools/patch_eagle3_hf.py \
    --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42
```

期望产物：`iter_xxx/hf/{config.json, model.safetensors}`（draft_vocab_size=32000，含 t2d/d2t）。**别 pipe 到 `tail`**（buffer 卡住，看着像挂了）。

Bench wave：

```bash
rm -f experiments/Aurora-demo1/results/failures.log
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh
sbatch experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh
```

资源：72c / 1200G / `--gres=gpu:8`。Wave avg ~17 min。实测：codetwice 360 cells/45 waves = 9h09m；4round 1200 cells/150 waves = 30h+。第一 wave 全 fail（failures.log 出现 8 行）→ 立即 `scancel`。

### §4.6 分析 pipeline (live AL + frozen-eval)

```bash
RUN=experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42

# (1) segment 内分桶
python experiments/Aurora-demo1/analysis/al_segment_bins.py \
    --results-dir $RUN --bin-pct 1 --bin-reqs 1000 \
    --out-csv $RUN/al_segment_bins.csv \
    --out-plot-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/al_segment_bins

# (2) 4round live-AL drops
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

# (5) frozen-eval trajectory (bench wave 完成后)
python experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_4round_codereuse.csv \
    --timeline-csv $RUN/traffic_timeline.csv \
    --out-prefix experiments/Aurora-demo1/figures/$(basename $RUN)/frozen_eval_trajectory

# (6) 4round forgetting metrics
python experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py \
    --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_4round_codereuse.csv \
    --timeline-csv $RUN/traffic_timeline.csv \
    --out experiments/Aurora-demo1/figures/$(basename $RUN)/forgetting_metrics_4round.md
```

### §4.7 Phase 8 MoS retrain chain

```bash
# 同 sbatch 内串行训练 + tar 备份 + chmod -R a-w
JID_TRAIN=$(sbatch --parsable experiments/Aurora-demo1/train_all_mos_with_backup.sh)

# bench 两 variant dependency
JID_MOS=$(sbatch --parsable --dependency=afterok:$JID_TRAIN \
            experiments/Aurora-demo1/bench_mos.sh mos_oracle)
JID_B2=$(sbatch --parsable --dependency=afterok:$JID_TRAIN \
           experiments/Aurora-demo1/bench_mos.sh b2_mix)

# finalize (any-state dependency 保证 fire)
sbatch --dependency=afterany:${JID_MOS}:${JID_B2} \
       experiments/Aurora-demo1/finalize_mos_bench.sh
```

### §4.8 Run backup recipe

```bash
for RUN in sequential_seed42 shuffled_seed42 phase6_codetwice_seed42 phase6_4round_codereuse_seed42; do
  TS=$(date +%Y%m%d_%H%M%S)
  BD=experiments/Aurora-demo1/results/${RUN}_FINAL_$TS
  SRC=experiments/Aurora-demo1/results/$RUN
  [[ -d "$SRC" ]] || continue
  mkdir -p "$BD"
  cp "$SRC/traffic_timeline.csv" "$BD/"
  cp "$SRC/run_meta.json" "$BD/" 2>/dev/null
  [[ -f "$SRC/acc_len_per_step.tsv" ]] && cp "$SRC/acc_len_per_step.tsv" "$BD/"
done
```

---

## §5 Bug catalog

Phase-agnostic 合并 catalog。每条 bug 包含 root cause + fix commit + lesson。Phase 7 RESUME ckpt-loss 之类 lesson 已 catalog 到 `AGENTS.md` §0.5.*。

### §5.1 Aurora run startup（Phase 2 smoke）

`_run_aurora_core.sh` 已把这些路径全堵上：

| Job | Symptom | Root cause | Fix |
|---|---|---|---|
| 81393 | `8.8.8.8` IP 探测失败 | GPU 节点离线 | LOCAL_IP 改 `hostname -I` 多备选 |
| 81403/14/15/16 | patch 语法/verify 失败 | sed/python rewrite 漏命中 | `_patch_aurora_runsh` 严格化 + `verify_runsh_patch.py` |
| 81418 | Ray head 端口落入 worker port 范围 | range 规划错 | Ray worker port range 收窄独立区间 |
| 81419 | `SCRIPT_DIR/config.yaml` 指错路径 | patched run.sh 放 cache 下 | 放回 vendor 边上 |
| 81427 | `LOCAL_IP=127.0.0.1` vs Ray live IP | LOCAL_IP 选错 | 优先选 `172.16.*` / `192.168.*` |
| 81428 | Qwen3-4B 不完整 cache + Mooncake libstdc++ | repo cache 缺 shard / 子进程拿系统 libstdc++ | 显式 HF snapshot path + `LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...` |
| 81430 | SGLang bind 34300 失败 | Ray worker 占了 SGLang port | `--min-worker-port`/`--max-worker-port` 限 range |
| 81433 | `RAY_WORKER_MIN_PORT=83300` 超 65535 | port_seed 算法错 | `_pick_free_port_range` 收窄合法区间 |
| 81434 | callback `/health` 600s 没起来 | 默认 wait 偏小 | `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT` 可配置（建议 2400s） |
| 81502 | smoke 通过 | — | 全部 fix 后第一个 smoke 完整跑过 10 段 |

### §5.2 Phase 3 / 6 期间已修

| # | Bug | Symptom | Fix |
|---|---|---|---|
| 1 | Stale artifacts protection | `FATAL: rerun would mix old+new` | 2026-05-01 起 smart auto-FORCE：上次不完整 → 自动 archive；完整完成 → 仍要 `FORCE=1` |
| 2 | 8h 时限 | 16h run 被 slurm 8h 默认 kill | `--time=72:00:00`（cluster cap 3 天） |
| 3 | `SGLANG_GPUS=4` 误用 | `CUDA error: invalid device ordinal` | `SGLANG_GPUS` 是 `CUDA_VISIBLE_DEVICES` 值，不是数量 |
| 4 | Per-segment timeout 30 min | full PER_SEG=24K ~57 min → exit=124（phase6_4round 83528 踩此坑） | 默认改 14400s（commit `e0839a0`） |
| 5 | Ray dashboard_agent_http 52365 collision | `worker_ports trying to use port 52365` | `_run_aurora_core.sh` patch 跳过含 52365 的 range |
| 6 | Mooncake 端口被占 | `bind 56210: Address already in use` | 重提（不同 jobid → 不同 port_seed） |
| 7 | trainer step → segment 映射错 | 早期 ~26% 步错归到隔壁 domain | timestamp-based 映射（commit `bf3e698`） |
| 8 | DP=2 trainer log rank duplicated TSV | 每步两行同时间戳 → fig 01 数据 2× 步数 | dedupe（commit `018458c`） |
| 9 | summary.txt path bug | 多 run summary 互相覆盖 | 写到 `figures/<run>/`（commit `ad12974`） |
| 10 | Bench wave `--time` 估算偏小 | 老注释 "3 min/wave"，实测 ~17 min/wave | codetwice=20h / 4round=60h |
| 11 | vendor convert_to_hf no-prune 双 bug | 见 §3.3 | `tools/patch_eagle3_hf.py` |
| 12 | seed=43 shuffled 84544 seg 6 cache-flush race | SGLang `update_weights` 与 in-flight request 的 `cache_flush` 竞争 → `AssertionError` | retry 84833 未复发；route-1 fork patch 文档化为 fallback |
| 13 | Frozen-eval ckpt→seg 映射 even-split 错 17% | 按 ckpt index 等分推 segment，trainer step rate 跨 domain 不均 | timeline-based 映射（commit `e3c6c99`） |
| 14 | Pre-commit + shebang executable bit | 20 个带 shebang 脚本未 `chmod +x` → CI hook 报错 | `chmod +x` 全部（commit `8c16d5e`） |

**SGLang weight-update cache-flush race**（bug 12 深入）：seg 6 trainer 推送新权重，`scheduler_update_weights_mixin.update_weights` → `cache_flush`，但 KV cache 仍持有 in-flight request（`#running-req: 1`）触发 `AssertionError`。84833 重提（同 commit、不同 jobid → 不同 port_seed / 时序窗口）通过——race 复现率经验上低（4/4 cross-seed 中 1 次首发失败、retry 即过）。**当前策略：监测，不主动 patch**。Deferred fallback：route-1 root-cause patch（fork `vendor/aurora/_sglang` 在 `update_weights` 前 drain in-flight request）；route-2 trainer-side `pause-serving` 协议；route-3 scheduler 端 bounded retry。

### §5.3 Phase 7 Llama 期间已修

| # | Bug | Symptom | Fix commit |
|---|---|---|---|
| L1 | sglang patch 部分 apply（85081 smoke fail） | `launch_server.py: unrecognized arguments: --enable-spec-training-mooncake`，setup_aurora.sh fall through 到 WARN 没真正 apply | `20e3a42`：setup_aurora.sh 加 auto-recover（从 patch 抽 `+++ b/` 路径，删 untracked 同名重试） |
| L2 | draft fp16 vs target bf16 dtype mismatch（85088 smoke fail） | `RuntimeError: mat1 and mat2 dtype` 在 `qkv_proj`；EAGLE3 draft hidden states fp32 → target qkv_proj fp16 | `e09813d`：configs 改 bfloat16 + setup_aurora.sh §6.5 vendor patch 加 `torch_dtype=bfloat16` |
| L3 | Llama codetwice 85091 seg 1 SGLang race | seg 0 done 后 SGLang server 死亡，seg 1 `Server not reachable after 300s` | 无需 code fix（同 §5.2 bug 12 race）；auto_resubmit + RESUME 已验证：85092 重投跳过 seg 0 直接 seg 1 |
| L4 | bench wave 85700 wave 1 port collision | `EADDRINUSE` on 39841（torch.dist rendezvous） + nccl_port random | `4e4db4f`：`bench_eagle3.py` 读 `NCCL_PORT_OVERRIDE` env 转 `--nccl-port`；wrapper 设 `MASTER_PORT=$((40000 + gpu*1000))` + `NCCL_PORT_OVERRIDE=$((50000 + gpu*100))` |
| L5 | `al_segment_bins.py` 对 RESUME run 报 7 segments（应 6） | `load_segments` 没过滤 timeline.csv 里 exit_code≠0 行（fail row + retry row 共存） | `8058245`：3 处 `load_segments` + `per_seg_requests_from_timeline` 加 `exit_code != 0` 过滤 |
| **L6 SERIOUS** | Phase 7 codetwice frozen_eval 表 seg 0 缺失 + 所有 ckpt 偏移 | 85091 seg 0 跑完但 save_interval=500 没存 ckpt；85092 RESUME 时 trainer 新开 step 1（不携带 85091 counter）→ iter_0000501 是 85092 seg 1 中段，所有 ckpt 比对应 segment 名晚半段 | clean re-run 86424（archived 旧数据）；**RESUME 应保留 trainer step counter**（未实施）或 segment-bookend save。Lesson: RESUME 路径要在分析层 surface 结构性影响 |
| L7 | snapshot_bench glob 误匹配 archived dir | 86890 启动时 glob `phase7_llama_codetwice_seed*` 匹配 `.resume_partial.*` → 实际 660 cells（应 360） | 中途 `mv archived_dir .archive_ckpts/` 让 glob 不再匹配 + scancel 用 `ingest_event_log` 生成 360-row CSV |
| L8 | trainer log file 同名 append 污染 tsv | `aurora_phase7_llama_codetwice_seed42_trainer.log` 不带 jobid，3 次 run append → step→time first occurrence 拿 85091 timestamp → 86424 ckpts 映射全错 | `tail -n +15284` 截到 86424 step 1 起；future fix: trainer log filename 加 jobid |
| L9 | snapshot_bench `FILTER_ITER_MIN/MAX` 失效 | Bash `[[ "0028001" -gt "$MAX" ]]` 把 leading-zero 当 octal，"8"/"9" invalid octal → 全 1120 cells pass（应 560） | `1638a74`：用 `$((10#$inum))` base-10 prefix 强制 decimal |
| **L10 SERIOUS** | `RESUME_FROM_TIMELINE` catastrophic ckpt-loss | 89912 RESUME 模式补 86046 partial 18→20 segs；trainer init 不读 `latest_checkpointed_iteration.txt`，从 random init 开 step 1（loss=10.47, acc_len=0）→ 覆盖原 ckpts | clean-up：删 12 corrupted iter dirs + TSV truncate + restore `latest_checkpointed_iteration.txt`。**Decision: `RESUME_FROM_TIMELINE` DEPRECATED（AGENTS.md §0.5.5）**，partial run 必须 force_archive 重跑。90438 force_archive 14h06m 干净 20/20 替换 86046 |

### §5.4 Phase 8 MoS 期间（5/12 凌晨事故）

| # | Bug | Symptom | Fix |
|---|---|---|---|
| **M1 SERIOUS** | 94641 b2_mix bench 02:15-02:31 区间所有 `specialist_train_*/epoch_*_step_*` ckpt dirs 外部消失 | wave-1 math+code 8 cells ✓；wave-2/3 cs/fin/chat 12 cells `OSError: Can't load config` 全 fail | Codebase audit 排除内部代码（无 `rm` / `mv` / `git clean` 触及 specialist_train_*）；suspected cluster cleanup / tmpwatch。重训 chain 97230 加防御：(a) tar.gz 备份独立路径；(b) `chmod -R a-w` 只读锁；(c) `bench_mos.sh::bench_one` pre-flight ckpt existence assertion，避免再 wave-2/3 浪费 17min × 12 重蹈覆辙 |

### §5.5 已经被否的假设（避免重跑）

- **lr=3e-5 ablation**：lower lr 学得更慢，**不**改善稳定性。smoke 里看到的"震荡"是正常 stochastic noise。结论：保持 `lr=1e-4`
- **trainer DP=4（8-GPU full）**：调试期间风险太高，未尝试
- **revert `13d8c6b`**："从 AL 跌幅检测段边界"实验性改动；residual 比 timestamp-based 大 10× → 回滚
- **Per-token α_k metric**：原计划用 bench wave 输出每 K-th 位置的 accept rate 做细粒度 ablation。本轮没跑——live-AL drop + frozen-eval AL 已经够覆盖 RQ1/2/3
- **`RESUME_FROM_TIMELINE`**：见 L10，deprecated，永远 force_archive 重跑

---

## §6 SLURM Job Appendix

按时间排序，所有 phase 主要 job 都在这里。

| Date | Job ID | Run tag | Status | Notes |
|---|---|---|---|---|
| 2026-04-2x | 81190 | baseline_round1 (5ep) | ✅ 2h17m | epoch_4_step_37500 |
| 2026-04-2x | 81189 | baseline_round1_2 (5ep) | ✅ 4h35m | epoch_4_step_75000 |
| 2026-04-2x | 81279 | static refs bench (2×5 cells) | ✅ | round1_2 在 5/5 反低于 round1 (§9.2) |
| 2026-04-2x | 81299/81366 | baseline_round1_2 5→8 ep | ✅ | 仍 4/5 低于 round1 → 主图只画 baseline_round1 |
| 2026-04-2x | 81393-81434 | Phase 2 smoke startup bugs | FAILED chain | 见 §5.1 |
| 2026-04-2x | 81502 | Phase 2 smoke | ✅ | 第一个 smoke 跑完 |
| 2026-04-2x | 81622 | sequential_seed42 | ✅ 9.58h @ gpuh2001 | full 10×24K = 240K |
| 2026-04-2x | 82105 | sequential_seed43 | ✅ | cross-seed |
| 2026-04-2x | 82186 | shuffled_seed42 | ✅ 10.12h @ gpuh2002 | |
| 2026-04-2x | 82456 | shuffled_seed43 | ✅ | cross-seed |
| 2026-04-3x | 83541 | phase6_4round_codereuse_seed42 | ✅ 18h22m | 20×24K = 480K |
| 2026-04-3x | 83542 | phase6_codetwice_seed42 | ✅ 6h | 6×24K = 144K |
| 2026-04-3x | 83828 | bench wave phase6_codetwice | ✅ 9h09m | 360 cells |
| 2026-04-3x | 83989 | bench wave phase6_4round | ✅ 30h+ | 1200 cells |
| 2026-05-0x | 84541-84833 | seed=43 cross-seed | ✅ | codetwice + 4round + sequential + shuffled |
| 2026-05-0x | 84544 | phase6_codetwice_seed43 | ✅ retry 84833 | bug 12 race retry |
| 2026-05-0x | 84691 | phase6_4round_codereuse_seed43 | ✅ | cross-seed |
| 2026-05-05 | 85089 | phase7_llama_sequential_smoke | ✅ 35:25 | smoke 通过 |
| 2026-05-05 | 85090 | phase7_llama_sequential_seed42 | ✅ 7:33h @ gpuh2001 | full |
| 2026-05-05 | 85091 | phase7_llama_codetwice_seed42 | FAILED 47:31 | seg 1 SGLang race，auto_resubmit |
| 2026-05-05 | 85092 | phase7_llama_codetwice_seed42 (RESUME) | ✅ 4:26:34 | 6/6 完整但 §5.3 L6 ckpt 偏移 |
| 2026-05-05 | 86424 | phase7_llama_codetwice_seed42 (clean re-run) | ✅ 4:54:28 | 36 ckpts canonical |
| 2026-05-05 | 85700 | bench wave phase7_llama_codetwice (broken) | CANCELLED 25min | port collision §5.3 L4 |
| 2026-05-05 | 85924 | bench wave phase7_llama_codetwice | ✅ 6:01:21 | 但 §5.3 L6 ckpt 偏移 → archived |
| 2026-05-06 | 86890 | bench wave phase7_llama_codetwice v2 | CANCELLED 8h+ | glob 误匹配 §5.3 L7 → ingest_event_log 拿 360-row |
| 2026-05-05 | 86046 | phase7_llama_4round_seed42 (partial) | CANCELLED 14:00 | 18/20 segs done, seg 18 SGLang race |
| 2026-05-08 | 89912 | phase7_llama_4round_seed42 RESUME (86046 partial) | FAILED | §5.3 L10 ckpt-loss |
| 2026-05-08 | 90438 | phase7_llama_4round_seed42 force_archive | ✅ 14h06m @ gpuh2001 | canonical 20/20 |
| 2026-05-06 | 87738 | bench wave phase7_llama_4round (half 1) | ✅ 19h | 550 cells, 跑 86046 partial |
| 2026-05-06 | 87739 | bench wave phase7_llama_4round (half 2) | ✅ 18h | 570 cells, 并行 @ gpuh2001 |
| 2026-05-10 | 93894 | bench wave phase7_llama_4round (missing) | FAILED | 49 ckpts unpatched |
| 2026-05-10 | 94129 | bench wave phase7_llama_4round (missing, patched) | ✅ | 80 cells, 120/120 ckpts 完整 |
| 2026-05-07 | 89372 | phase8_replay_seed42 (Variant A) | ✅ 10:14h | archived，§9.1 |
| 2026-05-07 | 89377 | phase8_replay_reservoir_seed42 (Variant B') | ✅ 10:11h | archived，§9.1 |
| 2026-05-08 | 90274 | ablate_accumulate8_codetwice_seed42 (Variant B) | ✅ 7h08m | engineering ablation §7.3 |
| 2026-05-08 | 90440 | ablate_l2reg_codetwice_seed42 (Variant C) | ✅ 5h17m partial 5/6 | engineering ablation §7.3 |
| 2026-05-10 | 94123 | MoS response gen (5 specialists) | ✅ ~7h | |
| 2026-05-10 | 94125 | MoS response gen (b2_mix 115K) | ✅ ~8h | |
| 2026-05-11 | 94640 | MoS-Oracle bench (interim) | ✅ 5/11 19:47 | OVERALL 2.83 vs B1 2.38 = +0.45 |
| 2026-05-12 02:31 | 94641 | B2 bench (interim) | **FAILED** | §5.4 M1：12/20 cells ckpt 消失 fail |
| 2026-05-12 02:31 | 94781 | MoS finalize (interim) | ✅ 11s | partial aggregate（B2 只 2/5 domain） |
| 2026-05-12 06:13 | 97230 | mos_train_all (retrain chain) | ✅ 02:54:09 | 6 ckpts + tar 备份 + chmod 锁 |
| 2026-05-12 09:07 | 97231 | bench mos_oracle (retrain) | 🏃 RUNNING | |
| 2026-05-12 09:07 | 97232 | bench b2_mix (retrain) | ⏸ PENDING | dependency afterok 97230 |
| 2026-05-12 09:07 | 97233 | mos_finalize (retrain) | ⏸ PENDING | dependency afterany 97231:97232 |

详细数字 / per-experiment finding → Outline §4-§7。

---

## §7 Per-phase historical log

每 phase 只放 1-2 段总结 + 关键 walltime。所有数字 / 表 / 图 在 Outline；所有 job ID 在 §6。

### §7.1 Phase 3 (sequential / shuffled, seed=42, Qwen 4B)

10 段 × 24K = 240K reqs。sequential：math→code→cs→fin→chat × 2 round。shuffled：每段 5-domain uniform mix。**§4.2 / §4.3 paper main**：sequential 5/5 domain R1→R2 drop 全 < 0（mean −0.296）；shuffled 全平滑无 drop → forgetting 来自 isolation 不是数据顺序。

详 Outline §4.2-§4.3。

### §7.2 Phase 6 (codetwice / 4round, Qwen 4B)

codetwice 6×24K: math, code¹, code², cs, fin, chat（code¹ code² byte-identical）→ same-domain back-to-back drop −0.022 (noise)。4round 20×24K = 4 轮 × 5 domain（code anchor 4 次 byte-identical）→ ΔR1→R2 −0.388。**Fig 15 HEADLINE**：byte-identical code prompts in two isolation regimes = **18× |drop| ratio**。cross-seed seed=43 复测 16.5×。

详 Outline §4.4-§4.6。

### §7.3 Phase 7 (Llama-3.1-8B cross-target)

把 Phase 6 byte-identical 重跑：sequential / codetwice / 4round。**Fig 15-Llama HEADLINE**：codetwice +0.032 / 4round −0.893，|Δ| = 0.925 = **2.5× Qwen** absolute。Llama R4 比 Qwen 高 +0.85（spec-dec ceiling 更高），但 forgetting 也更显著。Walltime 实测：Llama 比 Qwen 快 ~20%（H200 内存带宽优化）。

详 Outline §5。

### §7.4 Phase 8 (MoS proposal, Qwen 4B, 进行中)

5 个 frozen specialist + B2 same-compute mix + Oracle label routing。MoS-Oracle bench 94640 完成：OVERALL +0.45 vs B1 (interim)。**5/12 02:31 specialist_train_* ckpt dirs 外部消失事件**（详 §5.4 M1）触发完整重训 chain 97230-97233（含 tar 备份 + chmod 锁 + pre-flight ckpt assertion）。

详 Outline §6。

---

## §8 Archived experiments (not in paper)

### §8.1 Phase 8 Replay variants (89372 / 89377)

> **SUPERSEDED**: paper §6 改用 MoS proposal。Replay 数据保留作 historical record + reproducibility。

Variant A (stratified per-domain held-out) + Variant B' (1% reservoir random)，15 段 sequential + 5 mini-replay slot。Replay 数据 source = `pool[48K:50K]` held-out（与 §4.2 240K bench 零重叠）。

**Headline mitigation (commit dcd1d6e)**:

| domain | seq baseline drop | Variant A reduction | Variant B' reduction |
|---|---:|---:|---:|
| math | +0.617 | **−67.6%** | **−55.4%** |
| code | +0.335 | −22.1% | −26.7% |
| commonsense | +0.332 | −15.9% | −12.8% |
| finance | +0.152 | −4.5% | −7.6% |
| chat | +0.046 | −0.2% | +16.4% |

不进 paper 原因：(a) 测量位置 shift 模糊 forgetting 因果链；(b) production 不能注入合成请求；MoS proposal (§6) 是更合适的 inference-time mitigation。

Figures: `figures/phase8_replay_*/`, `figures/phase8_qwen_replay_mitigation/`。

### §8.2 baseline_round1_2 反直觉 (Phase 1)

baseline_round1_2 (240K shuffled) 在 5/5 eval domain AL **反低于** baseline_round1 (120K shuffled) 0.03–0.12。续训 8 epoch 后仅 code 一项超过。判定：N=200 prompts × 1 rep 噪声 / 240K 5 epoch 欠训。主图只画 baseline_round1。

| domain | round1 (5ep) | round1_2 (5ep) | round1_2 (8ep) | Δ8ep vs round1_5ep |
|---|---:|---:|---:|---:|
| chat | 2.32 | 2.26 | 2.275 | -0.05 |
| code | 2.58 | 2.58 | 2.612 | +0.03 |
| commonsense | 2.34 | 2.31 | 2.329 | -0.01 |
| finance | 2.29 | 2.22 | 2.252 | -0.03 |
| math | 3.60 | 3.48 | 3.520 | -0.08 |

### §8.3 Phase 4-5 PER_SEGMENT scaling (Scylla split-out)

5/5 domain 三点 PER_SEGMENT log-linear 拟合 R² ≥ 0.97，slope b ∈ [0.64, 1.26]。**Scylla 论文（arxiv:2505.07858）的 data-axis log-linear law 直接推广到 online sequential 设定**。

这条研究线属另一篇 paper，不进 forgetting paper。Phase 4/5 figures 已存档不再继续。

---

## §9 Final inventory + missing items

### §9.1 Source dir 总览

完整 inventory + Outline 引用见 Outline §4-§7。这里只列 source dir：

```
results/sequential_seed42/                       Qwen, seq 240K (81622)
results/sequential_seed43/                       seed=43 cross-seed (82105)
results/shuffled_seed42/                         Qwen, shuf 240K (82186)
results/shuffled_seed43/                         seed=43 cross-seed (82456)
results/phase6_codetwice_seed42/                 Qwen, 6×24K (83542) + bench 83828
results/phase6_codetwice_seed43/                 cross-seed (84544)
results/phase6_4round_codereuse_seed42/          Qwen, 20×24K (83541) + bench 83989
results/phase6_4round_codereuse_seed43/          cross-seed (84691)
results/phase7_llama_sequential_seed42/          Llama, 10×24K (85090)
results/phase7_llama_codetwice_seed42/           Llama, 6×24K (86424 clean) + bench 86890→ingest
results/phase7_llama_4round_seed42/              Llama, 20×24K (90438 force_archive) + bench 87738/87739/94129
results/phase8_replay_seed42/                    Variant A archived (89372)
results/phase8_replay_reservoir_seed42/          Variant B' archived (89377)
results/ablate_accumulate8_codetwice_seed42/     §7.3 Variant B (90274)
results/ablate_l2reg_codetwice_seed42/           §7.3 Variant C (90440, partial 5/6)
results/mos_bench_mos_oracle/                    Phase 8 MoS-Oracle bench (94640 interim → archived; 97231 RUNNING)
results/mos_bench_b2_mix/                        Phase 8 B2 bench (97232 PENDING)
specialist_train_<domain>/                       Phase 8 specialists (97230 done, 6/6 ckpts)
specialist_ckpt_backup/                          tar.gz 防御性备份
figures/throughput_analysis/                     §7.2 4-run aggregate
```

### §9.2 Headline numbers

度量约定：drop = next − prev (drop < 0 = forgot)。跨 target 用 |drop| 或 ratio。

| # | Result | Number | Outline ref |
|---|---|---|---|
| 1 | Qwen 18× isolation |drop| ratio | codetwice −0.022 / 4round −0.388, cross-seed 16.5× | §4.6 / Fig 15 |
| 2 | Llama 2.5× absolute |Δ| | codetwice +0.032 / 4round −0.893, |Δ| 0.925 vs Qwen 0.366 | §5.4 / Fig 15-Llama |
| 3 | MoS-Oracle vs B1 | +0.45 on 5/5 (+19.4%, interim) | §6.2 / Fig 37 |
| 4 | Engineering artifact 反驳 | accum=8 −0.0275, wd=0.01 −0.0235, control −0.0219; 14× < isolation 0.388 | §7.3 / Fig 36 |
| 5 | Cross-seed reproducibility | attn_k <1% delta; drop_btw cross-seed std ~0.005 | §4.5/§4.6/§7.1 |
| 6 | Per-layer mechanism | attn_k 0.132 > attn_q 0.120 > attn_v 0.057 (late training) | §7.1 / Fig 34 |

### §9.3 Missing / not budgeted

| 项 | 状态 | 决策 |
|---|---|---|
| Per-layer Frobenius on Llama 8B 4round | NOT DONE | cross-seed Qwen <1% delta 已 nail artifact-defense；cross-target nice-to-have |
| Phase 7 Llama replay variant | NOT DONE | paper §5.7 写 "Qwen 上证明 mitigation works"；Llama replay → future work |
| Adaptive replay trigger | NOT DONE | 固定 schedule paper claim 干净；adaptive → future work |
| Qwen3-1.7B scaling sanity | NOT DONE | per-layer 已 deliver，不需要 scaling 替代 |
| Phase 8 B2 same-compute bench full 5/5 | 🏃 RUNNING | 重训 chain 97232 in flight，完成后回填 Outline §6.2 |

### §9.4 Figure index

> **Canonical figure index 在 `Outline.md` Appendix A**（Fig 1–37 + cross-seed bis + 跨 target 变体）。完整 paper figure 路径 + section 编号实时同步、所有 path 验证存在。

---

## §10 维护约定

新 Phase 进度（job 信息、bug 沉淀、命令、findings）一律记录在本 README 内（按既有 §3-§8 章节就近归位），不开新的 `PHASE*_RUN_NOTES.md`，除非用户明确要求拆分。

新加 bug → §5.1-§5.4；新加 job → §6 appendix；archived experiment → §8。
