# Aurora-demo1

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个已知弱点：cold-start AL 上升慢，以及 online ceiling
是否低于 shuffle-pretrain。

详细方案见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。codex review prompt 见
[CODEX_REVIEW_PROMPT.md](CODEX_REVIEW_PROMPT.md)。

## 当前进度（2026-04-27）

| Phase | 状态 | 备注 |
|---|---|---|
| Phase 0：setup_aurora.sh | ✅ 完成 | aurora env (python=3.12) + `_sglang` fork @ `0f2df937` + sglang.patch 全装好；HF cache 复用 demo2 已有的 `~/.cache/huggingface/hub/models--Qwen--Qwen3-4B` (7.6GB) |
| Phase 0：preflight.sh | ✅ 通过 | 三个 onlinesd jsonl + math eval（400 行）齐；leakage 检查 0 重叠；HF cache 命中 |
| Phase 0.5：retrain init drafts | ⏳ 等队列 | 三个 sbatch 已（或将）进入 H200 队列；目前两节点都被 jhli + intern003 占着，等释放 |
| Phase 1：static_refs_bench | ⏳ 待 | Phase 0.5 全 done 后跑 |
| Phase 2：smoke run | ⏳ 待 | Phase 1 done 后必跑（强制校准 hot-swap / event_log / 端口）|
| Phase 3-5：Run-Unseen / Included / Oracle | ⏳ 待 | smoke 通过后 sbatch |
| Phase 6：snapshot bench wave | ⏳ 待 | 三个 run 都 done 后跑 |
| Phase 7：analysis 出图 | ⏳ 待 | 登录节点 |

## 立即下一步（按顺序提交即可）

### 1. 排队 Phase 0.5 三个重训作业（不阻塞 shell）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 一次性丢三个进队列；H200 一空就跑（如果两节点同时空，会并行两个）
JOB_CHAT=$(sbatch --parsable experiments/Aurora-demo1/train_init_drafts.sh chat)
JOB_MIX=$(sbatch  --parsable experiments/Aurora-demo1/train_init_drafts.sh mixed)
JOB_MATH=$(sbatch --parsable experiments/Aurora-demo1/train_init_drafts.sh math)
echo "Phase 0.5 jobs: chat=$JOB_CHAT mixed=$JOB_MIX math=$JOB_MATH"

# 监控
squeue -u $USER -t PENDING,RUNNING
```

每个 job 1.5h（8×H200 单节点）；如果 jhli + intern003 释放掉两个节点，前两个会并行 → Phase 0.5 总长 ~3h；都串行 ~4.5h。

### 2. 三个全 COMPLETED 后，软链 + 静态参考线

```bash
bash experiments/Aurora-demo1/prepare_initial_drafts.sh           # 软链 + 架构 sanity（20/4 head）
sbatch experiments/Aurora-demo1/static_refs_bench.sh              # Phase 1，~30 min
```

### 3. Smoke run（**必跑**，不能跳）

```bash
sbatch --time=01:00:00 experiments/Aurora-demo1/run_aurora_unseen.sh smoke 42
# 等 ~1h，看 logs/aurora_unseen_smoke_*.log；通过判据见 EXPERIMENT_PLAN.md §5 Phase 2
# 任何一项 fail 立即停下来排查，不要进 Phase 3
```

### 4. 三个 full run（串行；H200 两节点空闲时可手工并行）

```bash
sbatch experiments/Aurora-demo1/run_aurora_unseen.sh   full 42   # ~4h
sbatch experiments/Aurora-demo1/run_aurora_included.sh full 42   # ~4h
sbatch experiments/Aurora-demo1/run_aurora_oracle.sh   full 42   # ~2h
```

> **两节点并行（手工）**：在 sbatch 命令上加 `--nodelist=gpuh2001`/`gpuh2002`：
> ```bash
> sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/run_aurora_unseen.sh   full 42 &
> sbatch --nodelist=gpuh2002 experiments/Aurora-demo1/run_aurora_included.sh full 42 &
> ```
> 节省 4h。两 run 都是 single-node 自包含，无跨节点 IPC。
>
> **重跑同一 (run_name, seed)**：脚本对已有非空 `checkpoints/<tag>/checkpoints/`
> 默认 fail-fast，避免新旧 snapshot 混入轨迹。如确实要 force：
> ```bash
> sbatch --export=ALL,FORCE=1 experiments/Aurora-demo1/run_aurora_unseen.sh full 42
> ```
> 旧产物会被归档到 `<tag>.bak.<timestamp>/`，不会丢。

### 5. Snapshot bench wave + 分析

```bash
sbatch experiments/Aurora-demo1/snapshot_bench_wave.sh                     # Phase 6 ~2h
python experiments/Aurora-demo1/analysis/al_trajectory.py \
    --trajectory-csv experiments/Aurora-demo1/results/al_trajectory.csv \
    --static-refs   experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/al_trajectory.png \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv
python experiments/Aurora-demo1/analysis/al_vs_exposure.py \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --out experiments/Aurora-demo1/figures/al_vs_exposure.png
python experiments/Aurora-demo1/analysis/cold_start_metrics.py \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --out experiments/Aurora-demo1/figures/cold_start_summary.md \
    --bootstrap 1000
python experiments/Aurora-demo1/analysis/alpha_k_per_snapshot.py \
    --checkpoints-root experiments/Aurora-demo1/checkpoints \
    --eval-jsonl /data/home/chuyi2024/rw/speculative-decoding/SpecForge/cache/dataset/onlinesd_eval_math.jsonl \
    --out experiments/Aurora-demo1/figures/alpha_k_final.png
```

## 目录

```
experiments/Aurora-demo1/
├── EXPERIMENT_PLAN.md             # 实验方案（执行前读这个）
├── README.md                      # 本文件，跑完后回填 Findings
├── setup_aurora.sh                # Phase 0: clone vendor/aurora + 建 conda env
├── preflight.sh                   # Phase 0: 无 GPU 数据/路径 sanity
├── train_init_drafts.sh           # Phase 0.5: 用 Aurora draft_config.json 重训 chat/mixed/math
├── prepare_initial_drafts.sh      # Phase 0.5: 软链 final epoch 到 init_drafts/
├── static_refs_bench.sh           # Phase 1: Aurora env 同环境 static AL 重测
├── run_aurora_{unseen,included,oracle}.sh  # Phase 3-5: 三个 Aurora online run
├── snapshot_bench_wave.sh         # Phase 6: 8-GPU wave bench 所有 snapshots
├── tools/
│   ├── stable_id.py               # sha1(first_user_turn) 稳定 ID for leakage 检查
│   ├── dump_run_meta.py           # 落 run_meta.json (git/sglang/cuda/yaml/seed)
│   └── ingest_event_log.py        # trainer event_log.jsonl + bench results → 时间轴 csv
├── analysis/
│   ├── al_trajectory.py           # 主图：AL vs wall-clock，3 曲线 + 95% CI + static refs
│   ├── al_vs_exposure.py          # 副图：AL vs n_samples_ingested
│   ├── cold_start_metrics.py      # T_catchup / ceiling_gap / init_importance + bootstrap CI
│   └── alpha_k_per_snapshot.py    # final snapshot 的 α₀..α₅ 分解
├── vendor/aurora/                 # togethercomputer/aurora clone（gitignored）
├── init_drafts_train/             # Phase 0.5 训出来的中间 ckpt
├── init_drafts/                   # final epoch 软链（chat/mixed/math，Aurora 20/4 head）
├── checkpoints/                   # Aurora 三个 run 各自的 iter_* dump
├── results/                       # bench jsonl + run_meta + static_refs.csv
├── figures/                       # 出图
└── logs/                          # SLURM stdout/stderr
```

## 两节点并行（可选，省 ~7h）

hmt03 上 `gpuh2001` 与 `gpuh2002` 都是 8×H200 节点；Aurora 单 run 是 single-node 自包含，
没有跨节点通信需求。HF cache 走 NFS，gpuh2002 无出网 DNS 也能读。

并行触发方式（Phase 3+4 同时提交，节点通过 sbatch `--nodelist` 指定，**不是脚本参数**）：

```bash
sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/run_aurora_unseen.sh   full 42 &
sbatch --nodelist=gpuh2002 experiments/Aurora-demo1/run_aurora_included.sh full 42 &
wait
sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/run_aurora_oracle.sh   full 42
```

Phase 0.5 的三个 domain 重训也可类似 ping-pong 跨节点跑，~5h → ~3h（同样
通过 sbatch `--nodelist` 指定节点）。

**N=1 总预算**：串行 ~20h / 两节点并行 ~13h。

## Findings

待跑完后回填。建议结构：

- 三条 AL 轨迹的特征（cold-start 速度、稳态、ceiling）
- T_catchup / ceiling_gap / init_importance 的 bootstrap CI 数字
- α_k 分解告诉我们 AL 上升来自哪几步 token
- 与 demo2 的差异（spec config / arch / online vs offline）
- 下一步改进的入口（better init / RL schedule / hybrid online+offline）

## 待问师兄的问题

见 [EXPERIMENT_PLAN.md §8](EXPERIMENT_PLAN.md)。
