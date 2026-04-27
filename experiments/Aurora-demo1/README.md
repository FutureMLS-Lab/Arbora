# Aurora-demo1

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个已知弱点：cold-start AL 上升慢，以及 online ceiling
是否低于 shuffle-pretrain。

详细方案见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。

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

## 快速开始

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# Phase 0
bash experiments/Aurora-demo1/setup_aurora.sh
bash experiments/Aurora-demo1/preflight.sh

# Phase 0.5 — 必做（demo2 ckpt 因 head count 不兼容不能直接用）
for d in chat mixed math; do
  sbatch --wait experiments/Aurora-demo1/train_init_drafts.sh "$d"
done
bash experiments/Aurora-demo1/prepare_initial_drafts.sh

# Phase 1
sbatch --wait experiments/Aurora-demo1/static_refs_bench.sh

# Phase 2 smoke 必做
sbatch --wait experiments/Aurora-demo1/run_aurora_unseen.sh smoke 42

# Phase 3-5 — 可串行也可两节点并行（见下）
sbatch --wait experiments/Aurora-demo1/run_aurora_unseen.sh full 42
sbatch --wait experiments/Aurora-demo1/run_aurora_included.sh full 42
sbatch --wait experiments/Aurora-demo1/run_aurora_oracle.sh full 42

# Phase 6
sbatch --wait experiments/Aurora-demo1/snapshot_bench_wave.sh

# Phase 7
python experiments/Aurora-demo1/analysis/al_trajectory.py \
    --results-dir experiments/Aurora-demo1/results \
    --static-refs experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/al_trajectory.png \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --ci 0.95
python experiments/Aurora-demo1/analysis/cold_start_metrics.py \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --out experiments/Aurora-demo1/figures/cold_start_summary.md \
    --bootstrap 1000
```

## 两节点并行（可选，省 ~7h）

hmt03 上 `gpuh2001` 与 `gpuh2002` 都是 8×H200 节点；Aurora 单 run 是 single-node 自包含，
没有跨节点通信需求。HF cache 走 NFS，gpuh2002 无出网 DNS 也能读。

并行触发方式（Phase 3+4 同时提交）：

```bash
sbatch experiments/Aurora-demo1/run_aurora_unseen.sh full 42 gpuh2001 &
sbatch experiments/Aurora-demo1/run_aurora_included.sh full 42 gpuh2002 &
wait
sbatch --wait experiments/Aurora-demo1/run_aurora_oracle.sh full 42 gpuh2001
```

每个 sbatch 脚本接受第三个参数 `<nodelist>`，默认空（让 SLURM 自选）。

Phase 0.5 的三个 domain 重训也可类似 ping-pong 跨节点跑，~5h → ~3h。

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
