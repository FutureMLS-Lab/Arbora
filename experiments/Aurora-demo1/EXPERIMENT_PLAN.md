# Aurora-demo1: Cold-start & Domain-shift AL 轨迹实验

## 1. 目的

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932，"When RL Meets Adaptive Speculative Training"）的 online speculator training-serving 闭环，量化两个已知弱点：

1. **Cold-start AL 上升慢**：从一个未见过该 domain 的 draft 起步，AL 要花多久爬到合理水平？
2. **Online 训练 ceiling 是否低于 shuffle-pretrain**：在线学久了能否追上一个一开始就在该 domain 上训过的 specialist draft？

为下一步算法改动（更快 cold-start / 更高 ceiling）准备 baseline。

## 2. 核心实验

| 实验 | Init draft | Online traffic | 用意 |
|---|---|---|---|
| **Exp-A Run-Unseen** | `init_drafts/chat`（Aurora 架构重训）| math 流量 | 测 cold-start：从完全没见过 math 的 draft 开始 |
| **Exp-B Run-Included** | `init_drafts/mixed`（Aurora 架构重训，含 10K math 样本）| math 流量 | 测 ceiling：从一个见过点 math 的 draft 开始 |
| **Exp-C Run-Oracle** | `init_drafts/math`（Aurora 架构重训）| math 流量 | 测 specialist 上限：online RL 能否再涨过 specialist 起点 |

三条 AL 轨迹叠在同一张 wall-clock 图上 + Phase 1 同环境重测的 static refs（chat/mixed/math 各自 init 时的 AL）作参考线。

## 3. 两个硬阻塞（已确认）

### 3.1 Draft 架构不兼容 → 必须重训 init drafts

| 字段 | demo2 SpecForge | Aurora |
|---|---:|---:|
| `num_attention_heads` | **32** | **20** |
| `num_key_value_heads` | **8** | **4** |

demo2 ckpt 不能直接 load 进 Aurora。**Phase 0.5 用 SpecForge `train_eagle3.py` + Aurora 的 `draft_config.json` 重训 chat / mixed / math 三个 draft**（每 ~1.5h on 8×H200，串行 ~5h）。

### 3.2 Spec config 默认 (5,1,6) ≠ demo2 (3,1,4) → 静态参考线必须重测

Aurora `run.sh` 默认 `SPEC_NUM_STEPS=5, SPEC_EAGLE_TOPK=1, SPEC_DRAFT_TOKENS=6`。demo2 历史数字（chat→math=2.49 / mixed→math=3.10 / math→math=3.24）来自 (3,1,4)，**完全不可比**。**Phase 1 在 Aurora env 下用 (5,1,6) 重测三个 static ckpt**，得到本实验唯一有效的参考线。

## 4. 主终点 & 统计

- **Primary endpoint**：AL on `cache/dataset/onlinesd_eval_math.jsonl`，spec config `(BS=1, steps=5, topk=1, num_draft_tokens=6)`。
- **Secondary**：AL on mtbench/gsm8k；end-to-end throughput（tok/s）& median latency；α₀..α₅ 分解。
- **重复**：默认 N=1（seed=42）跑通 → 若 Exp-A vs Exp-B 末端差 < 0.15 触发 N=2（加 seed=1337）。
- **判据**（替代固定阈值）：
  - `T_catchup` = Exp-A 达到 `mean(Exp-B[t<10min])` 的 wall_clock_min
  - `ceiling_gap` = `mean(Exp-B[t>180]) − mean(Exp-C[t>60])`，bootstrap 95% CI
  - `init_importance` = `mean(Exp-B 末端) − mean(Exp-A 末端)`，95% CI

## 5. 硬件 & Aurora 模式

8×H200 单节点，`external-with-draft` 模式：
- GPU 0–3：trainer（`TRAIN_GPUS=4`）
- GPU 4–7：SGLang serving（`SGLANG_GPUS="4,5,6,7"`, `SGLANG_TP_SIZE=4`）
- mooncake：`protocol: tcp`（hmt03 无 RDMA NIC 也跑得了）

## 6. 时长预算

| 阶段 | 时长 | 资源 |
|---|---|---|
| Phase 0：setup_aurora.sh + preflight.sh | ~1h | 登录节点 |
| **Phase 0.5：重训 chat/mixed/math 三个 init drafts** | **~5h** | 8×H200 串行 |
| Phase 1：static refs 重测（spec config (5,1,6)）| ~30 min | 8×H200 wave |
| Phase 2：smoke run（强制校准）| ~1h | 8×H200 |
| Phase 3：Run-Unseen seed=42 | 4h | 8×H200 |
| Phase 4：Run-Included seed=42 | 4h | 8×H200 |
| Phase 5：Run-Oracle seed=42 | 2h | 8×H200 |
| Phase 5.5：N=2 扩展（仅 trigger 时）| +8h | optional |
| Phase 6：snapshot bench wave | ~2h | 8×H200 wave |
| Phase 7：analysis 出图 | ~30 min | 登录节点 |
| **N=1 合计** | **~20h** | |
| **N=2 合计** | **~31h** | |

## 7. 端到端执行

```bash
# Phase 0
bash experiments/Aurora-demo1/setup_aurora.sh
bash experiments/Aurora-demo1/preflight.sh

# Phase 0.5
for d in chat mixed math; do
  sbatch --wait experiments/Aurora-demo1/train_init_drafts.sh "$d"
done
bash experiments/Aurora-demo1/prepare_initial_drafts.sh

# Phase 1
sbatch --wait experiments/Aurora-demo1/static_refs_bench.sh

# Phase 2
sbatch --wait --time=01:00:00 experiments/Aurora-demo1/run_aurora_unseen.sh smoke

# Phase 3-5
sbatch --wait experiments/Aurora-demo1/run_aurora_unseen.sh full 42
sbatch --wait experiments/Aurora-demo1/run_aurora_included.sh full 42
sbatch --wait experiments/Aurora-demo1/run_aurora_oracle.sh full 42

# Phase 5.5 (only if cold_start_metrics.py --check-n2-trigger says yes)
# sbatch --wait experiments/Aurora-demo1/run_aurora_unseen.sh full 1337
# sbatch --wait experiments/Aurora-demo1/run_aurora_included.sh full 1337

# Phase 6
sbatch --wait experiments/Aurora-demo1/snapshot_bench_wave.sh

# Phase 7
python experiments/Aurora-demo1/analysis/al_trajectory.py \
    --results-dir experiments/Aurora-demo1/results \
    --static-refs experiments/Aurora-demo1/results/static_refs/static_refs.csv \
    --out experiments/Aurora-demo1/figures/al_trajectory.png \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --ci 0.95
python experiments/Aurora-demo1/analysis/al_vs_exposure.py \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --out experiments/Aurora-demo1/figures/al_vs_exposure.png
python experiments/Aurora-demo1/analysis/cold_start_metrics.py \
    --csv experiments/Aurora-demo1/figures/al_trajectory.csv \
    --out experiments/Aurora-demo1/figures/cold_start_summary.md \
    --bootstrap 1000
python experiments/Aurora-demo1/analysis/alpha_k_per_snapshot.py \
    --snapshots experiments/Aurora-demo1/checkpoints/{unseen_seed42,included_seed42,oracle_seed42}/iter_FINAL \
    --out experiments/Aurora-demo1/figures/alpha_k_final.png
```

## 8. 待问师兄的 2 个问题

1. **磁盘 snapshot dump 频率字段**：`config.yaml` 里 `decode.weight_sync_interval=50` 是 mooncake **RAM 同步**，磁盘 dump 间隔似乎在另一个字段。
2. **SpecForge 训出的 ckpt 当 init draft 是否需要额外文件**？担心 `t2d.pt` / `d2t.pt` mapping、`generation_config.json` 等 hidden 要求。

> **建议给师兄的一句话消息**：
> "师兄，要在 `qwen3-4b-external-with-draft` 模式下用一个 SpecForge 训出来（同样 draft_config.json 架构）的 EAGLE3 ckpt 当 init draft，做 traffic-shift 实验。两个问题：(1) 磁盘 snapshot dump 频率配在哪个字段？(2) init draft 路径是不是只要 `DRAFT_MODEL=/path/to/ckpt` 就行，对 ckpt 目录里要包含什么文件有没有 hidden 要求？"

## 9. 核心交付物

`experiments/Aurora-demo1/figures/`：

| 文件 | 内容 |
|---|---|
| `al_trajectory.png` | x=wall_clock_min, y=AL@math500，3 曲线（unseen/included/oracle）+ 95% CI 阴影 + 3 条 static refs 参考水平线 |
| `al_vs_exposure.png` | 副图：x=n_samples_ingested |
| `al_trajectory.csv` | 原始 (run, seed, iter, t_unix, wall_clock_min, n_samples, AL_math500, AL_mtbench, AL_gsm8k, throughput_tok_s) |
| `static_refs.csv` | Phase 1 重测的 chat/mixed/math × 3 eval AL |
| `cold_start_summary.md` | T_catchup / ceiling_gap / init_importance + bootstrap 95% CI |
| `alpha_k_final.png` | 三个 final snapshot 的 α₀..α₅ 分解 |
| `run_meta.json` × N | 每个 run 的复现元数据 |
