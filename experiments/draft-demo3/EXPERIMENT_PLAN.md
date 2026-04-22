# draft-demo3 Experiment Plan (v3)

> Version: 2026-04-22 (codex+claude review merged, engineering-constrained)

---

## 0) Scope and hard grounding from demo2

本计划只建立在 demo2 已验证结论上，不重复假设：

1. demo2 §3.9：跨域掉分里 `vocab ~0%`，`capability ~100%`。
2. demo2 §5.9：`mixed→math=3.10` vs `mix_no_math→math=2.56`，`Δ=+0.54`。
3. demo2 §3.8：v2 `math specialist = 3.21`（注意不是 v1 的 3.24）。

因此 v3 的问题是：

> 从 **未见 math 域** 起点出发，如何以最低成本（数据/参数/训练）获得 math 增益并控制 non-math forgetting。

---

## 1) P0: before-anything engineering decisions

## 1.1 Base model lock (must pin)

- `D0 = experiments/draft-demo2/checkpoints_v2/mix_no_math/epoch_5_step_18750`
- 开跑前先冻结快照：

```bash
mkdir -p experiments/draft-demo3/base_ckpt
cp -r experiments/draft-demo2/checkpoints_v2/mix_no_math/epoch_5_step_18750 \
      experiments/draft-demo3/base_ckpt/mix_no_math_v2_epoch5
```

避免 demo2 后续重跑污染 v3 可复现性。

## 1.2 LoRA path is NOT implemented in repo yet

当前仓库训练入口无 `peft/lora` 参数；`scripts/train_eagle3.py` 仅有通用训练参数和 `--ckpt-dir`，并默认 `freeze_embedding()`。因此 LoRA 不是“现成可跑方法”，必须先二选一：

- **Path-A (推荐)**：先做 PEFT 集成（P0 工程任务）
- **Path-B**：用 partial-freeze 家族替代 LoRA（midlayer-only / mlp-only / attn-only / head-only）

> 结论：不完成 1.2，主网格不可开跑。

## 1.3 Required P0 script scaffold

```text
experiments/draft-demo3/
├── prepare_data_v3.py
├── prepare_shared_vocab_v3.py
├── train_v3.sh
├── bench_matrix_v3.sh
├── eval_alpha_v3.sh
├── merge_lora_and_bench.sh
└── analysis/
    ├── build_pareto.py
    ├── forgetting_heatmap.py
    ├── per_method_curves.py
    ├── trigger_step.py
    └── fit_predictor.py
```

---

## 2) Experimental definition (corrected)

## 2.1 Targets and baselines

- Main target domain: `math`
- Eval domains: `chat/code/commonsense/finance/math`
- Baseline from demo2 (direct reuse; no re-bench):
  - `AL(D0, chat/code/commonsense/finance/math) = 2.25 / 2.36 / 2.22 / 2.24 / 2.56`
- Reference ceilings:
  - practical ceiling: `mixed→math = 3.10`
  - specialist ceiling: `math specialist(v2) = 3.21`

## 2.2 k-grid and run accounting

- `k = {0, 100, 500, 1K, 5K, 10K, 20K, 40K}`
- methods（主集合）: `full-FT, LoRA-r4, LoRA-r16, rehearsal-10%, rehearsal-50%, head-only`
- `k=0` 只有 1 个 reference（D0），不是 6 个独立 run

Run count:
- main grid: `7×6 + 1 = 43 runs`
- densification（拐点区间）: 对 `{full-FT, LoRA-r16, rehearsal-10%}` 加 `k={2K,3K}`，+6 runs
- full-retrain ceiling ref（from-scratch on `D0_data ∪ k_new`, 非主网格 full-FT 点）: `k={5K,40K}`，+2 runs

## 2.3 Rehearsal implementation (explicit)

主线实现：**pre-built merged jsonl**（与 demo2 `prepare_data` 风格一致）

- `r=0.1`: `new:old = 90:10`
- `r=0.5`: `new:old = 50:50`
- old pool 默认使用整份 `onlinesd_mix_no_math_50k_with_resp.jsonl` 随机采样（天然 4 域各 25%）

近似假设：样本级比例近似 token 级比例。需先验证 math vs non-math 平均 token 长度差 <20%；若超阈值，补一个 token-balanced ablation。

---

## 3) Method implementation contract (must be codified)

## 3.1 Full-FT definition on EAGLE3 draft

`full-FT` = 除 embed_tokens 外全部可训练（因为训练脚本会调用 `freeze_embedding()`）。

## 3.2 Head-only definition

```yaml
head-only:
  unfreeze: [norm, lm_head]
  frozen: [fc, midlayer.*, embed_tokens, t2d, d2t]
```

## 3.3 LoRA definition (if Path-A chosen)

```yaml
LoRA-r4:
  target_modules: [q_proj, v_proj]
  alpha: 8
  dropout: 0.0

LoRA-r16:
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  alpha: 32
  dropout: 0.05
```

所有 LoRA run 训练后必须 `merge_and_unload` 保存为 full ckpt 目录，以兼容 demo2 benchmark 脚本。

## 3.4 Trainable-params sanity gate

每个 method 开跑前必须统计：
- `trainable_params`（绝对值）
- `trainable_ratio`（占 draft 总参数比）

若某方法过小（例如 <1%）导致训练信号过弱，需在主网格前调整（如 `LoRA-r4 -> LoRA-r8`）。

---

## 4) Training recipe table (small-k safe)

> 不可复用 demo2 的固定 `epoch=6, save_interval=3125, warmup_ratio=0.03`。

| Method | LR | Epoch rule | Warmup steps | Save interval | Early-stop | Notes |
|---|---:|---|---|---|---|---|
| full-FT | 2e-5 *(see note)* | `min(3, ceil(50K/k))` | `max(10, ceil(3%*steps))` | `epoch-end` if steps<120 else `ceil(steps/3)` | patience=2 | k=5K 先做 lr sweep `{1e-5,2e-5,5e-5}` |
| LoRA-r4 | 3e-4 | 3 | `max(10, 3%*steps)` | `epoch-end` if small-k | patience=2 | 仅在 Path-A 可用 |
| LoRA-r16 | 2e-4 | 3 | `max(10, 3%*steps)` | `epoch-end` if small-k | patience=2 | 主推低成本法 |
| head-only | 1e-4 | 3 | `max(10, 3%*steps)` | `epoch-end` if small-k | patience=2 | 稳定基线 |
| rehearsal-10% | 2e-4 | 3 | `max(10, 3%*steps)` | `epoch-end` if small-k | patience=2 | pre-built jsonl |
| rehearsal-50% | 2e-4 | 3 | `max(10, 3%*steps)` | `epoch-end` if small-k | patience=2 | pre-built jsonl |

### k-range operational rule (for scheduler robustness)

| k range | eBS suggestion | total-step regime | save strategy |
|---|---|---|---|
| `k≤500` | 4 (4GPU×bs1) | very short | 每 epoch 末必存 |
| `500<k≤5K` | 8 (8GPU×bs1) | short-mid | `ceil(total/3)` |
| `k>5K` | 16 (8GPU×bs2) | mid-long | `ceil(total/6)` |

---

## 5) Shared vocab mapping propagation (critical control)

v3 新 jsonl 文件名会改变 cache_key；若不处理，trainer 会重新生成 vocab mapping，引入 confound。

执行顺序必须是：
1. `prepare_data_v3.py` 产出全部训练 jsonl
2. `prepare_shared_vocab_v3.py` 对每个 jsonl 计算 cache_key
3. 从 demo2 v2 shared mapping 复制到对应 `<cache_dir>/vocab_mapping/<cache_key>.pt`
4. 再提交训练

目标：保持 demo2 的 controlled 条件，使 v3 仍是 capability-first 解释。

---

## 6) Benchmark protocol (must match demo2)

主指标 AL 的测量协议完全复用 demo2 `bench_matrix.sh`：

- spec cfg: `1,3,1,4`
- per-domain prompts: `chat=200, code=364, commonsense=400, finance=200, math=400`
- bench tool: `benchmarks/bench_eagle3.py` with `onlinesd:<n>:<domain>`

这样可以直接与 demo2 的 `figures_v2/matrix.csv` 对齐，不需要为 D0 额外重测。

### Secondary metric

- α_k offline（复用 demo2 `eval_per_token_accept.py`）
- 每 run 记录 5 域 `α_0..α_6`
- 用于解释 LoRA/full-FT 的 forgetting 形状差异

### Convergence policy

- 不做全量 `bench_all_ckpts`（成本过高）
- 仅在代表组做 trigger-step：
  - methods=`{full-FT, LoRA-r16, rehearsal-10%}`
  - `k=5K`
  - 每 epoch 末保存并 bench

---

## 7) Metrics, hypothesis, statistics

## 7.1 Core metrics

- `Gain_math = AL_math(D) - 2.56`
- `Retention_mean = mean(AL_d(D)/AL_d(D0))` over 4 non-math domains
- `Retention_min = min(AL_d(D)/AL_d(D0))` over 4 non-math domains
- `NormGain_d = (AL_d(D)-AL_d(D0)) / (AL_d(specialist)-AL_d(D0))`（跨 target 可比）

## 7.2 Plot policy

- 主 Pareto: `Gain_math` vs `Retention_min`
- 附图: `Gain_math` vs `Retention_mean`
- `ParetoScore(λ)=Gain_math-λ(1-Retention_mean)` with `λ∈{0.5,1,2}` 仅用于表格排序，不替代 frontier 图。

## 7.3 H1 (must map to a runnable arm)

主假设改写为主网格可直接验证的单臂方法：

`LoRA-r16 @ k=5K` 达到：
- `AL_math ≥ 3.11`（即 `2.56 + 0.85*(3.21-2.56)`）
- `Retention_min ≥ 0.95`

> 若后续新增组合臂 `LoRA-r16 + rehearsal-10%`（未在当前 43-run 主网格内），可作为 H1-extended 另行汇报，不与主 H1 混用。

## 7.4 Significance protocol

- 主网格 single-seed + bootstrap CI
- seed ablation：
  - methods=`{full-FT, LoRA-r16, rehearsal-10%}`
  - `k={1K,5K,20K}`
  - `seed={42,7,2024}`
  - 共 27 runs
- 使用 paired bootstrap（1000 resamples）报告 `mean_diff / CI_low / CI_high`。

---

## 8) Data pipeline constraints

## 8.1 Data source (must reuse demo2 with_resp files)

- new-domain 样本：`onlinesd_math_50k_with_resp.jsonl`
- rehearsal pool：`onlinesd_mix_no_math_50k_with_resp.jsonl`
- 不能重新走 `generate_responses.sh`，保证与 demo2 样本一致。

## 8.2 Seed coupling

seed 同时控制：
1. 训练初始化
2. 数据采样（`shuffle(seed).select(range(k))`）

否则 3-seed 只测训练噪声，不测 small-k 的采样方差。

## 8.3 Generated files (minimum)

`cache/dataset/onlinesd_continual_<target>_k{k}_r{ratio}_seed{s}.jsonl`

示例：
- `onlinesd_continual_math_k5000_r0.0_seed42.jsonl`
- `onlinesd_continual_math_k5000_r0.1_seed42.jsonl`
- `onlinesd_continual_code_k5000_r0.1_seed42.jsonl`（P2）

---

## 9) Directory and naming convention (demo2-aligned)

```text
experiments/draft-demo3/
├── base_ckpt/
├── checkpoints_v3/
│   └── target{d}-method{m}-k{k}-seed{s}/epoch_*_step_*/
├── results_v3/
│   ├── matrix/
│   ├── matrix-all/        # only for trigger-step subset
│   ├── alpha_k/
│   └── deployability/
├── figures_v3/
│   ├── pareto_min.png
│   ├── pareto_mean.png
│   ├── forgetting_curves.png
│   ├── gain_curves.png
│   ├── per_domain_forgetting_heatmap.png
│   ├── cost_bubble.png
│   └── predictor_scatter.png
├── tables_v3/
│   ├── all_runs.csv
│   └── significance.csv
├── summary_v3.md
├── recipes_v3.md
└── README_v3_runbook.md
```

---

## 10) Compute and schedule (revised)

### Wave-1 (P0+P1 core)

- main + densify + full-retrain: ~45–60 GPU·h
- bench + α_k + deployability: ~10–15 GPU·h
- subtotal: `55–75 GPU·h`
- 若 LoRA/PEFT 需先集成 + smoke：额外 ~8 GPU·h

### Wave-2 (P2 expansion)

- seeds + code target + smart rehearsal + trigger subset
- 增量：`90–140 GPU·h`

Fast-track 排期：>=3 周（含失败重跑缓冲）。

---

## 11) Caveats

1. 结论范围：`Qwen3-4B + EAGLE3 draft`，不自动外推到 Llama 系列。
2. continual 结果对 D0 质量敏感；若 demo2 mix_no_math 被重跑，v3 baseline 需重测。
3. LoRA 结果依赖是否 merge；主文默认 merged 结果。

---

## 12) Execution backlog (directly assignable)

### P0-engineering (blockers)
1. 决定 LoRA 路径：PEFT 集成或 partial-freeze 替代。
2. 冻结 D0 快照到 `base_ckpt/`。
3. 实现 `prepare_data_v3.py`（43 个主网格 jsonl + 扩展集）。
4. 实现 `prepare_shared_vocab_v3.py`（cache_key 映射复制 shared vocab）。
5. 实现 `train_v3.sh`（target/method/k/seed 四参数分发）。

### P0-method/docs
6. 在 runbook 中固定 method 参数定义（LoRA targets、head-only、full-FT）。
7. training recipe 补充 `trainable_params`/`save_interval`/`warmup_steps` 自动规则。
8. benchmark 协议写死为 demo2 口径（1,3,1,4 + 200/364/400/200/400）。

### P1
9. 运行主网格 43 + densify 6 + full-retrain 2。
10. 输出 Fig-1/2/3/4 + per-domain forgetting heatmap。
11. 跑 seed ablation 27 并生成 significance 表。

### P2
12. code 对照 9 runs。
13. smart rehearsal 8 runs。
14. trigger-step 子集 + predictor 拟合。
