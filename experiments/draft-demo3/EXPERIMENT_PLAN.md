# draft-demo3 Experiment Plan (v3)

> Version: 2026-04-22 (post-review executable revision)

---

## 0) Why v3 exists (strictly grounded in demo2)

demo2 给了可直接承接的结论（`experiments/draft-demo2/README.md`）：

1. §3.9：跨域掉分里 **vocab 贡献约 0% / capability 约 100%**。
2. §5.9：`mixed→math=3.10` vs `mix_no_math→math=2.56`，差值 `+0.54`，说明要有目标域数据才会显著涨。
3. §3.8：v2 math specialist 对角是 `3.21`（不是 3.24）。

所以 v3 的核心不是“要不要加域数据”，而是：

> **从未见域起点出发，如何用最少新域数据 + 最低成本更新，在提升新域 AL 的同时最小化旧域 forgetting。**

---

## 1) Corrected base setup (P0)

## 1.1 Base checkpoint（修正）

- **D0 = `mix_no_math` final checkpoint**（不是 mixed）。
- 目标新增域：`math`（真正未见域）。
- 起点：`AL_math(D0)=2.56`。
- 参考上界两条线：
  - `mixed→math = 3.10`（实用上界）
  - `math specialist(v2) = 3.21`（能力上界）

这样 gain 动态范围是 `2.56→3.21`（+0.65），足够稳定读曲线与拐点。

## 1.2 Eval domains

- `chat / code / commonsense / finance / math`
- 其中前四个用于 retention，math 用于 gain。

---

## 2) Main grid design (P0 + P1)

## 2.1 k-grid with explicit k=0 handling

- 主 k：`{0, 100, 500, 1K, 5K, 10K, 20K, 40K}`
- **k=0 只算 1 个 reference（D0）**，不重复跑 6 次。

### 实际 run 计数

- 主要方法 6 种：`full-FT, LoRA-r4, LoRA-r16, rehearsal-10%, rehearsal-50%, head-only`
- 实际训练网格：`7 × 6 = 42`（k>0）
- 加 `k=0` reference：`+1`
- **总计 43 runs（不是 48）**

## 2.2 Mid-range densification（P1）

为了抓 `1K~5K` 的拐点，在关键三法加密：

- 关键法：`full-FT, LoRA-r16, rehearsal-10%`
- 新增 k：`2K, 3K`
- 额外 run：`3 methods × 2 k = 6`

> 主文报告：43-run 主网格 + 6-run 局部加密。

## 2.3 Rehearsal definition（P0，公式化）

主线统一采用 **per-batch mix ratio**（解释 #3）：

- `rehearsal-10%`: 每个训练 batch 中 token 比例 `new:old = 90:10`
- `rehearsal-50%`: 每个训练 batch 中 token 比例 `new:old = 50:50`

### Rehearsal pool 规格

- 旧域池来自 D0 的 4 个非 math 域：`chat/code/commonsense/finance`
- 默认按 **token 数均衡采样**（每域 25%）
- 每 step 先按域采样，再在域内随机抽样

附录可加固定预算版本（解释 #2：`old_tokens = 10% × |D0|`）作为 ablation，不进主线。

---

## 3) Training recipe table (P0)

> 目的：防止“同 lr 套所有方法”导致 Pareto 不可比。

| Method | LR | Epoch rule | Warmup | Early-stop | Notes |
|---|---:|---|---|---|---|
| full-FT | `2e-5` | `min(3, ceil(50K/k))` | `max(20 steps, 3%)` | patience=2 evals | 最保守，防灾难遗忘 |
| LoRA-r4 | `3e-4` | `3` | `max(20, 3%)` | patience=2 | 参数最省 |
| LoRA-r16 | `2e-4` | `3` | `max(20, 3%)` | patience=2 | 主推方法 |
| head-only | `1e-4` | `3` | `max(20, 3%)` | patience=2 | 稳定低成本基线 |
| rehearsal-10% | `2e-4` | `3` | `max(20, 3%)` | patience=2 | old:new=10:90 |
| rehearsal-50% | `2e-4` | `3` | `max(20, 3%)` | patience=2 | old:new=50:50 |

> 说明：demo2 `train.sh` 使用的是 from-scratch `lr=1e-4, epoch=6` 配置；v3 continual 不复用该 recipe，避免小 k 下步数/暖启动失真。

---

## 4) Metrics and Pareto (P0)

## 4.1 Primary metrics

- `Gain_math = AL_math(D) - AL_math(D0)`
- `Retention_mean = mean_d (AL_d(D)/AL_d(D0)), d∈{chat,code,commonsense,finance}`
- **`Retention_min = min_d (AL_d(D)/AL_d(D0))`**（worst-case）

## 4.2 Plot policy

- 主图 Pareto 使用 `Gain_math` vs **`Retention_min`**
- 附图再给 `Gain_math` vs `Retention_mean`
- 避免平均值掩盖单域崩盘

## 4.3 Scalar score（可选）

`ParetoScore(λ) = Gain_math - λ·(1-Retention_mean)`，
`λ ∈ {0.5, 1, 2}` sweep，不固定单一 λ。

---

## 5) Baselines that must exist (P1)

## 5.1 Full-retrain reference

增加 `full-retrain`（从头训 `D0_data ∪ k_new`）作上界参考，仅跑：

- `k ∈ {5K, 40K}`

用于回答：continual（只训新增）相对 restart 的性价比。

## 5.2 Deployability bench for LoRA (P1)

LoRA 必做两步：

1. `merge_and_unload` 后 bench（主结果）
2. 可选 unmerged bench（附录，评估 adapter stacking 代价）

报告每域 `AL + tok/s`，并与 full-FT 对比。

---

## 6) Free novelty from main data (P1)

把“interference”从扩展变成主线免费产物：

- 对每个 run 输出 `forgetting_d = AL_d(D0) - AL_d(D)`（5 域）
- 画 `domain × (method,k)` heatmap
- 命名：**Per-domain Forgetting Profile**

> 不增加 GPU 成本，直接提升论文信息密度。

---

## 7) Additional high-value ideas (P2/P3 shortlist)

## 7.1 Cross-domain sanity target（P2）

为避免 math-only 偏差，加低成本 code 对照域：

- target=`code`
- `k ∈ {500, 5K, 40K}`
- methods=`{full-FT, LoRA-r16, rehearsal-10%}`
- 共 9 runs

## 7.2 Smart rehearsal 2×2（P2）

在 random 外加 uncertainty 采样（基于 D0 entropy）：

| ratio \ policy | random | uncertainty |
|---|---|---|
| 10% | ✓ | ✓ |
| 50% | ✓ | ✓ |

建议先在 `k={5K,40K}` 跑，8 runs。

## 7.3 Forgetting predictor (training-free)（P2/P3）

只看 `D0 + new-domain样本`（零训练）预测 forgetting 风险：

- token KL
- n-gram PPL gap
- hidden-state norm ratio
- （可选）CKA / gradient conflict

目标：预测 `Retention_min` 排序与幅度。

## 7.4 Catastrophic trigger step（P3）

在代表配置上（3 方法 × k=5K）做每 50 step mini-bench，定义
`trigger_step = 首次 Retention_min < 95% 的 step`。

---

## 8) Statistical protocol (P1)

- 主网格（43 + 6）默认 single-seed，报告 bootstrap CI。
- seed ablation 明确为：
  - methods=`{full-FT, LoRA-r16, rehearsal-10%}`
  - k=`{1K, 5K, 20K}`
  - seed=`{42, 7, 2024}`
  - 额外 `27 runs`
- 显著性只用于关键方法比较，不覆盖全网格。

---

## 9) Compute estimate (revised)

## Wave-1（P0+P1 主体）

- Training: 约 43~49 runs 等效，估算 `34~45 GPU·h`
- Bench (AL + throughput): `11~16 GPU·h`
- α_k /附加诊断: `10~14 GPU·h`
- **合计：`55~75 GPU·h`**

## Wave-2（含 seeds + code 对照）

- seed ablation + code 对照 + smart rehearsal
- **增量：`90~140 GPU·h`**

Fast-track 建议排期：**≥3 周**（含重跑缓冲）。

---

## 10) Deliverables

- `results_v3/`：所有 run 原始结果
- `figures_v3/`：主文图 + 补充图
- `tables_v3/`：显著性与效率对照
- `summary_v3.md`：结论摘要
- **`recipes_v3.md`**：最终可落地 recipe（method/k/rehearsal）
- `README_v3_runbook.md`：复现实验手册

---

## 11) v3 Caveats

1. 当前结论范围：`Qwen3-4B + EAGLE3 draft`。
2. 不自动外推到其他 base 模型（如 Llama 系列）。
3. continual 与 restart 的最优性依赖硬件与调参预算。

---

## 12) Final prioritized TODO (for execution)

### P0
1. D0 切到 `mix_no_math`，更新所有 gain/retention 定义
2. 写清 rehearsal 公式与 pool 采样规则
3. 固化 method-specific training recipe
4. 主 Pareto 切 `Retention_min`

### P1
5. k=0 塌缩成 reference，主网格按 43 runs 记账
6. 加密 `k=2K,3K`（关键三法）
7. 增加 full-retrain@{5K,40K}
8. LoRA merge 后吞吐 bench
9. 输出 per-domain forgetting heatmap

### P2+
10. code 对照域
11. smart rehearsal 2×2
12. training-free predictor
