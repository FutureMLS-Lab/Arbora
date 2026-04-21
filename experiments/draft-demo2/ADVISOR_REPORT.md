# draft-demo2 进度（2026-04-21 晚，通俗版 v2）

## 术语速览

- **accept_length**：Qwen3-4B 推理时，draft 模型一次猜测被 target 接受的平均 token 数。越大越好。1.0 = 没加速；3.2 = 每次 target 前向白嫖 2.2 个 token。
- **specialist**：只用一种领域数据（比如全 math）训出来的 draft。
- **mixed**：从 5 个 domain 各抽 1 万条拼成 5 万条训的 draft（compute 跟 specialist 对等）。
- **α_k（per-token accept rate）**：draft 链第 k 步被 accept 的概率。α_0 = 第一步，α_k 随 k 衰减。demo1 的 `train/acc_k` 测错了位置（在 train data / 训练中 / teacher-forced），demo2 修这个。
- **6×5 matrix**：行 = 训 draft 用什么数据，列 = 测试 domain。对角线 in-domain，非对角 cross-domain。

## 一句话汇报

> **Qwen3-4B 上 6 个 EAGLE3 draft（5 specialist + 1 mixed）× 5 eval domain = 6×5 accept_length matrix 出完：对角线平均 2.53 vs 非对角 2.01 (+26%)；math specialist 最窄（in-domain 3.24 vs 跨域 1.70）；mixed 最稳（2.26~3.10 贴对角线）；math 是单向领域（任何 draft 在 math 上都不差，但 math specialist 在别处掉特别多）。v1 α_k 也跑完修掉 demo1 per-token accept rate 测量 bug（chat→chat uncond α_0 = 0.72, 缓降到 0.61），外加 vocab coverage 矩阵量化了"跨域掉分里 vocab 占 25-40%，capability 占 60-75%"。v2（共享 vocab）今晚 gpuh2002 串行重训，明早出对照结果。**

## 已交付（publishable）

| 图 / 数据 | 结论 | 文件 |
|---|---|---|
| 6×5 accept_length matrix | 对角线 vs 非对角 +26%，specialist 效应成立 | `figures_v1/matrix.png` / `.csv` |
| Specialist diag vs off-diag 柱状 | math +90% 最狠；chat/finance 几乎白训 specialist | `figures_v1/diag_vs_offdiag.png` |
| 非对称图 M[A→B]−M[B→A] | math 单向（行全负列全正）；chat↔math +0.91 最悬殊 | `figures_v1/asymmetry.png` |
| 6×5 收敛曲线（180 cells）| 6 epoch 全部 plateau，final 与 peak 差 ≤1.15% | `figures_v1/convergence_curves.png` |
| **Per-token accept rate**（修 demo1 bug）| chat→chat: 0.72→0.67→0.65→0.64→0.63→0.62→0.61 | `figures_v1/per_token_accept_rate.png` |
| **Vocab coverage matrix** | self 99.5%+；mixed 跨 99%+；math 跨 90-96% 最窄 | `figures_v1/vocab_coverage_matrix.png` |

## 核心结论（4 条）

### 1. specialist 效应分强弱两档

| specialist | in-domain | cross-domain 均值 | 特化率 |
|---|---|---|---|
| **math** | 3.24 | 1.70 | **+90% 最狠** |
| **code** | 2.49 | 1.95 | +28% |
| commonsense | 2.30 | 1.99 | +16% |
| chat | 2.33 | 2.20 | +6% |
| finance | 2.29 | 2.22 | +3% |

**启示**：math / code specialist 训 draft 性价比高；chat / finance specialist 效应太弱，没必要单训（chat 对话多样、finance 单源 Finance Alpaca 自带狭窄，specialist 效应被稀释了）。

### 2. mixed 是"通用部署 sweet spot"

mixed 行 2.26~3.10，**几乎贴着每个 domain 的 specialist 对角线**。vocab coverage 矩阵也印证：mixed 的 top-32k 对所有 5 eval domain 覆盖 99%+（specialist 最坏到 90%）。

**启示**：部署场景"不知道用户是什么领域"时用 mixed 最安全。

### 3. **math 是"单向"领域**（最意外的发现）

- math 列全正偏移：**任何 draft 在 math eval 上都 ≥ 1.66**（甚至非 math specialist 如 chat→math 2.49、finance→math 2.55）
- math 行全负偏移：**math specialist 在别处 1.58-1.90**，跨域最差
- chat↔math 非对称 +0.91（chat→math 2.49，math→chat 1.58）
- finance↔math 非对称 +0.89

**启示**：math 文本结构化强（数字/公式/符号重复），所有 draft 都能蹭便宜；但 math 训练数据太窄，用它训 draft 无法 generalize。

### 4. **跨域掉分 ≈ 25-40% vocab + 60-75% capability**

vocab coverage matrix 给出分解：
- math vocab 只覆盖 chat tokens 的 92%（8% 直接没资格预测）
- math vocab 只覆盖 code tokens 的 90%
- 但 accept_length 的 math→chat = 1.58，比 chat→chat 2.33 低 0.75
- **vocab 能解释最多 0.19（26%）**（= 2.33 × 8% miss rate）
- **剩 0.56（74%）是真 capability 差**

**启示**：v2 共享 vocab 实验最多抬升 25-40% 的跨域差距，**主要 distribution shift 来自"模型训窄了"，不是"字表没选对"**。

## Per-token accept rate（主图 `figures_v1/per_token_accept_rate.png`）

**这张图是什么**：6 行（train domain）× 5 列（eval domain）的小多图，每个格子画
`α_k` —— draft 链第 k 步的 top-1 匹配率随 k=0..6 的衰减曲线。

**α_k 怎么来**：在**eval split**上，模型切 `.eval()` 模式，用跟 trainer 完全一样的
seq-parallel TTT loop 跑 draft 前向，把 draft.argmax 投到 target 的 draft vocab
空间（`target.logits[..., draft.t2d].argmax`）做 top-1 对比。α_0 = 第一步匹配率，
α_6 = 第七步。

**它修了 demo1 的什么 bug**：demo1 的 `train/acc_k` 犯了**三重错位**：
1. **数据错位**：在**训练集**测（应当在 eval 集）
2. **模式错位**：在**训练中 + `.train()` dropout 开着**测（应当 `.eval()`）
3. **teacher-forcing 错位**：每步独立用 gold，不模拟链式误差传播（这一项本身没
   错，但前两项让 acc_k 虚高）

demo2 的 per-token accept rate 把这三项全改对，给出 **demo1 acc_k 在正确语境下的
ground truth 值**。

**代表性读数（v1，per-run vocab）**（in-domain 一行示例；完整 6×5 网格看图，
per-cell 95% CI 看 `per_token_accept_rate_95CI.png`）：

| cell | α_0 | α_1 | α_2 | α_3 | α_4 | α_5 | α_6 |
|---|---|---|---|---|---|---|---|
| chat→chat（in-domain） | 0.72 | 0.67 | 0.65 | 0.64 | 0.63 | 0.62 | 0.61 |

> 规律（看图就能读）：
> - 对角线（in-domain）曲线最高、衰减最缓
> - 跨域格子整体下移，衰减更陡
> - mixed 行的曲线在 5 个 eval 上都接近各自 in-domain specialist 对角线，和
>   accept_length 结论一致

**为什么 chat→chat α_0 只有 0.72 而 demo1 `train/acc_0` 曾经 > 0.9**：就是上面三
重错位的虚高。demo1 的 acc_k 不能直接拿去汇报。

**和 bench accept_length 的关系**：
- bench 实测 AL（`figures_v1/matrix.png` 的数字）= **真 AL 的 ground truth**。
- `per_token_accept_rate_conditional.png`（cond α_k）= 给定前 k-1 步全对，第 k 步
  对的条件概率；理论上把它们累加 + 1 可以得到"乐观 AL 上界"（`figures_v1/
  accept_length_theo_vs_bench.csv`）。
- 理论 AL（3.20）vs bench（2.33）高 37% —— 因为我们的 cond α_k 是 seq-parallel
  surrogate（见下方 caveat），不是严格单 anchor 单链 rollout。

## 重要 caveat（方法层面）

- **per-token accept rate (α_k uncond)**（每步独立 top-1 match）= **demo1 `train/
  acc_k` 在正确位置（eval 集 + `.eval()`模式）的复现值**。chat→chat 0.72 缓降到
  0.61 —— 修好了 demo1 的三重错位。**这是 per-token accept rate 的 ground truth**。
- **conditional α_k (fr_parallel)**（理论 free-run chain）是 seq-parallel 代理，
  **不是严格单 anchor 单链 rollout**（跨位置 attention 会轻微"救回"错误）。从它
  算的 theoretical accept_length = 3.20，比 bench 实测 2.33 **高 37%**。**bench
  accept_length 仍是真 AL 的 ground truth**，theo AL 作为乐观上界。严格 chain 版
  本是 codex P1 flagged follow-up F1，不影响主要结论。

## 师兄关心的问题（逐条回答）

### Q1：mix 是不是全部数据集？
不是。mix = 5 个 domain **各抽 1 万条**拼成 5 万，跟 specialist 训的 5 万对等（compute 对称，公平比较）。原数据集 ~62 万条。

### Q2：32k vocab 是不是会影响性能？
**self-coverage 99.5-100%**（每个 run 在自己训练数据上都能覆盖），跟 Bobbie 印象一致。
**cross-coverage 最差 90%**（math 的 32k 对 code tokens），确实对跨域 accept_length 有影响，但**不是主因**（25-40%），主因是 capability（60-75%）。v2 共享 vocab 实验今晚就验证。

### Q3：math 感觉最好？
数据确认：**math 列所有 cell ≥ 1.66**（任何 draft 测 math 都不差）。math 文本的 token 分布最窄/最可预测（数字/公式/符号重复），draft 容易 guess。

### Q4：**如果 mix 数据集去掉 math 会怎样？**（待做消融实验）

**假设分析（现有数据推测）**：
- mix 的 math 子集（1 万条）贡献了 mix 对 math 列 3.10 的 accept_length
- 去掉 math → `mix_no_math` = chat+code+commonsense+finance 各抽 12.5K（合 50K compute 对称）或各 10K（合 40K，少 20% compute）
- vocab 层面：mix_no_math 的 top-32k 对 math tokens 覆盖率可能从 99.89% 降到 ~95-98%（math 特殊符号 token 丢失）
- capability 层面：完全没见过 math 序列 pattern

**预测**：
- `mix_no_math → math`: 从 3.10 掉到 **~2.4-2.5**（math 文本本身可预测，其他 4 domain specialist 在 math 上也有 2.06-2.55，mix_no_math 应该类似或略高）
- `mix_no_math → chat/code/commonsense/finance`: 跟 mix 持平或略高（每个 domain 数据从 1 万增到 1.25 万）
- 如果成立 → **mix 在 math 上的 3.10 大部分来自那 1 万 math 数据，而非"多 domain 混合本身的通用性"**

**成本**：1 个 mix_no_math retrain (~2.3h) + 1 bench (~1h) + 1 α_k (~1h) ≈ **~4.3h**。建议等 v2 链跑完（~明早 12:00）后加。

**实验设计**：
- 数据：`prepare_data.py` 加一行 `N_PER_DOMAIN_MIXED_NO_MATH = 12500` 产生 `onlinesd_mixed_no_math_50k.jsonl`（4 × 12.5K）
- 训练：一个 run 就够，用 v2 的共享 vocab_mapping（保持跟 v2 mix 可比）
- 对比：加一行到 matrix，变成 **7×5**；特别关注 mix 和 mix_no_math 的 5 个数字

## 当前运行状态

```
gpuh2002  NOW    train_chat_v2        R  6+ min   14h 串行
          Q      train_code/cs/fin/math/mixed × 5
          Q      rename-v2
          Q      bench_all_ckpts_v2   (3.5h)
          Q      α_k_v2               (2.7h)
```

**total ETA ≈ 明早 11:00 - 12:00 全部跑完**。

## 下一步交付

明早醒来：
1. `squeue -u $USER` 空
2. 出 v2 图（`figures_v2/` 下 matrix + per_token_accept_rate 三图 + accept_length
   sanity csv）
3. v1/v2 对比：v2 非对角抬多少 → 验证"vocab 占跨域掉分 25-40%"的预测
4. 决定是否启动 mix_no_math 消融实验（额外 ~4.3h）

重跑 v1 α_k 新命名（已重命名，拿到新文件名后 5 秒出图）：
```bash
python experiments/draft-demo2/analysis/alpha_k_analysis.py \
    experiments/draft-demo2/results_v1/alpha_k \
    --bench-dir experiments/draft-demo2/results_v1/matrix \
    --out-dir experiments/draft-demo2/figures_v1
# 会输出 4 个新文件名（旧 alpha_k_*.png 作为 alias 并存）:
#   figures_v1/per_token_accept_rate.png             ← 主图，demo1 bug fix
#   figures_v1/per_token_accept_rate_conditional.png ← 条件链
#   figures_v1/per_token_accept_rate_95CI.png        ← 条件链 + 置信区间
#   figures_v1/accept_length_theo_vs_bench.csv       ← theo vs bench 对比
```

完整设计 + 事故日志 + runbook 见 `EXPERIMENT_PLAN.md`；快速入门见 `README.md`。
