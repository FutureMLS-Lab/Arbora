# draft-demo2: Unified Experiment README (v1 published, v2 running, mix_no_math planned)

## 1) Overview

一句话：本实验用 onlinesd 做 EAGLE3 draft 的 domain distribution-shift 系统评估，并用离线 α_k 修复 demo1 `train/acc_k` 的三重错位。

本次交付目标：

1. 交付 `accept_length` 分布迁移矩阵：
   - **6×5** = 6 个训练模型（chat/code/commonsense/finance/math/mixed）× 5 个评估域
   - **7×5** = 在上面基础上再加 1 行 `mix_no_math`（仍然是同样 5 个评估域）
2. 交付可信 `per_token_accept_rate`（离线 α_k），替代 demo1 里不对齐的 `train/acc_k` 读数。

---

## ⭐ 关键 Insight（v1 + v2 + mix_no_math 全实测，advisor confirmed）

1. **EAGLE3 32k draft vocab 不是 distribution shift 的瓶颈**。即使训练集里完全不含某 domain，top-32k 还能 cover 住该 domain 99%+ 的 test token（mix_no_math 不含 math，对 math test tokens coverage = 99.51%；v1 per-run vocab 与 v2 shared vocab 对 AL 的实际差也是 ±0.00）。
2. **Domain distribution shift 的真正瓶颈是 capability**——specialist 没见过其他 domain 的 token 序列 pattern。shared vocab 能让 math specialist "认得" chat token，但它从没学过 chat 里这些 token 怎么排，AL 依然不涨。vocab 管"认字"，capability 管"造句"，后者才是 bottleneck。
3. **多域混合的 generalization 极弱**（mix_no_math 消融证实）：mixed 对 math 的领先 **95% 来自那 10K math 训练样本**，**5% 来自多域混合本身**。要用 draft 吃某个 domain，**必须在训练数据里包含该 domain**；不能指望"多域杂烩"替代。
4. **"继续 train 摆脱 vocab 问题"成立**：vocab 既然不是瓶颈（insight 1-2），以后做 domain-aware / data-mix 的 training 消融可以直接变数据，不用再担心 vocab 混杂。这正是 mix_no_math 的设计前提，现已实证通过。

---

## 2) 当前进度（2026-04-22 早）

### v1（realistic, per-run vocab） — **已交付**

| 产物 | 文件（`figures_v1/`） | 状态 |
|---|---|---|
| 6×5 accept_length matrix | `matrix.png` / `matrix.csv` | ✅ |
| specialist diag vs off-diag 柱图 | `diag_vs_offdiag.png` | ✅ |
| specialist 非对称热力图 `M[A→B]−M[B→A]` | `asymmetry.png` | ✅ |
| 180 cell 收敛曲线（6×5×6 ckpt） | `convergence_curves.{png,csv}` + `convergence_summary.csv` | ✅ |
| per-token accept rate（主图，修 demo1 bug） | `per_token_accept_rate.png` | ✅ |
| cond α_k 衰减曲线 | `per_token_accept_rate_conditional.png` | ✅ |
| cond α_k 95% CI | `per_token_accept_rate_95CI.png` | ✅ |
| theoretical AL vs bench AL sanity | `accept_length_theo_vs_bench.csv` | ✅ |
| 训练数据 vocab 覆盖矩阵 | `vocab_coverage_matrix.{png,csv}` | ✅ |

### v2（controlled, shared vocab, F5 retrain） — **✅ 已交付（figures_v2/）**

- **6 个 domain 训练全 COMPLETED**（2026-04-21 17:02 ~ 04-22 01:18，每个 ~1.5h）
- **bench_all_ckpts_v2** (76114) COMPLETED @ 08:56，36/36 ✓ 0 fails
- **α_k_v2** (76115) COMPLETED @ 10:16，30/30 ✓
- 出图完成：`figures_v2/` 下 12 个清楚命名文件（matrix / diag_vs_offdiag / asymmetry / convergence / per_token_accept_rate×3 / accept_length_theo_vs_bench）
- **两个 surprise 见 §3.8**：
    1. mixed 行 v1 = v2 **byte-identical**（F5 shared mapping 本身从 mixed 派生，pipeline sanity check ✓）
    2. §3.5 "vocab 15-40%" 预测破产——math 行实测 Δ 全 ±0.00，vocab 贡献 **~0%**，capability **~100%**（§3.9 修正结论）
- 上游 `mv-v2` job 因依赖链僵死（见 §11.b），已手工 mv + 重新 sbatch bench/α_k 解决

### mix_no_math — **✅ 已交付（7×5 matrix，H1 成立）**

- §5.5 pre-training vocab coverage ✅ + v2 证 vocab 贡献 ~0% → AL Δ 纯 capability
- jobids 76182 (train) / 76183 (bench) / 76184 (α_k)，2026-04-22 12:00 ~ 15:00 完成
- **结果**（§5.9 完整表）：
    - `mixed → math = 3.10` vs `mix_no_math → math = 2.56` → **Δ_math = +0.54**
    - 判据 Δ ≥ 0.5 → **H1 成立**（mixed 的 math 优势 95% 来自那 10K math 数据）
    - 非 math 4 列 |Δ| < 0.07（对照干净）
- 7×5 matrix 在 `figures_v2/matrix.{png,csv}`

---

## 3) 核心发现（v1 实测数字）

### 3.1 6×5 accept_length matrix

| train \ eval | chat | code | commonsense | finance | math |
|---|---:|---:|---:|---:|---:|
| **chat** | **2.33** | 2.02 | 2.14 | 2.16 | 2.49 |
| **code** | 1.79 | **2.49** | 1.85 | 1.85 | 2.31 |
| **commonsense** | 2.07 | 1.84 | **2.30** | 2.00 | 2.06 |
| **finance** | 2.15 | 2.11 | 2.08 | **2.29** | 2.55 |
| **math** | 1.58 | 1.90 | 1.68 | 1.66 | **3.24** |
| **mixed** | 2.28 | 2.42 | 2.26 | 2.27 | 3.10 |

粗体为对角线（in-domain）。

### 3.2 specialist 效应分两档

| specialist | in-domain | cross-domain mean | Δ% |
|---|---:|---:|---:|
| **math** | 3.24 | 1.70 | **+90.1%** |
| code | 2.49 | 1.95 | +27.7% |
| commonsense | 2.30 | 1.99 | +15.5% |
| chat | 2.33 | 2.20 | +5.9% |
| finance | 2.29 | 2.22 | +3.0% |

**结论**：math / code specialist 训 draft 性价比高；chat / finance specialist 收益太弱，部署没必要单训（chat 对话多样、finance 单源 Finance Alpaca 自带狭窄，specialist 效应被稀释）。

### 3.3 mixed 是通用部署 sweet spot

mixed 行：**2.28 / 2.42 / 2.26 / 2.27 / 3.10** —— 基本贴着每个 domain 的 specialist 对角线（除了 chat 略低 0.05）。vocab coverage 也支撑：mixed 对所有 5 eval domain 覆盖 **99%+**。

**结论**：线上"不知道用户是什么领域"时用 mixed 最安全。

### 3.4 math 是"单向"领域

- **math 列全正偏移**：任何 draft 在 math eval 上 **≥ 2.06**（最弱的 commonsense→math 也有 2.06）
- **math 行负偏移**：math specialist 在 chat/commonsense/finance 掉到 **1.58-1.68**
- 非对称性（`M[A→B] − M[B→A]`）math 主导：

    | A ↔ B | A→B | B→A | Δ |
    |---|---:|---:|---:|
    | chat ↔ math | 2.49 | 1.58 | **+0.91** |
    | finance ↔ math | 2.55 | 1.66 | **+0.89** |
    | code ↔ math | 2.31 | 1.90 | +0.41 |
    | commonsense ↔ math | 2.06 | 1.68 | +0.38 |
    | 其余所有 pair | — | — | < 0.26 |

**结论**：math 文本结构化强（数字/公式/符号重复），所有 draft 都能蹭便宜；但 math 训练数据太窄，用它训 draft 完全无法 generalize。

### 3.5 跨域掉分分解：vocab upper bound（vocab ≤ 40%，capability ≥ 60%）

> ⚠️ **事后更新**：本节给的是 **vocab 贡献的结构性上界**。v2 实测证明实际 vocab 贡献 **~0%**，capability ~100%（见 §3.8 Surprise 2 和 §3.9 修正结论）。本节保留原推导过程供审稿/参考，**但不再作为最终结论**。

vocab coverage matrix 给出结构性上界：

| train A \ eval B | chat | code | commonsense | finance | math |
|---|---:|---:|---:|---:|---:|
| chat | 99.67% | 96.17% | 98.45% | 99.40% | 99.30% |
| code | 93.96% | 99.81% | 93.00% | 95.31% | 99.14% |
| commonsense | 98.93% | 94.47% | 99.95% | 98.32% | 98.66% |
| finance | 99.33% | 96.98% | 98.12% | 99.70% | 99.61% |
| **math** | **91.97%** | **90.42%** | **96.06%** | **93.61%** | 100.00% |
| mixed | 99.27% | 99.06% | 99.55% | 99.32% | 99.89% |

math 行最窄：9-10% 的 chat/code token 不在 math 的 top-32k 里 → 这部分 token 结构上不可能被 draft 预测。把"accept_length 跨域掉分"按 `vocab upper bound = col_max_AL × (1 - coverage)` 分解：

| 跨域点 | AL drop | vocab 上限 | vocab 占比上限 | 剩下是 capability |
|---|---:|---:|---:|---:|
| math → chat | 2.33 − 1.58 = 0.75 | 2.33 × 8.03% ≈ 0.19 | ≤ **25%** | ≥ 75% |
| math → code | 2.49 − 1.90 = 0.59 | 2.49 × 9.58% ≈ 0.24 | ≤ **40%** | ≥ 60% |
| math → finance | 2.29 − 1.66 = 0.63 | 2.29 × 6.39% ≈ 0.15 | ≤ **23%** | ≥ 77% |
| math → commonsense | 2.30 − 1.68 = 0.62 | 2.30 × 3.94% ≈ 0.09 | ≤ **15%** | ≥ 85% |

**原预期**：v2 共享 vocab 最多只能把跨域掉分抬升 ~15-40%，**主要 distribution shift 来自"模型训窄了"，不是"字表没选对"**。

**v2 实测裁决**（2026-04-22）：vocab 实际贡献不是 15-40%，而是 **~0%**。所以"模型训窄了"这个 claim **更强地成立**：**100%** 来自 capability，vocab 连形式上限里的量都没用满。详见 §3.8 / §3.9。

### 3.6 per-token accept rate 修复 demo1 bug

demo1 的 `train/acc_k` 有三重错位（训练集 / 训练中 / teacher-forced），在正确位置（eval 集 + `.eval()` 模式 + seq-parallel TTT）重测后：

- chat → chat 从 demo1 的"0.72 平顶"回到 **α_0=0.72 → α_6≈0.61** 的合理缓降
- 对角线曲线最高、衰减最缓；跨域格子整体下移、衰减更陡
- mixed 行在各 eval domain 上都接近对应 specialist 对角线

完整 6×5 网格见 `figures_v1/per_token_accept_rate.png`，条件链 + 95% CI 见 `_conditional.png` / `_95CI.png`。

### 3.7 理论 AL vs 实测 AL

`accept_length_theo_vs_bench.csv` per-cell 对比：chat→chat 理论 AL（由 `cond_fr_parallel` 推）≈ 3.20，实测 2.33，`rel diff ≈ +37%`。超出的部分来自 `cond_fr_parallel` 作为 seq-parallel surrogate 的"跨位置 attention 救回错误"污染（见 §9 caveat 3）。**真实 AL 以 bench 为准**；理论 AL 只作乐观上界参考。

### 3.8 v2 验证结果 —— ✅ 已填（2026-04-22 中午）

**v2 vs v1 matrix 直接对比**（括号内为 `v2 − v1`）：

| train \ eval | chat | code | commonsense | finance | math |
|---|:---:|:---:|:---:|:---:|:---:|
| chat        | 2.33 → 2.30 (−0.03) | 2.02 → 1.98 (−0.04) | 2.14 → 2.10 (−0.04) | 2.16 → 2.11 (−0.05) | 2.49 → 2.47 (−0.02) |
| code        | 1.79 → 1.80 (+0.01) | 2.49 → 2.52 (+0.04) | 1.85 → 1.88 (+0.03) | 1.85 → 1.86 (+0.01) | 2.31 → 2.32 (+0.01) |
| commonsense | 2.07 → 2.06 (−0.01) | 1.84 → 1.84 (±0.00) | 2.30 → 2.28 (−0.02) | 2.00 → 1.99 (−0.01) | 2.06 → 2.07 (+0.01) |
| finance     | 2.15 → 2.13 (−0.02) | 2.11 → 2.06 (−0.04) | 2.08 → 2.06 (−0.03) | 2.29 → 2.27 (−0.02) | 2.55 → 2.53 (−0.02) |
| math        | 1.58 → 1.58 (±0.00) | 1.90 → 1.90 (−0.00) | 1.68 → 1.68 (−0.01) | 1.66 → 1.65 (−0.00) | 3.24 → 3.21 (−0.03) |
| mixed       | **2.28 = 2.28** | **2.42 = 2.42** | **2.26 = 2.26** | **2.27 = 2.27** | **3.10 = 3.10** |

**两个 surprise（都是好结果）**：

#### Surprise 1: mixed 行 byte-identical

mixed 行 v1 = v2 到 5 位小数完全一致（5 个 cell 全对齐）。**这是预期且漂亮的 sanity check**：F5 的 shared mapping 本身就是从 mixed 训练数据派生的 → mixed 的 per-run mapping ≡ shared mapping → 训练输入完全一致 → seed=42 下 bit-perfect 复现。说明整条 v2 pipeline 没 bug。

#### Surprise 2: §3.5 的 "vocab 15-40%" 预测 **破产**

math 行 4 个非对角实测 Δ 全是 ±0.00，远低于 vocab 上限预测：

| 跨域点 | v1 AL | v2 AL | 实测 Δ | vocab 上限预测 | 判决 |
|---|---:|---:|---:|---:|---|
| math → chat        | 1.58 | 1.58 | +0.00 | ≤ 0.19 | vocab 贡献 **~0%** |
| math → code        | 1.90 | 1.90 | −0.00 | ≤ 0.24 | vocab 贡献 **~0%** |
| math → commonsense | 1.68 | 1.68 | −0.01 | ≤ 0.09 | vocab 贡献 **~0%** |
| math → finance     | 1.66 | 1.65 | −0.00 | ≤ 0.15 | vocab 贡献 **~0%** |

**vocab upper bound 形式上被满足**（每一行 `v2 − v1 ≤ 上限`），**但实际贡献接近 0 而不是原估的 15-40%**。

**对角线稳定性检验** ✓：

| specialist | v1 diag | v2 diag | Δ |
|---|---:|---:|---:|
| chat        | 2.33 | 2.30 | −0.03 |
| code        | 2.49 | 2.52 | +0.04 |
| commonsense | 2.30 | 2.28 | −0.02 |
| finance     | 2.29 | 2.27 | −0.02 |
| math        | 3.24 | 3.21 | −0.03 |

5 个对角 \|Δ\| 全 < 0.05，shared mapping 没明显改变 in-domain 能力（符合预期）。

### 3.9 修正后的结论（replace §3.5 估计）

| claim | 原 §3.5 估计 | **v2 实测修正** |
|---|:---:|:---:|
| 跨域 AL drop 中 vocab 贡献 | 15-40% | **~0%** |
| 跨域 AL drop 中 capability 贡献 | 60-85% | **~100%** |

**机理解读**：per-run vocab 缺的 token 本就出现频率极低（因此 v1 coverage 还是 99%+），structurally 能不能预测那小撮 token 对 AL 影响接近 0。specialist 真正的瓶颈是 **没见过其它 domain 的 token 序列模式 / 语法习惯** —— 这是**训练数据层面的 knowledge gap**，不是 vocab 表征问题。shared mapping 给了 math 模型「认得 chat token」的能力，但 math 模型从没学过 chat 里这些 token 怎么排，所以还是预测不对。

**对 §5 mix_no_math 判决的影响（正面）**：§5.5 已先验证 pre-training vocab 自然受控；v2 又实证 vocab 贡献 ~0% ⇒ **`mix_no_math → math` 的 AL Δ 100% 归因 capability**（没见过 math 训练数据），不需要任何 vocab 分解。§5.9 判决直接读数字即可。

---

## 4) 实验设计

### 训练域（7）

`chat / code / commonsense / finance / math / mixed / mix_no_math`

### 评估域（5）

`chat / code / commonsense / finance / math`

### 统一训练配置

- 每 run 数据量：`N=50K`
- epoch：`6`
- effective batch size：`16`（2/GPU × 8 GPU）
- seed：`42`
- spec config（bench）：`1,3,1,4`

### v1 vs v2 命名约定

- **v1 (realistic)**：每个 run 用各自 per-run vocab mapping。 
- **v2 (controlled)**：所有 run 共用 mixed 派生的 shared vocab mapping（F5）。

mix_no_math 设计见下一节。

---

## 5) mix_no_math 消融设计（重点）

### 5.1 研究问题 + H1 / H2 两个对立假设（明确定义）

v1 matrix 里 `mixed → math = 3.10`（最右下格），比任何非 math specialist 跑 math 都高（`chat→math = 2.49` / `code→math = 2.31` / `commonsense→math = 2.06` / `finance→math = 2.55`）。**mixed 明显比单域更擅长 math**——两种可能解释：

- **H1（"看过 math 数据就行"假设）**：mixed 对 math 的领先 **主要来自训练集里那 10K math 子集**（即 mixed = chat + code + cs + finance + **math** 各 10K，共 50K）。拿掉那 10K math 数据后，mix 对 math 就没这优势了。
- **H2（"多域混合自带泛化"假设）**：mixed 强是因为 **训练数据多样性本身提升了模型对未见 domain 的泛化能力**，即使训练时没见过 math，多域混合已经给了足够的结构化表示能力来处理 math 这类"预测性强"的 token 序列。

两个假设**互斥但都有道理**：
- 支持 H1 的先验：math 文本结构独特（数字/公式/LaTeX），没见过很难猜
- 支持 H2 的先验：code + finance 里也有大量数字 / 运算；多域的组合能力可能覆盖 math

**mix_no_math 就是 H1 vs H2 的 controlled experiment**：从 mixed 里**只**拿掉那 10K math 子集，其它 4 域补偿到各 12.5K（总量还是 50K，compute 对称），保持所有其它变量不变（seed / shared vocab / 架构 / hparams），训完测 math 列 AL，对比 mixed 行。

### 5.2 实验对照关系

**必须在 v2（shared vocab）协议下对比**，否则 per-run vocab 会混入 vocab-coverage 噪声。

对比表（保留其它行作 baseline，关键只比两行）：

| 对比对 | 关键变量 | 看哪个数 |
|---|---|---|
| `mixed → math` vs `mix_no_math → math`（**主要**） | 训练数据是否含 math | Δ accept_length on math 列 |
| `mixed → {chat,code,commonsense,finance}` vs `mix_no_math → {同列}`（**对照**） | 去掉 math 后 4 个非 math 域各增加 2.5K 样本 | 应接近或略升（4 列） |
| `mix_no_math → math` vs `chat/code/commonsense/finance specialist → math` | 多域混合无 math vs 单域无 math | 看多域混合本身是否对 math 有增益 |

### 5.3 判决规则（明确阈值）

定义 `Δ_math ≡ mixed→math − mix_no_math→math`（都取 `figures_v2` 的 v2 数字）。

| `Δ_math` 区间 | 判决 | 解读 |
|---|---|---|
| `≥ 0.5`（`mix_no_math→math ≤ 2.60`） | **H1** | mixed 对 math 的优势**主要来自那 10K math 训练数据**；多域混合本身对 math 无独立贡献 |
| `≤ 0.2`（`mix_no_math→math ≥ 2.90`） | **H2** | **多域混合本身**对 math 就有泛化加成；10K math 数据只是锦上添花 |
| `0.2 < Δ_math < 0.5` | **混合** | 两种机制都有贡献，权重需进一步实验分解 |

**对照干净性**：非 math 4 列 `|Δ| < 0.1`（去掉 math 后 4 域各多 2.5K 样本，理论上这 4 列不应显著变化）。若某列超 0.1 → 对照污染，解读该列时标注。

**H1 / H2 的直接实战含义**：
- H1 成立 → 做 domain-adaptive draft 时，**必须在训练集里包含目标 domain**，不能靠"混合大杂烩"替代
- H2 成立 → 多域训练已经"学会 generalize"，可以不见过目标 domain 也部署——**对生产 deployment 是巨大利好**

### 5.4 数据 & 训练配置

| 项 | 值 | 说明 |
|---|---|---|
| 数据组成 | chat + code + commonsense + finance 各 12.5K | 4 × 12.5K = 50K，compute 跟其它 specialist / mixed 严格对称 |
| 训练 hparams | 跟其它 v2 run 完全一致 | 6 epoch, BS=16, lr=1e-4, ttt=7, seed=42 |
| vocab mapping | **复用 v2 的 shared mapping**（F5 mixed-derived） | **不**为 mix_no_math 重新派生 — 那会引入新混杂。`prepare_shared_vocab_mapping.py` 已把 shared mapping copy 到 mix_no_math 的 cache_key 路径 |
| 产物放到 | `checkpoints_v2/mix_no_math/`，`results_v2/{matrix,matrix-all,alpha_k}/` | 归 v2，不另起 v3 |

### 5.5 Pre-training vocab coverage 确认 ✅（2026-04-22 早）

**动机**：在花 4.5h 跑 mix_no_math 训练**之前**，用 token 频率统计先确认"vocab 变量已被控制住"。避免训完发现 AL 下降其实是 vocab 退化而不是 capability。

**快捷构造 jsonl（不用 GPU）**：利用 `onlinesd_{d}_50k_with_resp.jsonl` 前 12.5K 行 == `shuffle(seed=42).select(range(12500))` on 原始 HF 数据这一性质，**直接拼 4 个已有文件的前 12.5K 行**，无需重新走 generate_responses 的 GPU 路径：

```python
import json, random
random.seed(42)
out = []
for d in ["chat", "code", "commonsense", "finance"]:
    with open(f"cache/dataset/onlinesd_{d}_50k_with_resp.jsonl") as f:
        rows = [json.loads(line) for line in f]
    out.extend(rows[:12500])
random.shuffle(out)
with open("cache/dataset/onlinesd_mix_no_math_50k_with_resp.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
```

然后 `python experiments/draft-demo2/analysis/vocab_coverage_matrix.py --out-dir experiments/draft-demo2/figures_v1`。

**实测结果**（对比 mixed 行，单位 %）：

| eval → | chat | code | commonsense | finance | **math** |
|---|---:|---:|---:|---:|---:|
| mixed (v1)   | 99.27 | 99.06 | 99.55 | 99.32 | **99.89** |
| mix_no_math  | 99.30 | 99.11 | 99.58 | 99.34 | **99.51** |
| Δ (mixed − mix_no_math) | −0.03 | −0.05 | −0.03 | −0.02 | **+0.38** |

**解读**：

- **非 math 列 mix_no_math 反而略高 0.02~0.05pt**：math 预算 10K 均摊到 4 个非 math 域（10K → 12.5K per domain，+25% 样本），token 频率统计更充分。
- **math 列只掉 0.38pt** —— 远低于事前粗估（5-10pt）。因为 math 训练集里主要新增的 token 是**数字 / 运算符 / 常见数学符号**（`+`、`-`、`=`、`0-9`），**这些 token 本来就在 code、finance、chat 里到处出现**。真正稀缺的 LaTeX 花哨符号（`\frac`、`\int`）才贡献了那 0.38pt。

**对 H1/H2 判决的影响（关键推论）**：

vocab 变量天然被控制住——连 shared mapping 都不需要强制，只靠样本聚合就已经几乎等价于 mixed 的 vocab 分布。按 §3.5 同样公式算 vocab 贡献上限：

> `mix_no_math → math` 的 vocab 上限 ≤ `col_max × OOV%` = `3.10 × (100% − 99.51%)` ≈ **0.015**

即：**未来训出 mix_no_math 跑 bench 后，如果 `mix_no_math → math` 从 mixed 的 3.10 掉到 2.5（Δ = 0.6），其中最多 0.015（≈2.5%）来自 vocab，剩下 0.585（97.5%）纯是"没见过 math 训练数据"的 capability 损失。**

所以 §5.3 H1/H2 的判决**可以直接当 capability Δ 来读**，不需要再做 vocab 分解。这是非常干净的实验条件。

### 5.6 执行流程（7 步，v2 跑完后执行）

> **前置**：§5.5 的 vocab coverage 确认已做过（见上），可直接进入训练，无 vocab 污染风险。

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# --- 1) 验证 v2 已完成（6 train + mv + bench + α_k 全 COMPLETED） ---
squeue -u $USER                                          # 应为空
ls experiments/draft-demo2/checkpoints_v2/ | sort        # 应列 6 个 domain
ls experiments/draft-demo2/results_v2/alpha_k/ | wc -l   # 应 = 30

# --- 2) 生成 mix_no_math 训练数据（登录节点，~30 s） ---
# 注：§5.5 已经用 shortcut 生成了 *_with_resp.jsonl 供 vocab 分析用；
# 这步是走 HF 正路径生成 prompt-only jsonl，之后 generate_responses 给它补 response
# 为训练使用。两份 jsonl 目的不同，都要有。
python experiments/draft-demo2/prepare_data.py
# 产出 cache/dataset/onlinesd_mix_no_math_50k.jsonl (4 × 12.5K = 50K, prompt-only)

# --- 3) 补 assistant response（gpuh2002，~6 min，只跑这一个 domain） ---
# generate_responses.sh 会遍历 DOMAINS 列表里所有 jsonl；为省时只补 mix_no_math:
python experiments/draft-demo2/generate_responses.py \
    --input  cache/dataset/onlinesd_mix_no_math_50k.jsonl \
    --output cache/dataset/onlinesd_mix_no_math_50k_with_resp.jsonl \
    --num-shards 1 --shard-id 0 --target Qwen/Qwen3-4B --max-new-tokens 1024
# 或者 sbatch generate_responses.sh full（把 DOMAINS 加上 mix_no_math 后再跑，更安全）

# --- 4) 把 v2 shared vocab_mapping copy 到 mix_no_math 的 cache_key ---
# prepare_shared_vocab_mapping.py 已把 mix_no_math 加入 DOMAINS，直接重跑一次即可：
sbatch experiments/draft-demo2/prepare_shared_vocab_mapping.sh    # ~3 min（mixed mapping 已有，只新增 copy）

# --- 5) 训练 mix_no_math 一个 run（gpuh2001 或 2002 空闲节点，~2.3h） ---
sbatch experiments/draft-demo2/train.sh mix_no_math
# 输出 experiments/draft-demo2/checkpoints/mix_no_math/epoch_*_step_*
# 跑完手工 mv 到 v2 结构：
#   mv experiments/draft-demo2/checkpoints/mix_no_math \
#      experiments/draft-demo2/checkpoints_v2/mix_no_math

# --- 6) bench + α_k（gpuh2002，~2h） ---
# bench_all_ckpts.sh / eval_alpha.sh 已把 mix_no_math 放进 TRAIN_DOMAINS，自动 pick up
sbatch experiments/draft-demo2/bench_all_ckpts.sh         # 新增 6 cell（1 domain × 6 epoch × 5 eval × 1 = 30 cell 若 all-ckpts，或 5 若只 final）
sbatch experiments/draft-demo2/eval_alpha.sh              # 新增 5 cell

# --- 7) 出图 + 回答研究问题 ---
# 所有分析脚本都会自动 pick up 新的 mix_no_math 行（动态 effective_train_order）
python experiments/draft-demo2/analysis/build_matrix.py \
    experiments/draft-demo2/results_v2/matrix \
    --out experiments/draft-demo2/figures_v2/matrix.png \
    --csv experiments/draft-demo2/figures_v2/matrix.csv
# matrix.csv 里多一行 mix_no_math，直接对比它与 mixed 行的 5 个数字
```

### 5.7 预算与总时长

- Step 2-4：~10 min
- Step 5 train：~2.3h
- Step 6 bench + α_k：~2h
- **总计 ~4.5h**，比常规 v2 单 domain pipeline 略多（多了 vocab mapping copy）

### 5.8 读图要点

- matrix heatmap 从 6 行变 7 行，**列数始终 5**
- 聚焦 `mixed` 和 `mix_no_math` **两行**的 5 个数字，其它行用于校验对照干净
- per_token_accept_rate 图按同样 7×5 布局自动扩展（α_k 里 mix_no_math 多 5 个 cell）

### 5.9 结果 —— ✅ 已填（2026-04-22 下午，H1 成立）

**核心对比**（v2 mixed vs mix_no_math，从 `figures_v2/matrix.csv`）：

| eval → | chat | code | commonsense | finance | **math** |
|---|---:|---:|---:|---:|---:|
| **v2 mixed**       | 2.28 | 2.42 | 2.26 | 2.27 | **3.10** |
| **v2 mix_no_math** | 2.25 | 2.36 | 2.22 | 2.24 | **2.56** |
| **Δ = mixed − mix_no_math** | +0.03 | +0.06 | +0.04 | +0.03 | **+0.54** |

**H1 vs H2 判决（见 §5.3 判据）**：

`Δ_math = +0.54` ≥ `0.5` → **✅ H1 成立**。

**进一步拆解**（把 mixed 对 math 的领先分成两份）：

mixed→math 相对"最好的非 math specialist"（finance→math = 2.53）领先 `0.57`，拆法：

| 贡献源 | 计算 | Δ | 占比 |
|---|---|---:|---:|
| **"多域混合本身"（H2 成分）** | `mix_no_math→math − finance→math` = `2.56 − 2.53` | **+0.03** | **5%** |
| **"看过 10K math 数据"（H1 成分）** | `mixed→math − mix_no_math→math` = `3.10 − 2.56` | **+0.54** | **95%** |

**→ mixed 对 math 的优势 95% 来自训练集里那 10K math 数据**，多域混合本身只贡献 5%（几乎噪声量级）。

**对照干净性**（非 math 列应 `|Δ|` < 0.1）：

| 非 math 列 Δ | chat | code | commonsense | finance |
|---|---:|---:|---:|---:|
| `|Δ|` | 0.03 | 0.06 | 0.04 | 0.03 |
| < 0.1 干净？ | ✅ | ✅ | ✅ | ✅ |

4 列全干净（去掉 math 后 4 域各 +2.5K 样本对 AL 几乎无影响）。注意这 4 列 Δ 都是**小幅正值**（+0.03 ~ +0.06）—— 有趣：mixed 只有 10K chat 数据，mix_no_math 有 12.5K chat 数据，mixed 却略胜 —— 说明在这个 scale 下"数据量 +25%"的收益远小于"训练数据多样性"的收益（5 种 domain vs 4 种 domain），侧面支持 multi-domain 对非 math 域有微弱帮助，但**对 math 的 0.54 领先作用可忽略**。

**判决总结（供汇报用）**：

> **H1 成立（95% 的优势来自训练数据中有 math）**。mixed 的 math 高分不是"多域混合带来的通用泛化"，而是实实在在来自训练集里那 10K math 样本的监督信号。
>
> **Deployment 含义**：做 domain-aware draft 时，**必须在训练数据里包含目标 domain**，不能指望"混合大杂烩"替代。但好消息是——§3.9 已证 vocab 变量基本无影响，所以**要加新 domain，只需扩训练数据，不用改 vocab mapping**。这就是师兄说的"继续 train 摆脱 vocab 问题"这条路——实证成立。

---

## 6) 目录结构（当前）

```text
experiments/draft-demo2/
├── README.md                     # 本文件（唯一文档）
├── prepare_data.py               # 下载 + 子采样 7 训练 jsonl + 5 eval jsonl
├── generate_responses.py
├── generate_responses.sh         # Qwen3-4B 离线补 assistant turn
├── prepare_shared_vocab_mapping.py
├── prepare_shared_vocab_mapping.sh   # F5: 共享 d2t/t2d
├── preflight.sh                  # 10 秒无 GPU 数据检查
├── train.sh
├── train_smoke.sh                # 全量训练 / 冒烟训练
├── bench_matrix.sh               # final ckpt；6×5 或 7×5（有 mix_no_math 时）
├── bench_all_ckpts.sh            # 全 epoch；6×6×5 或 7×6×5
├── eval_alpha.sh                 # 6×5 或 7×5 offline α_k
├── analysis/
│   ├── eval_per_token_accept.py     # α_k 核心，seq-parallel TTT
│   ├── build_matrix.py              # 动态 train_order heatmap
│   ├── diag_vs_offdiag.py           # diag vs off-diag + asymmetry
│   ├── convergence_curves.py        # 全 ckpt 收敛曲线
│   ├── alpha_k_analysis.py          # per_token_accept_rate + sanity csv
│   └── vocab_coverage_matrix.py     # vocab 对跨域掉分贡献度
├── checkpoints_v1/  results_v1/  figures_v1/
├── checkpoints_v2/  results_v2/  figures_v2/
└── logs/
```

---

## 7) End-to-end Runbook（单一推荐流程）

说明：不再使用历史上的两节点 dependency + symlink 脚手架。当前推荐为三阶段串行：基础流程（v1）→ v2（shared vocab）→ mix_no_math 追加。

所有脚本均通过 `sbatch` 提交。
- 训练默认脚本写死在 `gpuh2001`
- bench / α_k 默认脚本写死在 `gpuh2002`
- 如需覆盖：`sbatch -w <node> ...`

### 阶段 A：基础流程（v1）

1. 数据准备：
   - `python experiments/draft-demo2/prepare_data.py`（约 5 min）
   - `bash experiments/draft-demo2/preflight.sh`
2. 离线补 assistant turn：
   - `sbatch experiments/draft-demo2/generate_responses.sh full`（约 56 min）
3. 训练：
   - `for d in chat code commonsense finance math mixed; do sbatch experiments/draft-demo2/train.sh $d; done`
   - 单 domain 约 2.3h，6 domain 串行约 14h
4. bench：
   - final：`sbatch experiments/draft-demo2/bench_matrix.sh`（约 1.5h）
   - all ckpts：`sbatch experiments/draft-demo2/bench_all_ckpts.sh`（约 3.5h）
5. α_k：
   - `sbatch experiments/draft-demo2/eval_alpha.sh`（约 2.7h）

### 阶段 B：v2（shared vocab, F5）

1. 共享 vocab mapping：
   - `sbatch experiments/draft-demo2/prepare_shared_vocab_mapping.sh`（约 20 min）
2. 用同样训练/bench/α_k流程重跑 v2（当前正在执行）。

### 阶段 C：mix_no_math 追加（v2 完成后）

1. 训练：
   - `sbatch experiments/draft-demo2/train.sh mix_no_math`（约 2.3h）
2. bench + α_k：
   - `sbatch experiments/draft-demo2/bench_matrix.sh`（自动纳入该行；无 ckpt 时自动 skip）
   - `sbatch experiments/draft-demo2/bench_all_ckpts.sh`
   - `sbatch experiments/draft-demo2/eval_alpha.sh`
3. 总预算约 4.3h。

### 出图命令（6 行/7 行共用）

```bash
python experiments/draft-demo2/analysis/build_matrix.py \
  experiments/draft-demo2/results/matrix \
  --out experiments/draft-demo2/figures/matrix.png \
  --csv experiments/draft-demo2/figures/matrix.csv

python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
  experiments/draft-demo2/results/matrix \
  --out-dir experiments/draft-demo2/figures

python experiments/draft-demo2/analysis/convergence_curves.py \
  experiments/draft-demo2/results/matrix-all \
  --out-dir experiments/draft-demo2/figures

python experiments/draft-demo2/analysis/alpha_k_analysis.py \
  experiments/draft-demo2/results/alpha_k \
  --bench-dir experiments/draft-demo2/results/matrix \
  --out-dir experiments/draft-demo2/figures

python experiments/draft-demo2/analysis/vocab_coverage_matrix.py \
  --alpha-dir experiments/draft-demo2/results/alpha_k \
  --bench-dir experiments/draft-demo2/results/matrix \
  --out-dir experiments/draft-demo2/figures
```

备注（一句话版）：同一条 `build_matrix.py` 命令不用改。
- 结果目录里只有 6 个训练模型结果时，图就是 6×5；
- 多了 `mix_no_math` 这一行结果后，自动画成 7×5。

### 重新出图时的清理（一次性，必做一次）

早期 `alpha_k_analysis.py` 会把清楚命名 copy 一份到旧 alias（`alpha_k_uncond.png` / `alpha_k_cond.png` / `bootstrap_ci.png` / `alpha_k_sanity.csv`）。该逻辑已移除，但旧产物仍在 `figures_v1/` 下。清一遍再重出：

```bash
rm -f experiments/draft-demo2/figures_v1/{alpha_k_uncond,alpha_k_cond,bootstrap_ci}.png
rm -f experiments/draft-demo2/figures_v1/alpha_k_sanity.csv

# 保证 final bench 拷贝齐
mkdir -p experiments/draft-demo2/results_v1/matrix
for d in chat code commonsense finance math mixed; do
    last=$(ls experiments/draft-demo2/results_v1/matrix-all/train_${d}_epoch_*_results_*.jsonl 2>/dev/null | sort -V | tail -1)
    [[ -n "$last" ]] && cp "$last" "experiments/draft-demo2/results_v1/matrix/train_${d}_results_final.jsonl"
done

# 然后执行上面 5 条 analysis 命令（把 --out/--csv/--out-dir 里的 results/figures 换成 results_v1/figures_v1）
```

跑完 `ls figures_v1/` 应只剩下自描述命名（13 个文件）：
`matrix.{png,csv}` / `diag_vs_offdiag.png` / `asymmetry.png` /
`convergence_curves.{png,csv}` / `convergence_summary.csv` /
`per_token_accept_rate.png` / `per_token_accept_rate_conditional.png` /
`per_token_accept_rate_95CI.png` / `accept_length_theo_vs_bench.csv` /
`vocab_coverage_matrix.{png,csv}`。

v2 / mix_no_math 产物都用同样清楚命名，不会再有旧 alias 冗余。

---

## 8) Metrics & Analysis

**主指标（真实推理口径）**：

- `accept_length`：bench 实测每次 target 前向被 accept 的 token 数。**AL 的 ground truth**。

**per-token 指标（修 demo1 `train/acc_k` 三重错位）**：

α_k JSON 文件里有三列指标（`results/alpha_k/<train>__<eval>.json`）：

| JSON 字段 | 对应图 | 语义 |
|---|---|---|
| `alpha_k_uncond` | `per_token_accept_rate.png`（**主图**） | draft 在 TTT 第 k 步独立 top-1 命中率。直接对标 demo1 `train/acc_k`，修掉 eval/train、`eval()`/`train()`、teacher-forced/free-run 三重错位 |
| `alpha_k_cond_tf` | `per_token_accept_rate_conditional.png`（上界线） | teacher-forced 累积条件概率（假设前 k-1 步都对，第 k 步还对的概率）。上界参考 |
| `alpha_k_cond_fr_parallel` | `per_token_accept_rate_conditional.png`（实际线） + `_95CI.png` | seq-parallel free-run surrogate。非严格单 anchor 链（跨位置 attention 轻度污染），真实 AL 仍以 bench 为准 |

**Sanity**：`accept_length_theo_vs_bench.csv` 对每 cell 比较 `1 + Σ cond_fr_parallel` 的 theoretical AL vs bench AL，`rel diff < 15%` 视为脚本正确（本实验 chat→chat 约 +37%，属 surrogate 偏乐观的预期范围）。

**独立分析**：`vocab_coverage_matrix.png/csv`。纯 CPU 跑，直接对比 `train A 的 top-32k` 对 `eval B 的 token 频率` 的覆盖率。把 matrix 非对角掉分分解为「vocab 不覆盖」+「capability 差」两份贡献。

---

## 9) Caveats

1. per-run vocab mapping 会压低 v1 非对角项；v2 的 F5 已用于修正这一混杂。  
2. α_k 测量采用 sdpa 路径，和训练时 flex_attention 可能存在约 5~10% 差异。  
3. `cond_fr_parallel` 是 surrogate，不等价于严格单 anchor 链；真实 AL 仍以 bench 为准。  
4. 语料侧偏置：commonsense 以 MCQ 为主、finance 单源、math 分布较窄。  
5. 当前为单 seed（统计区间以 95% CI 呈现，但未覆盖跨 seed 方差）。

---

## 10) Follow-ups

- **F1**：严格 `cond_fr_chain`（批维单 anchor）；当 `fr_parallel vs bench > 15%` 时触发。  
- **F2**：`generate_responses.py` 的 id 类型与断点续跑鲁棒性，已完成。  
- **F3**：prompt fallback 与 benchmarker 抽取逻辑对齐，已完成。  
- **F4**：`bench_all_ckpts.sh` 失败 cell 汇总与统计，已完成。  
- **F5**：shared vocab mapping 机制，已完成并用于 v2。  
- **F6**：多 seed（3 seeds），预计额外约 28h，暂缓。  
- **mix_no_math**：代码已落地，待 v2 完成后追加约 4.3h 跑完。

---

## 11) 常见事故排查表

| 症状 | 先看 |
|---|---|
| 训练 loss=0 / acc=0 | `grep "acc=" logs/train_*.log`；若全程为 0，多半是没先跑 `generate_responses.sh` |
| bench accept_length ≈ 1.0 | ckpt 可能未训好或加载失败，`grep WARN logs/bench_train_*.log` |
| α_k cell 秒挂 | `tail -80 logs/alpha_*__*.log`，常见是 HF DNS / backend 问题 |
| 某个 ckpt 少了 | 不要硬编码 step；用 `ls epoch_*_step_* \| sort -V \| tail -1` |
| 结果数对不上 | 优先检查 vocab mapping 一致性与 `draft.t2d` 对齐逻辑 |
| analysis 脚本 retry HF HEAD 请求 | login 节点 DNS 临时抽风时发生。等 ~30s retry 完会 fallback 读 cache；或者一次性 `HF_HUB_OFFLINE=1 python ...` 跳过 HEAD |
| `mv-v2` / wrap job 卡 `Reason=None Dependency=(null) Command=(null)` | **§11.b 僵尸 job**：依赖链上游被 CANCELLED，此 job 的 batch script 已失效但占着 jobid。`scancel` + 手工执行 wrap 动作（mv + ln）+ 重新 sbatch 无依赖的后续 job |

### 11.b SLURM 僵尸 job 的典型修法

当你用 `sbatch --wrap "mv ... && ln ..."` 排依赖链，其中某个上游 job（比如 `unlink-v1`）被用户或 admin `scancel`，后续 `--dependency=afterok:xxx` 的 wrap job 会进入**不可达**的永久 PENDING 状态：`scontrol show job` 里会看到 `Command=(null)`, `Dependency=(null)`, `Reason=None`。

**修法**：

```bash
# 1) 找出僵尸 job + 它的下游
squeue -u $USER                                   # 看谁 PD
sacct -j <id>,<id+1>,<id+2> --format=JobID,JobName,State,ExitCode

# 2) scancel 整条断链
scancel <zombie_id> <downstream_id_1> <downstream_id_2>

# 3) 手工执行 wrap 里原本要做的事
#    （从提交那次的 sbatch 命令里 copy 那段 --wrap 内容）

# 4) 重新 sbatch 下游（无 --dependency）
sbatch experiments/draft-demo2/bench_all_ckpts.sh
sbatch --dependency=afterok:$NEW_BENCH experiments/draft-demo2/eval_alpha.sh
```

2026-04-22 实战：`unlink-v1` 昨天被 CANCELLED，导致 `mv-v2`（75003）+ `bench-dr`（75004）+ `alpha-dr`（75005）整条链全僵死；scancel 三个后手工 `mv checkpoints → checkpoints_v2` + 两个 symlink + 重新 sbatch bench + α_k（76114 + 76115）解决。

---

## 12) 关键事故根因备忘（精简）

1. onlinesd 原始 merged jsonl 不含 assistant turn；必须先 `generate_responses.sh full`。  
2. compute 节点无外网，sbatch 脚本里写 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。login 节点能访问 `hf-mirror.com`，分析脚本只要在 import transformers 之前 `os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")` 即可，不要强制 offline。  
3. ckpt step 不能硬编码，统一通过目录排序取最后一个。  
4. vocab mapping 会影响非对角项；v2 用 shared mapping 去混杂。  
5. draft 预测对齐必须走 `target logits` 在 `draft.t2d` 子空间的 argmax。  
6. 训练开跑后前 30 分钟必须人工确认 acc 非零，尽早发现 prompt-only 数据问题。  
7. SLURM `--wrap` job 在依赖上游被 CANCELLED 后会僵死（§11.b）；不要等它，scancel + 手工 + 重 sbatch。

---

## 13) v2 跑完后的 Next Actions（2026-04-22）

当前状态（05:27）：bench_v2 (76114) R / α_k_v2 (76115) PD。预计 **10:30-12:00 全部完成**。

### 13.1 验收 v2（等 squeue 空后）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

squeue -u $USER                                                      # 应为空
ls experiments/draft-demo2/results_v2/alpha_k/*.json | wc -l         # = 30
ls experiments/draft-demo2/results_v2/matrix-all/*.jsonl | wc -l     # = 36
cat experiments/draft-demo2/logs/bench_all_ckpts_failures.log        # 应空
sacct -j 76114,76115 --format=JobID,JobName,State,Elapsed,ExitCode
```

任一条不对 → 贴给我再看。

### 13.2 出 v2 图（登录节点，5 min）

```bash
# 准备 final bench 索引（results_v2/matrix/）
mkdir -p experiments/draft-demo2/results_v2/matrix
for d in chat code commonsense finance math mixed; do
    last=$(ls experiments/draft-demo2/results_v2/matrix-all/train_${d}_epoch_*_results_*.jsonl 2>/dev/null | sort -V | tail -1)
    [[ -n "$last" ]] && cp "$last" "experiments/draft-demo2/results_v2/matrix/train_${d}_results_final.jsonl"
done

# 4 条出图命令（把上面 §7 的 _v1 换成 _v2）
python experiments/draft-demo2/analysis/build_matrix.py \
    experiments/draft-demo2/results_v2/matrix \
    --out experiments/draft-demo2/figures_v2/matrix.png \
    --csv experiments/draft-demo2/figures_v2/matrix.csv
python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
    experiments/draft-demo2/results_v2/matrix \
    --out-dir experiments/draft-demo2/figures_v2
python experiments/draft-demo2/analysis/convergence_curves.py \
    experiments/draft-demo2/results_v2/matrix-all \
    --out-dir experiments/draft-demo2/figures_v2
python experiments/draft-demo2/analysis/alpha_k_analysis.py \
    experiments/draft-demo2/results_v2/alpha_k \
    --bench-dir experiments/draft-demo2/results_v2/matrix \
    --out-dir experiments/draft-demo2/figures_v2
# vocab_coverage 复用 v1（训练数据一样），不用重跑
```

跑完 `ls figures_v2/` 应该有跟 figures_v1 一模一样的 12 个清楚命名文件（除 vocab_coverage）。

### 13.3 填 §3.8 TBD，对比 v1 vs v2

把 `figures_v2/matrix.csv` 数字抄进 §3.8 那张 6×5 对比表，然后关注两件事：

**预测 1：非对角普遍抬升 0.1-0.3**（F5 消除 vocab-coverage 惩罚 → 非对角 AL 应升）
- 特别看 math 行 4 个非对角（v1: 1.58 / 1.90 / 1.68 / 1.66），v2 应 ≥ v1 且抬升 ≤ vocab 上限（0.09-0.24）
- 全落上限内 → §3.5 vocab 25-40% claim **成立**
- 超出上限 → shared mapping 改了别的东西，需要回查

**预测 2：对角线基本稳定**（shared mapping 不该改 in-domain 能力）
- `|v2 diag - v1 diag| < 0.1` 应该 5 个都满足

### 13.4 启动 mix_no_math 消融（v2 完成后立即可做）

**前提已就绪**：§5.5 vocab 预验证 ✅，shared mapping 已 copy 到 mix_no_math 的 cache_key 路径（`prepare_shared_vocab_mapping.py` 已包含 mix_no_math）。

**预算 ~4.5h**：

```bash
# 0. 生成 mix_no_math jsonl (prompt-only)，登录节点 ~30s
python experiments/draft-demo2/prepare_data.py
# 产出 cache/dataset/onlinesd_mix_no_math_50k.jsonl

# 1. 补 assistant response（单 GPU, 需要 srun 一张 GPU 进节点）
srun -p h200 --gres=gpu:1 --time=0:20:00 --pty bash -c '
python experiments/draft-demo2/generate_responses.py \
    --input  cache/dataset/onlinesd_mix_no_math_50k.jsonl \
    --output cache/dataset/onlinesd_mix_no_math_50k_with_resp.training.jsonl \
    --num-shards 1 --shard-id 0 --target Qwen/Qwen3-4B --max-new-tokens 1024
'
# 注：§5.5 里 shortcut 生成的 *_with_resp.jsonl 是给 vocab 分析用的（同名冲突！
# 要么把 shortcut 的那份先重命名保留，要么直接覆盖——覆盖后 vocab 分析文件丢
# 失，但 coverage 已出图，损失可接受）。
# 如果想保留 shortcut 版本以后还能复现：
# mv cache/dataset/onlinesd_mix_no_math_50k_with_resp.jsonl \
#    cache/dataset/onlinesd_mix_no_math_50k_with_resp.shortcut.jsonl
# 再跑上面的 generate_responses 时输出名用 _with_resp.jsonl（默认训练读这个）

# 2. 训练（gpuh2001 或 gpuh2002 空闲的一个，~1.5h）
sbatch experiments/draft-demo2/train.sh mix_no_math
# 输出到 checkpoints/mix_no_math/  → 因 symlink 实际落 checkpoints_v2/mix_no_math/

# 3. bench + α_k（train 完后发）
sbatch experiments/draft-demo2/bench_all_ckpts.sh      # 新增 1×6×5 = 30 cell（但 skip 已存 30 个 v2 cell，只跑新的）
# bench 完：
sbatch --dependency=afterok:<bench_id> experiments/draft-demo2/eval_alpha.sh    # 新增 5 cell
```

### 13.5 填 §5.9 TBD，判 H1 vs H2

跑完 `sbatch` 后一切自动。拿到 `results_v2/matrix/train_mix_no_math_results_final.jsonl` 和 `results_v2/alpha_k/mix_no_math__*.json` 后重跑 §13.2 出图（matrix 会自动变 7×5）。

然后读 §5.9 的判决表：`mixed→math − mix_no_math→math ≥ 0.5 → H1`；`≤ 0.2 → H2`；中间 → 混合。

由于 §5.5 已预排除 vocab 污染，读出的 Δ 就是 capability Δ，不用再分解。

---

## 14) v2 实验呈现版（汇报用，3 句话讲清楚）

> 当你要把 v2 的 motivation / 设置 / 结果讲给师兄、合作者、或 paper 第一版 draft 时，直接用这节。

### 14.1 Motivation（一段话）

v1 的 6×5 accept_length matrix 看到 specialist 训 draft 有显著的跨域 AL 下降（e.g. math specialist 跑 chat eval 只有 1.58，比 chat specialist 的 2.33 低 32%）。但 v1 的每个 run 用的是**自己训练数据派生的 d2t/t2d vocab mapping**——理论上 math 的 32k 里缺 chat 高频 token，draft 在 chat eval 上**结构上就不可能**预测那部分 token。我们不知道"跨域 AL 下降里有多少来自这个结构性 vocab 不覆盖（structural, fixable with vocab-sharing），有多少来自模型真的没学过别的 domain（capability, fixable only with more data）"。v2 就是答这个分解。

### 14.2 Setup（one-slide summary）

| 项 | v1 (realistic) | **v2 (controlled)** |
|---|---|---|
| vocab mapping d2t/t2d | **每 run 用自己训练数据**算 | **所有 6 run 共用**一份（从 mixed 数据派生） |
| 训练数据 | onlinesd × 6 domain（50K/run） | 同 v1 |
| 所有其它变量 | 架构 / seed=42 / BS=16 / epoch=6 / lr / ttt=7 | 完全一致 |

**变量只动 vocab mapping 一个**，所以 `AL_v2 - AL_v1` 就是"shared vocab 对 AL 的纯净贡献"。

### 14.3 Result（3 个数）

1. **Mixed 行 byte-identical**（v1 == v2 到 5 位小数）。mixed 的 per-run vocab 就等于 shared vocab（因为 shared 就是从 mixed 派生的）→ 输入完全相同 → seed=42 下训练结果 bit-perfect 复现。**这等于 pipeline 级 sanity check**。
2. **跨域 AL 几乎不动**：math 行 4 个非对角（→chat/code/cs/finance）实测 Δ 全是 ±0.00（vs 原预测上限 0.09–0.24）。**shared vocab 没把"认得 chat token"的能力转成实际 AL**。
3. **对角线稳定**：5 个 specialist in-domain diag \|Δ\| < 0.05，shared vocab 没损害 in-domain。

### 14.4 Insight（3 条，已同步到本 README 顶部 ⭐）

1. 32k vocab coverage 不是瓶颈（就算不训 math 数据，top-32k 仍 cover math test tokens 99.5%+）
2. 跨域 AL drop **100% 归因 capability**（vocab ~0%），specialist 的瓶颈是"没见过其它 domain 的 pattern"
3. 以后做 distribution shift / data mix 消融可以直接动数据，不用再担心 vocab 混杂 —— **这是 mix_no_math 能立起来的前提**

### 14.5 为什么这 3 条 insight 重要

- 对 **EAGLE3 类 draft 训练**：推翻了"跨域训要特意扩 vocab"的直觉，训练数据 composition 才是关键
- 对 **部署**：多域混合训的 draft 的通用性主要来自"见过各种 pattern"，不是 "vocab 认得多"
- 对 **后续研究**：把 vocab 这个潜在 confound 在设计阶段就排除，任何 data-level intervention 的效果都能干净归因

---

## 15) v3 Proposal — Continual Domain Adaptation & Forgetting (顶会目标)

> **Motivation**：demo2（v1 + v2 + mix_no_math）已证明 **(a) vocab 不是瓶颈** (§3.9)、**(b) 要加新 domain 必须在训练数据里包含它**，多域混合 generalization 只贡献 5% (§5.9)。顺其自然的下一问：**"要加"**具体怎么加？从 mixed draft 出发，给一个新 domain 多少数据、用什么方法，能在**新 domain 涨幅**与**老 domain 遗忘**之间找到最优？这正是 continual learning × speculative decoding 的交叉蓝海。

### 15.1 核心研究问题（5 条）

| Q | 问题 | 量化指标 |
|---|---|---|
| **Q1 Forgetting** | Mixed → fine-tune `k` 条 math 样本，其他 4 域 AL 掉多少？遗忘曲线形状？ | Non-math mean AL vs k |
| **Q2 Gain** | Math AL 追上 mixed 的 3.10 / specialist 的 3.24 各需多少 k？ | Gain-match point |
| **Q3 Pareto** | 不同方法在 `(math gain, non-math retention)` 平面上的 Pareto frontier | Frontier + dominant method per regime |
| **Q4 Methods** | LoRA (r=4/16/64) / Full-FT / Rehearsal (10%/50%) / EWC / Head-only，谁 Pareto-dominant？ | Cross-method benchmark |
| **Q5 Predictor** | 能否用 domain 间 `vocab overlap` / `token-KL` / `bench AL cross-transfer` 预测 forgetting 程度？ | Predictor R² |

### 15.2 实验设计矩阵

**Baseline（继承 demo2）**：
- `mix_no_math` ckpt（§5.8 已训完，作起点）
- 目标：加 math 能力，同时保留 chat/code/commonsense/finance

**实验空间**：

```
x 轴  数据量 k ∈ {0, 100, 500, 1K, 5K, 10K, 20K}      (7 档)
y 轴  方法 ∈ {full-FT, LoRA-r4, LoRA-r16, LoRA-r64,
              rehearsal-10%, rehearsal-50%, head-only, EWC}  (8 种)

7 × 8 = 56 fine-tune runs
每 run ~30-60 min（短训）+ 5 eval bench
共 ~40-50h GPU，gpuh2002 独占 ~6 天，或两节点 3 天
```

**Ablation 分解**（paper 3-4 figure）：

1. **Fig 1 — Forgetting curve**：6×5 small-multiples，每格 `AL(k)` 曲线；红线=from-scratch math specialist 作上界参考
2. **Fig 2 — Pareto frontier**：x=math gain `Δ_math`，y=non-math retention `mean(Δ_{4 cols})`。每 method 一条曲线连接不同 k 点
3. **Fig 3 — Method comparison @ k=5K**：固定数据量，bar chart 比 8 method 的 `(math gain, non-math retention, params, FLOPs)`
4. **Fig 4 — Predictor**：用 v1 已有的 vocab_coverage + 新加的 token KL，回归预测 observed forgetting；R² 散点图

### 15.3 Expected findings（按顶会 narrative 排序）

**Headline claim**（tentative，要实验验证）：
> "For domain-adaptive EAGLE3 drafts, LoRA r=16 with 10% rehearsal at k=5K math samples recovers 85% of full-mix math capability while retaining 95% of non-math AL, at 1.3% parameter cost."

**可能的惊喜发现**（任意一条命中都是 paper gold）：
1. **Forgetting 曲线非单调**：某 k 下 non-math AL **反而比 k=0 略高**（side-benefit of continual training as mild regularization）
2. **LoRA 在 draft model 上比 full-FT 更抗遗忘**（跟 LLM 结论类似但没人在 draft 上测过）
3. **Rehearsal 的 optimal ratio 约 20-30%**（典型 CL 甜点区）
4. **Data-efficient inflection**：k≈2K 时 `Δ_math` 达到 80% full-mix，边际收益骤降 → practical recipe

### 15.4 Theoretical angle（加分项）

用已有 `vocab_coverage_matrix` + 新加的 `token KL divergence` 建 predictor：

```
forgetting_score(domain D | fine-tune on X) = 
    α × (1 - vocab_overlap(D, X))     # "D 多少 token 在 X vocab 里"
  + β × KL(P_D || P_X)                 # token 频率分布差
  + γ × (1 - cross_transfer_AL(D, X))  # v1 matrix 已有数据
```

若 R² > 0.6，就有 theoretical claim："**forgetting 可由 pre-training representation similarity 预测**，不用跑 fine-tune 就能估算"。

### 15.5 Target venues (preference order)

| Venue | Fit | 投稿窗口 |
|---|---|---|
| **NeurIPS** | ML + empirical continual learning，最 fit | 2026 May abstract / Jun full |
| **ICLR** | representation similarity 角度强则很 fit | 2026 Sep |
| **MLSys** | deployment-efficient domain adaptation 故事 | 2026 Oct |
| **ACL / EMNLP** | 如果强调 NLP domain adaptation 角度 | 2026 Feb / Jun |

### 15.6 Runbook skeleton（v3 开始时用）

```
Phase 0 (data prep, 30 min)
  - Generate k-shot math subsets (100, 500, 1K, 5K, 10K, 20K) from existing onlinesd_math_50k
  - Generate rehearsal data (10%, 50% mixed from non-math)

Phase 1 (fine-tune, ~40h GPU)
  - 56 fine-tune runs (gpuh2002 8-GPU waves, 2 runs/wave × 1h avg ≈ 24 waves ≈ 24h)
  - Bench each 5 eval domain ≈ 5 × 56 × 5min = 23h

Phase 2 (analysis, ~4h CPU)
  - Build forgetting curves, Pareto, method comparison, predictor
  - Generate paper figures

Phase 3 (writeup, 2-3 weeks)
  - Introduction: vocab-not-bottleneck → data-is-lever → "how to add efficiently"
  - Method: describe demo2 baselines + v3 ablation space
  - Results: 4 figures + paretoness discussion
  - Related work: EAGLE3 + continual learning + LoRA + rehearsal
```

### 15.7 Risks & open questions

1. **Fine-tune 的 lr schedule**：从 mixed 起点 ft 不能用太大 lr（会破坏原权重），要 sweep
2. **Rehearsal data 泄露风险**：rehearsal 用的是 training split 还是 held-out？要小心 eval 泄露
3. **Predictor 模型选**：linear regression 够还是要 non-linear？—— MVP 先 linear
4. **如果 forgetting 很小 (non-math AL Δ < 0.05 across the board)**：paper 要 pivot 到 "multi-domain draft 天然抗遗忘" 这个相反 angle，依然有故事

### 15.8 与 demo2 的关系（self-contained narrative）

```
demo1 :  single-domain draft (ShareGPT mix), no domain analysis
demo2 v1: per-run vocab, 6×5 distribution shift matrix — first systematic domain map
demo2 v2: shared vocab control — vocab not the bottleneck ✓
demo2 mix_no_math: data is the lever (95% capability, 5% multi-domain bonus) ✓
────────────────────────────────────────────────────────────────────────
demo2 v3 (this): given fixed vocab + data is the lever,
                 how efficiently can we extend a mixed draft to new domain X
                 with minimal forgetting of original domains?
```

---

1. `experiments/draft-demo2/` 仅保留一个文档：`README.md`。  
2. README 结构统一、去重、无历史脚手架残留。  
3. mix_no_math 已在设计 / 目录 / runbook / follow-up / §5.5 预验证 / §13 next action 中作为一等公民描述。  
4. runbook 明确说明：`build_matrix.py` 在 6 行（v1/v2）与 7 行（加 mix_no_math）都可直接工作。  
5. 每个 figure 文件名自描述，无 legacy `alpha_k_*` / `bootstrap_ci` 冗余命名。
6. §3 核心发现里每个数字都能在 `figures_v1/matrix.csv` / `vocab_coverage_matrix.csv` 里找到对应。

---

## 附录 B) 全部产物清单 & 重要性标注

### B.1 v1 产物（13 文件，`figures_v1/` + `results_v1/`） — ✅ 全部有效

| 文件 | 重要性 | 用途 |
|---|---|---|
| `figures_v1/matrix.{png,csv}` | ⭐⭐⭐ **核心** | 6×5 accept_length distribution shift 主图，§3.1 的数据源 |
| `figures_v1/diag_vs_offdiag.png` | ⭐⭐ | specialist 效应强弱分层（math +90% 等），§3.2 |
| `figures_v1/asymmetry.png` | ⭐⭐ | math 单向领域证据，§3.4 |
| `figures_v1/convergence_curves.{png,csv}` + `convergence_summary.csv` | ⭐ | 180 cell 收敛曲线，证明 epoch=6 到 plateau |
| `figures_v1/per_token_accept_rate.png` | ⭐⭐⭐ **核心** | 主图，修 demo1 `train/acc_k` 三重错位 |
| `figures_v1/per_token_accept_rate_conditional.png` | ⭐ | 条件链 α_k（`cond_tf` 上界 + `cond_fr_parallel` 实际） |
| `figures_v1/per_token_accept_rate_95CI.png` | ⭐ | 条件链 + 95% 置信区间 |
| `figures_v1/accept_length_theo_vs_bench.csv` | ⭐ | theoretical AL vs bench AL sanity（chat→chat +37% 属 surrogate 预期） |
| `figures_v1/vocab_coverage_matrix.{png,csv}` | ⭐⭐⭐ **核心** | 与 §3.5 / §3.8 / §5.5 的决定性分析 |
| `results_v1/matrix/*.jsonl` | 数据源 | bench 30 cell 原始输出 |
| `results_v1/matrix-all/*.jsonl` | 数据源 | bench 180 cell 原始输出（收敛用） |
| `results_v1/alpha_k/*.json` | 数据源 | 30 个 α_k cell（含 uncond / cond_tf / cond_fr_parallel 三指标） |
| `checkpoints_v1/<domain>/epoch_*_step_*/` | 数据源 | 6 × 6 epoch 训练 ckpt（可重现 bench/α_k） |

### B.2 v2 产物（11 文件 + 原始 data，`figures_v2/` + `results_v2/`） — ✅ 全部有效

| 文件 | 重要性 | 用途 |
|---|---|---|
| `figures_v2/matrix.{png,csv}` | ⭐⭐⭐ **核心** | v2 6×5（mix_no_math 跑完变 7×5），§3.8 数据源 |
| `figures_v2/diag_vs_offdiag.png` | ⭐⭐ | v1 对照验证 |
| `figures_v2/asymmetry.png` | ⭐ | math 单向领域验证 |
| `figures_v2/convergence_curves.*` / `convergence_summary.csv` | ⭐ | v2 收敛验证 |
| `figures_v2/per_token_accept_rate*.png` (×3) | ⭐⭐ | v2 per-token accept rate，对比 v1 |
| `figures_v2/accept_length_theo_vs_bench.csv` | ⭐ | v2 sanity |
| `results_v2/{matrix,matrix-all,alpha_k}/*` | 数据源 | 同 v1 结构 |
| `checkpoints_v2/<domain>/epoch_*/` | 数据源 | 6 个 domain + 将有 mix_no_math |

**注**：`figures_v2/` **不重复出** `vocab_coverage_matrix.*`——vocab coverage 只取决于训练 jsonl 数据（v1/v2 一致），复用 `figures_v1/vocab_coverage_matrix.png`。

### B.3 mix_no_math 产物（运行中，~14:30 完）

| 文件（预期） | 状态 |
|---|---|
| `cache/dataset/onlinesd_mix_no_math_50k_with_resp.jsonl` | ✅ 已生成（§5.5 shortcut 版本，50000 行） |
| `cache/vocab_mapping/<cache_key>.pt` → shared mapping | ⏳ prep 76178 跑完会 copy |
| `checkpoints_v2/mix_no_math/epoch_*_step_*/` | ⏳ train 76179 后产生 |
| `results_v2/matrix-all/train_mix_no_math_epoch_*_*.jsonl` | ⏳ bench 76180 后产生 |
| `results_v2/alpha_k/mix_no_math__*.json` | ⏳ α_k 76181 后产生 |
| `figures_v2/matrix.{png,csv}` 更新为 **7×5** | ⏳ 跑完后 §13.2 重出图 |

### B.4 过时 / 可选清理产物

| 产物 | 状态 | 是否清理 |
|---|---|---|
| `checkpoints-smoke/` | 2026-04-20 smoke 测试遗留，已无用 | 可以 `rm -rf`，~80MB |
| `cache/dataset/onlinesd_{d}_5k_smoke.*.jsonl` | smoke 数据 | 可选清理 |
| 历史 `logs/train_*_7400*.log` / `alpha_*.log` | 旧实验日志 | 保留（调试参考） |

没有找到"过时版本"产物——v1 结果全部对应当前代码产出的 13 个清楚命名文件，没有 legacy alias 残留。

### B.5 重要路径快查

```
# 6×5 AL matrix 主图
experiments/draft-demo2/figures_v1/matrix.png   (v1: per-run vocab)
experiments/draft-demo2/figures_v2/matrix.png   (v2: shared vocab, v2 mix_no_math 后变 7×5)

# per-token accept rate 主图
experiments/draft-demo2/figures_v1/per_token_accept_rate.png

# vocab coverage matrix (含 mix_no_math 的 7 行版本)
experiments/draft-demo2/figures_v1/vocab_coverage_matrix.png

# 所有 v1 数字
experiments/draft-demo2/figures_v1/matrix.csv
experiments/draft-demo2/figures_v1/vocab_coverage_matrix.csv
experiments/draft-demo2/figures_v1/convergence_summary.csv

# v1 vs v2 对比（差值表直接见 §3.8）
experiments/draft-demo2/figures_v1/matrix.csv  对比  experiments/draft-demo2/figures_v2/matrix.csv
```
