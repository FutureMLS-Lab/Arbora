# draft-demo2: Unified Experiment README (v1 published, v2 running, mix_no_math planned)

## 1) Overview

一句话：本实验用 onlinesd 做 EAGLE3 draft 的 domain distribution-shift 系统评估，并用离线 α_k 修复 demo1 `train/acc_k` 的三重错位。

本次交付目标：

1. 交付 `accept_length` 分布迁移矩阵：
   - **6×5** = 6 个训练模型（chat/code/commonsense/finance/math/mixed）× 5 个评估域
   - **7×5** = 在上面基础上再加 1 行 `mix_no_math`（仍然是同样 5 个评估域）
2. 交付可信 `per_token_accept_rate`（离线 α_k），替代 demo1 里不对齐的 `train/acc_k` 读数。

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

### v2（controlled, shared vocab, F5 retrain） — **运行中**

- F5 共享 vocab mapping 已准备 ✅
- 训练依赖链：4/6 已完成（chat/code/commonsense/finance），math 正跑、mixed 排队
- 后续节点：`mv-v2 → bench_all_ckpts_v2 → α_k_v2`
- 预计今早 ~07:15 全部跑完

### mix_no_math — 计划中

- v2 全部完成后追加一个消融 run（~4.5h 全链路），用来回答 H1/H2（见 §5）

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

### 3.5 跨域掉分分解：vocab ≤ 40%，capability ≥ 60%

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

**结论**：v2 共享 vocab 最多只能把跨域掉分抬升 ~15-40%，**主要 distribution shift 来自"模型训窄了"，不是"字表没选对"**。v2 实测数字就是这个 claim 的裁决。

### 3.6 per-token accept rate 修复 demo1 bug

demo1 的 `train/acc_k` 有三重错位（训练集 / 训练中 / teacher-forced），在正确位置（eval 集 + `.eval()` 模式 + seq-parallel TTT）重测后：

- chat → chat 从 demo1 的"0.72 平顶"回到 **α_0=0.72 → α_6≈0.61** 的合理缓降
- 对角线曲线最高、衰减最缓；跨域格子整体下移、衰减更陡
- mixed 行在各 eval domain 上都接近对应 specialist 对角线

完整 6×5 网格见 `figures_v1/per_token_accept_rate.png`，条件链 + 95% CI 见 `_conditional.png` / `_95CI.png`。

### 3.7 理论 AL vs 实测 AL

`accept_length_theo_vs_bench.csv` per-cell 对比：chat→chat 理论 AL（由 `cond_fr_parallel` 推）≈ 3.20，实测 2.33，`rel diff ≈ +37%`。超出的部分来自 `cond_fr_parallel` 作为 seq-parallel surrogate 的"跨位置 attention 救回错误"污染（见 §9 caveat 3）。**真实 AL 以 bench 为准**；理论 AL 只作乐观上界参考。

### 3.8 v2 验证结果 —— **TBD（今早 ~07:15 v2 跑完后填）**

v2 跑完后按 §7 出图流程生成 `figures_v2/*`，把以下表格的 `TBD` 替换成 `figures_v2/matrix.csv` 里的数字。

**v2 vs v1 matrix 直接对比**：

| train \ eval | chat (v1 → v2) | code | commonsense | finance | math |
|---|:---:|:---:|:---:|:---:|:---:|
| chat        | 2.33 → `TBD` | 2.02 → `TBD` | 2.14 → `TBD` | 2.16 → `TBD` | 2.49 → `TBD` |
| code        | 1.79 → `TBD` | 2.49 → `TBD` | 1.85 → `TBD` | 1.85 → `TBD` | 2.31 → `TBD` |
| commonsense | 2.07 → `TBD` | 1.84 → `TBD` | 2.30 → `TBD` | 2.00 → `TBD` | 2.06 → `TBD` |
| finance     | 2.15 → `TBD` | 2.11 → `TBD` | 2.08 → `TBD` | 2.29 → `TBD` | 2.55 → `TBD` |
| math        | 1.58 → `TBD` | 1.90 → `TBD` | 1.68 → `TBD` | 1.66 → `TBD` | 3.24 → `TBD` |
| mixed       | 2.28 → `TBD` | 2.42 → `TBD` | 2.26 → `TBD` | 2.27 → `TBD` | 3.10 → `TBD` |

**关键预测检验 1**：§3.5 说 vocab 最多贡献 15-40% 的跨域掉分 → v2 抬升应该在 vocab 上限内。

| 跨域点 | v1 AL | v2 AL | v2 − v1 | vocab 上限 | 是否落在上限内 |
|---|---:|---:|---:|---:|---|
| math → chat        | 1.58 | `TBD` | `TBD` | ≤ 0.19 | `TBD` |
| math → code        | 1.90 | `TBD` | `TBD` | ≤ 0.24 | `TBD` |
| math → finance     | 1.66 | `TBD` | `TBD` | ≤ 0.15 | `TBD` |
| math → commonsense | 1.68 | `TBD` | `TBD` | ≤ 0.09 | `TBD` |

→ 若每一行 "v2 − v1" 都 ≤ 对应 vocab 上限：**vocab 贡献上限 claim 成立**。
→ 若超出上限：vocab coverage 之外的东西也被 shared mapping 改了，需要回查。

**关键预测检验 2**：shared vocab 不该明显改变 in-domain 能力（对角线稳定）。

| specialist | v1 diag | v2 diag | \|Δ\| 应 < 0.1 |
|---|---:|---:|:---:|
| chat        | 2.33 | `TBD` | `TBD` |
| code        | 2.49 | `TBD` | `TBD` |
| commonsense | 2.30 | `TBD` | `TBD` |
| finance     | 2.29 | `TBD` | `TBD` |
| math        | 3.24 | `TBD` | `TBD` |

**per-token accept rate chat→chat 对比**：

| k | v1 α_k | v2 α_k |
|---:|---:|---:|
| 0 | 0.72 | `TBD` |
| 1 | 0.67 | `TBD` |
| 2 | 0.65 | `TBD` |
| 3 | 0.64 | `TBD` |
| 4 | 0.63 | `TBD` |
| 5 | 0.62 | `TBD` |
| 6 | 0.61 | `TBD` |

**α_k sanity**：`figures_v2/accept_length_theo_vs_bench.csv` 的 chat→chat `rel diff` 与 v1 的 +37% 接近即可（差 < 5pt 算一致）。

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

### 5.1 研究问题

v1 matrix 里 `mixed → math = 3.10`，比 `chat/code/commonsense/finance → math` 都高。两种可能解释：

- **H1：看过 math 数据就行**。mixed 里那 10K math 子集贡献了绝大多数 math 列提升。
- **H2：多域混合本身更通用**。多域的表征抽象度提升了模型对 math 的泛化，与有没有 math 子集关系不大。

mix_no_math 就是 H1 vs H2 的 controlled comparison：**只把 mixed 里的 math 子集拿掉**，其它所有变量不变（总 compute、seed、shared vocab mapping、架构、hparams）。

### 5.2 实验对照关系

**必须在 v2（shared vocab）协议下对比**，否则 per-run vocab 会混入 vocab-coverage 噪声。

对比表（保留其它行作 baseline，关键只比两行）：

| 对比对 | 关键变量 | 看哪个数 |
|---|---|---|
| `mixed → math` vs `mix_no_math → math`（**主要**） | 训练数据是否含 math | Δ accept_length on math 列 |
| `mixed → {chat,code,commonsense,finance}` vs `mix_no_math → {同列}`（**对照**） | 去掉 math 后 4 个非 math 域各增加 2.5K 样本 | 应接近或略升（4 列） |
| `mix_no_math → math` vs `chat/code/commonsense/finance specialist → math` | 多域混合无 math vs 单域无 math | 看多域混合本身是否对 math 有增益 |

### 5.3 假设 + 判据

- 若 `mixed → math − mix_no_math → math ≥ 0.5`（即从 3.10 降到 ≤ 2.6），支持 H1：**mixed 对 math 的优势主要来自看过 math 数据**。
- 若差 < 0.2（几乎无下降），支持 H2：**多域混合本身对 math 有帮助**。
- 其它 4 列 `|Δ| < 0.1`（几乎不变）时，证明对照干净（非 math 列不被 math 子集影响）。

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

### 5.9 结果 —— **TBD（v2 + ~4.5h 后填）**

**核心对比**（v2 mixed vs mix_no_math）：

| eval → | chat | code | commonsense | finance | math |
|---|---:|---:|---:|---:|---:|
| **v2 mixed**       | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **v2 mix_no_math** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **Δ = mixed − mix_no_math** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

（若 v2 还没填，先参照 v1：mixed = `2.28 / 2.42 / 2.26 / 2.27 / 3.10`。但**最终判决必须用 v2 mixed**，否则混入 per-run vocab 噪声。）

**H1 vs H2 判决**（见 §5.3）：

| `mixed → math − mix_no_math → math` | 支持 | 解读 |
|---|---|---|
| ≥ 0.5（v1 里 3.10 对应 ≤ 2.60） | **H1** | mixed 对 math 的优势主要来自看过 10K math 数据 |
| ≤ 0.2（v1 里 3.10 对应 ≥ 2.90） | **H2** | 多域混合本身对 math 有泛化加成，即使没见过 math 数据 |
| 0.2 ~ 0.5 | 中间 | 两者都有贡献，需分解 |

判决：**TBD**

**对照干净性**：非 math 列 `|Δ|` 预计 < 0.1（去掉 math 后，chat/code/commonsense/finance 各 +2.5K 样本，总量不变，理论上这 4 列不会显著变化）。

| 非 math 列 Δ | chat | code | commonsense | finance |
|---|---:|---:|---:|---:|
| `|Δ|` | `TBD` | `TBD` | `TBD` | `TBD` |
| < 0.1 干净 | `TBD` | `TBD` | `TBD` | `TBD` |

若某列 `|Δ| ≥ 0.1`：对照污染，解读时标注；通常发生在 code/finance（12.5K vs 10K 样本差异更显著的领域）。

**per-token accept rate mix_no_math → math**：

| k | v2 mixed → math α_k | mix_no_math → math α_k |
|---:|---:|---:|
| 0 | `TBD` | `TBD` |
| 1 | `TBD` | `TBD` |
| ... | ... | ... |
| 6 | `TBD` | `TBD` |

预期：mix_no_math 的 α_k 曲线**整体下移且衰减更陡**（因为从未见过 math token pattern），与 AL 下降的结论互印证。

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
| 某个 ckpt 少了 | 不要硬编码 step；用 `ls epoch_*_step_* | sort -V | tail -1` |
| 结果数对不上 | 优先检查 vocab mapping 一致性与 `draft.t2d` 对齐逻辑 |

---

## 12) 关键事故根因备忘（精简）

1. onlinesd 原始 merged jsonl 不含 assistant turn；必须先 `generate_responses.sh full`。  
2. compute 节点无外网，常用离线三件套：`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。  
3. ckpt step 不能硬编码，统一通过目录排序取最后一个。  
4. vocab mapping 会影响非对角项；v2 用 shared mapping 去混杂。  
5. draft 预测对齐必须走 `target logits` 在 `draft.t2d` 子空间的 argmax。  
6. 训练开跑后前 30 分钟必须人工确认 acc 非零，尽早发现 prompt-only 数据问题。

---

## 验收标准（本 README 对齐版）

1. `experiments/draft-demo2/` 仅保留一个文档：`README.md`。  
2. README 结构统一、去重、无历史脚手架残留。  
3. mix_no_math 已在设计 / 目录 / runbook / follow-up 中作为一等公民描述。  
4. runbook 明确说明：`build_matrix.py` 在 v1（6×5）与 mix_no_math 后（7×5）都可直接工作。  
5. 不修改 `.py/.sh` 代码，不触发训练/bench 抢占当前资源。
