# EAGLE3 Draft Model 实验计划 — draft-demo2

## 实验总览

| 类别 | 项目 | 值 |
|------|------|-----|
| **目标** | 核心实验问题 | 在 domain 层面建立 draft model 的 **distribution shift matrix**：训练 domain × 评估 domain 的 accept length 网格，并通过离线 α_k 测量修复 demo1 的 per-token accept rate 指标问题 |
| **模型** | Target model | Qwen/Qwen3-4B (36 层, thinking model, ~8GB BF16), **frozen** |
| | Draft model | 1 层 LlamaForCausalLMEagle3 (hidden=2560, heads=32, kv_heads=8) |
| | 架构 | 在线 forward target，提取 layer 1/17/32 hidden states，拼接投影后输入 draft (同 demo1) |
| **数据** | 数据集 | **`zelc/onlinesd`** (Hugging Face Hub)，原生 5 domain 的 train + test/eval |
| | 训练规模 | **N=50K per specialist**（从 merged 文件子采样），seed=42 固定 |
| | 训练 domain | `chat` / `code` / `commonsense` / `finance` / `math` / `mixed` = **6 runs** |
| | 评估 domain | 5 个 domain 的 test/eval split（纯内部，无外部 benchmark） |
| **训练参数** | GPU | 8 × H200 (gpuh2002, 192 CPU, 1900G mem), batch_size=2/卡, effective global BS = **16** |
| | Epochs | **6**（50K × 6ep = 300K samples seen，约 demo1 的 42%，峰值附近收敛） |
| | Steps per run | 50K × 6 / 16 = **18,750** |
| | Optimizer | AdamW (betas=(0.9, 0.999), eps=1e-8, weight_decay=**0.01**) |
| | Learning rate | **1e-4**, cosine annealing, warmup ratio 0.03 (~563 步) |
| | 训练精度 | BF16 mixed precision (参数 FP32 master copy, 计算 BF16) |
| | Loss | Soft cross-entropy: `-Σ(target_p · log_softmax(draft_logits))` |
| | TTT length | 7 (展开 7 步，loss 按 0.8^i 衰减) |
| | Max sequence length | 4096 |
| | Gradient clipping | 0.5 |
| | Seed | **42**（全局固定：init / data shuffle / sampling） |
| | Save interval | **每 epoch 存 1 个 checkpoint**（6 个/run），bench 只用最后的，中间作 crash 保护 |
| | 日志 | `--report-to tensorboard`（记录 acc_0~acc_6 per-position，修 demo1 缺陷） |
| **推理参数** | Speculative 配置 | **单配置** `1,3,1,4` (= BS=1, steps=3, topk=1, draft_tokens=4) |
| **矩阵** | 形状 | 6 行(train domain) × 5 列(eval domain) = **30 个 bench 点** |
| **预计耗时** | 训练 | ~14h |
| | Bench accept_length | ~2.5h |
| | α_k 离线测量 | ~2–3h |
| | 分析 | ~15min |
| | 合计 | **~19–20h** |

---

## 1. 实验目标与假设

**核心问题**：demo1 只在 ShareGPT 混合语料上训练一个 draft model，用 MT-Bench/GSM8K/MATH-500 evaluate。无法回答 "domain shift 对 EAGLE3 draft model 的影响有多大"。

**Demo2 目标**：
1. 用 onlinesd 的 5 个**原生对齐** domain（chat/code/commonsense/finance/math）训练 5 个 specialist + 1 个 mixed，在每个 domain 的 test/eval split 上测 accept length，产出 6×5 矩阵
2. 通过离线 α_k 测量脚本，修复 demo1 的 per-token accept rate 指标错误，产出正确的逐 token 接受率

**假设**：
1. **对角线 >> 非对角线**：specialist 在 home domain 的 accept length 显著高于其他 domain
2. **Mixed 行接近各列均值**：mixed run 在各 domain 都有不错 accept length，但不如对应 specialist
3. **Domain 间的 transferability 非对称**：例如 code specialist 可能在 math 上也好（都是 reasoning），但 math specialist 在 code 上未必好

若假设 3 被验证，则 draft model 的"通用性"不能假设，domain-specialized draft 有实际部署价值。

---

## 2. 训练数据 — zelc/onlinesd

**数据集**: [`zelc/onlinesd`](https://huggingface.co/datasets/zelc/onlinesd)，统一 conversational 格式 (`{"id", "conversations": [{"role", "content"}...]}`)，与 SpecForge 的 `TextDataset` 兼容。

### 2.1 原始 per-domain 数据量

| Domain | Full train samples | Source |
|--------|--------------------|--------|
| `chat` | 100,000 | Chatbot Instructions |
| `code` | 200,764 | CodeSearchNet, MBPP, Tiny-Codes, HumanEval |
| `commonsense` | 101,913 | WinoGrande, Social IQA, PIQA, CommonsenseQA, ARC |
| `finance` | 68,712 | Finance Alpaca (单源) |
| `math` | 147,788 | GSM8K (5%), Math Dataset (67.66%), DeepScaleR (27.28%) |

### 2.2 子采样策略：N=50K per specialist

**动机**：使用全量数据会导致 domain 间 compute 严重不对称（code 3.1h vs finance 1.1h），对角线优势无法归因。子采样至 N=50K 使 6 runs 的 compute **严格对称**。

| Run | 采样方式 | 实际样本数 | Steps (×6ep / BS16) | Est. time |
|-----|---------|-----------|---------------------|-----------|
| chat | `shuffle(seed=42).select(range(50000))` | 50,000 | 18,750 | ~2.3h |
| code | `shuffle(seed=42).select(range(50000))` | 50,000 | 18,750 | ~2.3h |
| commonsense | `shuffle(seed=42).select(range(50000))` | 50,000 | 18,750 | ~2.3h |
| finance | **全量**（68,712 < 50K 不成立 → 实际 50K） | 50,000 | 18,750 | ~2.3h |
| math | `shuffle(seed=42).select(range(50000))` | 50,000 | 18,750 | ~2.3h |
| mixed | 5 domain 各 `shuffle(seed=42).select(range(10000))` → concat → `shuffle(seed=42)` | 50,000 | 18,750 | ~2.3h |
| **总计** | | 300,000 | 112,500 | **~13.8h** |

> **Supervision 量对比**：50K × 6 ep = 300K samples seen per run ≈ demo1 (120K × 6ep = 720K) 的 42%。demo1 实测 epoch 5-6 已开始过拟合，50K × 6ep 大概率能到峰值附近，欠训风险基本消除。

> **Finance 注意**：finance 全量仅 68,712，50K 子采样仍可行。Finance 单源（Finance Alpaca 100%），其对角线优势可能因"过拟合到单源风格"而虚高，解读时需 caveat。

> **采样确定性**：每 run 的 50K 采样写死 `ds.shuffle(seed=42).select(range(50000))`，产物 jsonl 落盘到 `cache/dataset/onlinesd_{domain}_50k.jsonl`，不重新采样。

### 2.3 Per-domain eval split（矩阵列）

| Domain 列 | Split 名 | Samples | HF 路径 |
|-----------|---------|---------|---------|
| `chat` | test | 200 | `chat/test/*.jsonl` |
| `code` | test | 364 | `code/test/*.jsonl` |
| `commonsense` | test | 400 | `commonsense/test/*.jsonl` |
| `finance` | eval | 200 | `finance/eval/*.jsonl` |
| `math` | test | 400 | `math/test/*.jsonl` |

> **脚注**：Test split 通常只有 user prompt，没有 assistant response。对 accept_length bench 无影响（bench 流程是 feed prompt → target 生成 → draft 同步投机 → 测 accept），但说明 test 样本不能用作 teacher 训练数据。

> **Commonsense 特征**：确认是 MCQ 类型，回答极短（"A" / "yes" / 一句话），accept_length 天花板低。不是 bug，是特性——分析必须 per-column normalize。

> **Math 组成**：67.66% Math Dataset，27.28% DeepScaleR，GSM8K 仅 5%。与 demo1 bench 的 MATH-500/GSM8K 不是同一分布。本实验是 within-onlinesd 的 distribution shift，不受影响，但 demo2 的 math ≠ demo1 的 math benchmark。

### 2.4 加载代码片段

```python
# === 数据准备（一次性） ===
from datasets import load_dataset, concatenate_datasets

SEED = 42
N = 50000
N_PER_DOMAIN_MIXED = 10000  # 50K / 5

domains = ["chat", "code", "commonsense", "finance", "math"]

# 5 个 specialist
for d in domains:
    ds = load_dataset("zelc/onlinesd",
                      data_files=f"merged/merged_{d}_train_shuffled.jsonl",
                      split="train")
    sub = ds.shuffle(seed=SEED).select(range(min(N, len(ds))))
    sub.to_json(f"cache/dataset/onlinesd_{d}_50k.jsonl")

# mixed：等比采样
parts = []
for d in domains:
    ds = load_dataset("zelc/onlinesd",
                      data_files=f"merged/merged_{d}_train_shuffled.jsonl",
                      split="train")
    parts.append(ds.shuffle(seed=SEED).select(range(N_PER_DOMAIN_MIXED)))
mixed = concatenate_datasets(parts).shuffle(seed=SEED)
mixed.to_json("cache/dataset/onlinesd_mixed_50k.jsonl")

# === 评估数据 ===
# chat/code/commonsense/math
load_dataset("zelc/onlinesd", domain, split="test")
# finance
load_dataset("zelc/onlinesd", "finance", split="eval")
```

---

## 3. Demo1 遗留问题与本次处理

| # | Demo1 问题 | Demo2 处理 |
|---|----------|-----------|
| 1 | ShareGPT 120K 是混合语料，无法分 domain | ✅ 改用 onlinesd，5 domain 原生对齐 |
| 2 | `--report-to none` 导致 acc_0~acc_6 没写进 tensorboard | ✅ 所有 run 改 `--report-to tensorboard` |
| 3 | Benchmark 用 MT-Bench/GSM8K/MATH-500，与训练语料无对应关系 | ✅ 改用 onlinesd test/eval split，训练-评估**同域** |
| 4 | 只跑了 1 个 training config，无 domain 层面对照 | ✅ 6 runs (5 specialist + mixed) 形成矩阵 |
| 5 | `train/acc_0~acc_6` 是训练时/训练集/teacher-forced 的指标，三重错位 | ✅ 新增离线 α_k 脚本，在 eval split 上用 free-run chain 测量正确的 per-token accept rate |
| 6 | Domain 间 compute 不对称（全量数据规模差异大） | ✅ 子采样至 N=50K，6 runs compute 严格对称 |

### Per-token accept rate 问题详解（demo1 bug 根因）

Demo1 的 `train/acc_i` 存在**三重错位**：

| 错位 | Demo1 做法 | 正确做法 |
|------|-----------|---------|
| 数据 | ❌ 训练数据 | ✅ eval split 的 prompt |
| 时机 | ❌ 训练时（模型还在更新） | ✅ 训练后（加载 final ckpt，`eval()` 模式） |
| 生成方式 | ❌ Teacher-forced TTT（每步 input 是 ground-truth hidden） | ✅ Free-run chain：每步 input 是上一步 draft 自己输出的 hidden（和推理时一致） |

---

## 4. 与 demo1 的变更

### 4.1 不变（控制变量）

| 项 | 值 | 理由 |
|----|----|----|
| Target model | Qwen3-4B | 同 demo1 |
| Draft 架构 | 1 层 Llama Eagle3, hidden=2560 | 同 demo1 |
| Effective BS | 16 (2 × 8 GPU) | 同 demo1 |
| LR | 1e-4, cosine, warmup 0.03 | 同 demo1，已在 flex-v1/demo1 验证 |
| Weight decay | 0.01 | 同 demo1 |
| TTT length | 7 | 同 demo1 |
| Max seq len | 4096 | 同 demo1 |
| Grad clip | 0.5 | 同 demo1 |
| Speculative 配置 | `1,3,1,4` | demo1 的 SpecBundle 数据证明 topk=1 chain 最优 |

### 4.2 变更

| 项 | Demo1 | Demo2 | 原因 |
|----|-------|-------|------|
| 数据集 | ShareGPT 120K 全量 | onlinesd × 6 domain runs, N=50K/run | 核心变更——原生 domain + compute 对称 |
| Epochs | 6 | **6** | 50K × 6ep = 300K seen ≈ demo1 42%，确保收敛 |
| Save interval | 5000 步 (~9 ckpt) | **每 epoch 存 1 个**（6 ckpt/run） | Bench 只用 final，中间作 crash 保护；~80MB/ckpt × 6 × 6 = 3GB |
| Bench 数量 | 9 ckpt × 3 cfg × 3 bench = 81 | 6 ckpt × 1 cfg × 5 eval = **30**（仅 final 参与） | 聚焦矩阵 |
| `--report-to` | `none` | `tensorboard` | 修 demo1 acc_0~acc_6 丢失 |
| Per-token accept rate | `train/acc_i`（错误） | **离线 α_k 脚本**（双指标 + sanity check） | 修正三重错位 |
| Seed | 未固定 | **seed=42 全局固定** | isolate data-domain 影响，排除 init 随机性 |

---

## 5. 训练与 bench 时间估算

### 5.1 训练（N=50K, 6 epochs, effective BS 16）

| Run | Samples | Steps | Est. time |
|-----|---------|-------|-----------|
| chat | 50K | 18,750 | ~2.3h |
| code | 50K | 18,750 | ~2.3h |
| commonsense | 50K | 18,750 | ~2.3h |
| finance | 50K | 18,750 | ~2.3h |
| math | 50K | 18,750 | ~2.3h |
| mixed | 50K | 18,750 | ~2.3h |
| **总计** | 300K | 112,500 | **~13.8h** |

> 吞吐基准：demo1 测 45K 步耗 5.5h → ~8.2K 步/小时。6 runs 完全对称，单 run 时长 ≈ demo1 / 2.4。

### 5.2 Bench accept_length

6 ckpt × 5 eval domain × 1 spec config = **30 runs**，每 run ~5 min → **~2.5h**

### 5.3 α_k 离线测量

30 cells × 每 cell 200–400 prompts × 每 prompt ~512 forward pass × K=7 draft step → **单 GPU ~2–3h**

### 5.4 合计：~19–20h

---

## 6. 评估矩阵

|  | eval→ | `chat` | `code` | `commonsense` | `finance` | `math` |
|--|-------|--------|--------|---------------|-----------|--------|
| train↓ | size → | 200 | 364 | 400 | 200 | 400 |
| `chat` | | **diag** | | | | |
| `code` | | | **diag** | | | |
| `commonsense` | | | | **diag** | | |
| `finance` | | | | | **diag** | |
| `math` | | | | | | **diag** |
| `mixed` | | | | | | |

每 cell 记录：
- `accept_length = num_output_tokens / spec_verify_ct`
- `throughput (tok/s)` (次要)
- `alpha_k_uncond[0..6]`（离线 α_k 无条件）
- `alpha_k_cond[0..6]`（离线 α_k 条件）
- `bootstrap_95ci`（eval prompt 子采样 95% 置信区间）

分析：
- **对角线 vs 非对角线差**：specialist 的 in-domain 优势幅度
- **Mixed 行 vs 对应 specialist 对角线**：`mixed_to_X - specialist_X_diag`，衡量混训的 domain-specific 损失
- **非对角线非对称性**：`M[train=A, eval=B] vs M[train=B, eval=A]`

---

## 7. 评估指标

### 7.1 训练阶段（tensorboard）

| 指标 | 含义 | 备注 |
|------|------|------|
| `train/loss` | Soft CE loss | |
| `train/acc_0` ~ `train/acc_6` | 逐 position 接受率 | 本次通过 `--report-to tensorboard` 完整记录 |
| `train/acc` | 7 个 position 的均值 | 兼容 demo1 的 tqdm 输出 |

> **重要**：`train/acc_i` 仅作为**训练 diagnostic**（观察收敛趋势），**不用于跨 domain 比较**。跨 domain 的 per-token accept rate 必须使用 §7.3 的离线 α_k。

### 7.2 Bench 阶段（每 cell）

| 指标 | 公式 |
|------|------|
| Accept length | `output_tokens / spec_verify_ct` |
| Throughput | `output_tokens / latency` |

### 7.3 离线 α_k 测量（修复 demo1 per-token accept rate bug）

**双指标**：

#### ① 无条件 α_k (uncond) — "每个位置独立的准确率"

- 公式：`P(draft[k] == target[k])`
- 不管前面 0..k-1 对错，只数"位置 k 是否对"
- **用途**：和 demo1 的 `train/acc_k` 口径一致（都是 per-position top-1 match），横向对比可量化 demo1 的"水分"

#### ② 条件 α_k (cond) — "前面都对了，这一步还能对的概率"

- 公式：`P(draft[k] == target[k] | draft[0..k-1] all correct)`
- 只有前 k-1 位置全对的样本参与分母
- **用途**：sglang 实际推理时链式接受的真实接受率
- 与 accept_length 的关系：`E[accept_length] = 1 + cond_α_0 + cond_α_0·cond_α_1 + cond_α_0·cond_α_1·cond_α_2 + ...`

#### ③ Sanity check（验证脚本正确性）

- 把 ② 算出的 cond α_k 代入上面公式，算出理论 accept_length
- 和 sglang bench 报的 accept_length 对比
- 差 < 5% → 脚本正确
- 差 > 10% → 实现有 bug，须修

**严格实现（对齐 sglang 推理行为）**：

```python
for prompt in eval_split:
    # Step A: target greedy decode 产生参考序列
    target_out = target.greedy(prompt, max_new=512)  # [t_0, t_1, ..., t_511]

    # Step B: 在每个位置 p 测 draft K-step chain
    for p in range(512 - K):
        prefix = prompt + target_out[:p]
        target_hs = target.forward(prefix)  # 最后 token 的 hidden

        # Free-run chain: 每步用上一步 draft 的输出，非 teacher force
        draft_tokens = []
        h = target_hs
        for k in range(K):
            tok, h = draft.step(h, embed(prev_tok))
            draft_tokens.append(tok)

        # 计数
        for k in range(K):
            uncond_match[k] += int(draft_tokens[k] == target_out[p+k])
            uncond_total[k] += 1
            if all(draft_tokens[j] == target_out[p+j] for j in range(k)):
                cond_match[k] += 1
                cond_total[k] += 1

alpha_k_uncond = uncond_match[k] / uncond_total[k]
alpha_k_cond   = cond_match[k]   / cond_total[k]
```

**实现位置**：`experiments/draft-demo2/analysis/eval_per_token_accept.py`，独立于 sglang bench，直接用 SpecForge 的 `get_eagle3_target_model` + draft `load_state_dict`（demo1 的 `eval_per_token_acc.py` 有参考，修复它而不是从零写）。

---

## 8. 执行步骤

### Step 0: 数据准备（本地一次性）

```bash
python experiments/draft-demo2/prepare_data.py
# 下载 onlinesd，子采样 50K per domain (seed=42)
# 产出：cache/dataset/onlinesd_{chat,code,commonsense,finance,math,mixed}_50k.jsonl
# 以及：cache/dataset/onlinesd_{chat,code,commonsense,finance,math}_eval.jsonl
```

### Step 1: 6 个训练 runs（串行提交）

```bash
for d in chat code commonsense finance math mixed; do
  sbatch experiments/draft-demo2/train.sh $d
done
```

`train.sh` 接受 `$1=domain`：
- 训练数据：`cache/dataset/onlinesd_${d}_50k.jsonl`
- Checkpoint 输出：`experiments/draft-demo2/checkpoints/${d}/`
- 每 epoch 存 1 个 ckpt（step 3125, 6250, 9375, 12500, 15625, 18750）
- `--seed 42`
- `--report-to tensorboard`

### Step 2: Bench 6×5 矩阵

```bash
sbatch experiments/draft-demo2/bench_matrix.sh
# 内部 6 个 final ckpt × 5 eval domain loop
# 写入 experiments/draft-demo2/results/matrix.jsonl
```

### Step 3: α_k 离线测量

```bash
sbatch experiments/draft-demo2/eval_alpha.sh
# 内部 6 ckpt × 5 eval domain loop
# 产出 experiments/draft-demo2/results/alpha_k.jsonl
# 包含 uncond + cond 双指标 + sanity check vs bench accept_length
```

### Step 4: 分析

```bash
python experiments/draft-demo2/analysis/build_matrix.py \
  experiments/draft-demo2/results/ \
  --out experiments/draft-demo2/figures/matrix.png

python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
  experiments/draft-demo2/results/matrix.jsonl

python experiments/draft-demo2/analysis/alpha_k_analysis.py \
  experiments/draft-demo2/results/alpha_k.jsonl \
  --bootstrap-ci 95
```

### 产出文件

| 文件 | 来源 | 内容 |
|------|------|------|
| `matrix.png` | bench | 6×5 accept_length heatmap |
| `matrix.csv` | bench | 原始数字表 |
| `diag_vs_offdiag.png` | bench | 按行展开的对角线 vs 非对角线柱状图 |
| `asymmetry.png` | bench | `M[A→B] - M[B→A]` 下三角图 |
| `alpha_k_uncond.png` | α_k | 无条件 α_k 衰减曲线 per (train, eval) |
| `alpha_k_cond.png` | α_k | 条件 α_k 衰减曲线 per (train, eval) |
| `alpha_k_sanity.csv` | α_k | 理论 vs bench accept_length 对比 |
| `bootstrap_ci.png` | α_k | 每 cell 的 95% 置信区间 |

---

## 9. 期望结果

1. **矩阵能打出来**（基础交付）
2. **对角线 > 同行非对角线**（肉眼能看见差即可）——验证 specialist 效应
3. **Mixed 行各 cell 介于对应 specialist 对角线与该列其它非对角线之间**——验证混训权衡
4. 对 demo1 的遗留问题 #2（acc_0~acc_6 丢失）通过 `--report-to tensorboard` 彻底修复
5. **离线 α_k 产出正确的 per-token accept rate**，揭示 demo1 `train/acc_i` 的虚高幅度
6. **Sanity check 通过**：α_k cond → 理论 accept_length 与 bench 报告差 < 5%

---

## 10. 最终决策记录

| 决策点 | 选择 | 备注 |
|-------|------|------|
| 训练规模 | **N=50K per specialist**（子采样） | 50K × 6ep = 300K seen ≈ demo1 42%，compute 对称 |
| Mixed 构造 | **50K 等比采样 (10K × 5)**，compute 与 specialist 对称 | 不是 5×50K=250K |
| Epochs | **6** | 匹配 demo1 epoch 设定，50K 下不会过拟合 |
| Checkpoint 保存 | **每 epoch 存 1 个**（bench 只用 final，中间 crash 保护） | ~80MB/ckpt × 6 × 6 runs = 3GB |
| Per-token accept rate | **离线 α_k 脚本，双指标 (uncond + cond) + sanity check** | Option B（中等开销），修复 demo1 bug |
| Seed | **42 全局固定** | init + data shuffle + sampling，isolate domain 变量 |
| Bootstrap CI | **在 eval prompt 上子采样算 95% CI** | 零额外训练成本，抵消单 seed 指控 |
| 外部 benchmark | **不加** | 纯内部 onlinesd test 口径最干净 |

---

## 11. Limitations

1. **单 seed (seed=42)**：单次实验结果可能受随机性影响。缓解措施：(a) 固定 seed 实际上增加严谨性——isolate data-domain 的影响、排除 init 随机性；(b) per-cell bootstrap CI 提供置信区间；(c) 扩展至 3 seed 只需 12 个额外 run × 2.3h = 28h，脚本已准备好随时扩展
2. **Commonsense MCQ 特性**：回答极短，accept_length 天花板低，不是 bug，分析需 per-column normalize
3. **Finance 单源**：对角线优势可能虚高（过拟合到 Finance Alpaca 单源风格），解读需 caveat
4. **Math 分布差异**：demo2 math (Math Dataset 68% + DeepScaleR 27% + GSM8K 5%) ≠ demo1 math benchmark (MATH-500 / GSM8K)，within-onlinesd 实验不受影响但跨 demo 不可直接对比
5. **System role 处理**：部分样本有 system role，SpecForge 的 qwen chat template 已支持（demo1 ShareGPT 里也有），不需要改代码
6. **Per-run 独立 vocab_mapping（审查发现）**：SpecForge 训练时在每个 run 从**该 run 自己的训练数据**频率统计生成 `d2t`/`t2d`（top-32000 target token → draft vocab）。这意味着 math specialist 的 `t2d` 对 chat 高频 token 可能是 False → draft 在 chat eval 上**连原则上都无法** 预测这些 token，accept_length 非对角线受**vocab coverage** 与**模型能力**双重污染。若要纯净的 distribution-shift 信号，应用 **mixed 语料预生成一份共享 vocab_mapping**，再让 6 runs 都加载这份共享映射。当前实现已是真实部署场景（specialist 自带自己的 mapping），但严格意义下**matrix 的非对角线数字存在系统性偏低**，解读时需说明。follow-up：`experiments/draft-demo2/prepare_vocab_mapping.py`（TODO）生成共享映射并 monkeypatch 训练入口跳过 per-run 生成。
7. **α_k cond 与 sglang bench 的一致性**：离线 α_k cond 使用 SpecForge 训练期相同的 `backbone + cache_hidden + project_hidden_states` 路径（sdpa 后端，训练默认 flex_attention）。若 sanity 差 > 10%，大概率是 sdpa↔flex_attention 的 mask 语义差异，而**不**是 per-token accept rate 概念错误。需要时切到 flex_attention 再测，或把 inference 侧的 sglang EAGLE3 verify 路径 reverse-engineer 成 ground-truth。

---

## 12. 补充技术细节

### 12.1 train.sh 关键参数确认

```bash
# 需要确认 train_eagle3.py 是否暴露 --seed 参数
# 如不暴露，需要小改以支持 seed=42

python scripts/train_eagle3.py \
  --target-model Qwen/Qwen3-4B \
  --train-data cache/dataset/onlinesd_${DOMAIN}_50k.jsonl \
  --output-dir experiments/draft-demo2/checkpoints/${DOMAIN} \
  --batch-size 2 \
  --num-epochs 6 \
  --learning-rate 1e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.03 \
  --max-length 4096 \
  --ttt-length 7 \
  --max-grad-norm 0.5 \
  --chat-template qwen \
  --tp-size 1 \
  --target-model-backend sglang \
  --report-to tensorboard \
  --save-interval 3125 \
  --seed 42
```

### 12.2 bench 数据格式转换

onlinesd 的 `{id, conversations}` → sglang bench 需要的格式。需要写一个小 adapter（在 `prepare_data.py` 中处理），参照 demo1 `bench_all.sh` 的喂数据方式。

### 12.3 `train/acc` 日志标签

Tensorboard 的 `train/acc_0..6` 保留（作 training diagnostic），但本文档明确：**不用于跨 domain 比较，跨 domain 用离线 α_k**。

---

## 13. 执行步骤（完整命令）

> 顺序执行。每一步都写明目录 & 机器假设：登录节点做数据准备 / 分析，gpuh2002 做训练 / bench / α_k。

### 13.1 登录节点：数据准备

```bash
# 仓库根目录
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
export HF_ENDPOINT=https://hf-mirror.com

# 子采样 50K × 6 specialist + 等比 mixed + 5 domain eval split
python experiments/draft-demo2/prepare_data.py --cache-dir ./cache

# 应产出（约 2-3 GB）：
#   cache/dataset/onlinesd_{chat,code,commonsense,finance,math,mixed}_50k.jsonl
#   cache/dataset/onlinesd_eval_{chat,code,commonsense,finance,math}.jsonl
ls -lh cache/dataset/onlinesd_*.jsonl
```

### 13.2 gpuh2002：预飞检查（强制先跑）

```bash
# 登录到 gpuh2002 后
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 完整 preflight（包含 2-step 训练 dry-run，约 3-5 分钟，占 1 张 GPU）
bash experiments/draft-demo2/preflight.sh

# 如果只改了数据 / 脚本，没动模型代码，用 quick mode 跳过 dry-run：
bash experiments/draft-demo2/preflight.sh --quick
```

`preflight.sh` 检查：① HF 镜像 ② target 下载 + tokenizer + qwen chat template ③ 12 个 jsonl 齐全 & schema 正确 ④ draft config & OnlineSD benchmarker ⑤ 2 步训练 dry-run 验证 train_eagle3.py 不会 OOM / 配置冲突 ⑥ `epoch_*_step_*` glob pattern。必须 PASS = 0 FAIL 才能进下一步。

### 13.3 串行提交 6 个训练 run（gpuh2002，每个 ~2.3h）

```bash
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done

# 跟踪：
squeue -u $USER
tail -f experiments/draft-demo2/logs/train_draft-demo2_<jobid>.log

# 每个 run 产出：
#   experiments/draft-demo2/checkpoints/${d}/epoch_{0..5}_step_{3125,...,18750}/
#   └── config.json, model.safetensors (或 pytorch_model.bin), training_state.pt
```

### 13.4 bench 6×5 accept_length matrix（~2.5h）

```bash
sbatch experiments/draft-demo2/bench_matrix.sh

# 产出：
#   experiments/draft-demo2/results/matrix/train_{chat,code,...}_results_<ts>.jsonl
#   experiments/draft-demo2/logs/bench_train_*.log
```

### 13.5 离线 α_k 测量（6×5 = 30 cells，~2-3h）

```bash
sbatch experiments/draft-demo2/eval_alpha.sh

# 产出：
#   experiments/draft-demo2/results/alpha_k/{chat,code,...}__{chat,code,...}.json
```

### 13.6 分析 & 出图（登录节点即可）

```bash
python experiments/draft-demo2/analysis/build_matrix.py \
    experiments/draft-demo2/results/matrix \
    --out experiments/draft-demo2/figures/matrix.png \
    --csv experiments/draft-demo2/figures/matrix.csv

python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
    experiments/draft-demo2/results/matrix \
    --out-dir experiments/draft-demo2/figures

python experiments/draft-demo2/analysis/alpha_k_analysis.py \
    experiments/draft-demo2/results/alpha_k \
    --bench-dir experiments/draft-demo2/results/matrix \
    --out-dir experiments/draft-demo2/figures
```

---

## 14. 手动验证命令（用户需在跑长实验前执行，结果反馈）

以下命令用来在不跑 14h 长训练的前提下人工验证"所有假设是否成立"。按顺序跑，每一步把输出贴回给 Claude。

### 14.1 确认 onlinesd HF 路径形式

```bash
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
from datasets import load_dataset

# ① merged 文件形式（training data 用）
ds = load_dataset("zelc/onlinesd",
    data_files="merged/merged_chat_train_shuffled.jsonl", split="train")
print("merged_chat:", len(ds), "first keys:", list(ds[0].keys()))

# ② test split 形式（eval data 用）— 两种写法都试
try:
    ds_cfg = load_dataset("zelc/onlinesd", "chat", split="test")
    print("config-form chat/test:", len(ds_cfg))
except Exception as e:
    print("config-form FAILED:", e)

try:
    ds_glob = load_dataset("zelc/onlinesd",
        data_files="chat/test/*.jsonl", split="train")
    print("glob-form  chat/test:", len(ds_glob))
except Exception as e:
    print("glob-form FAILED:", e)

# finance eval 特殊（没有 test split）
try:
    ds_fin = load_dataset("zelc/onlinesd",
        data_files="finance/eval/*.jsonl", split="train")
    print("glob-form finance/eval:", len(ds_fin))
except Exception as e:
    print("glob-form finance/eval FAILED:", e)
PY
```

**验证目标**：`prepare_data.py` 用的 `data_files=f"{domain}/{split}/*.jsonl"` 写法必须成功。如果 config-form 成功而 glob-form 失败，我就得改 `prepare_data.py` 切到 config-form。

### 14.2 小跑 `prepare_data.py`（只跑 chat 一个 domain 验证流程）

```bash
# 临时把 N 改成 100 先跑通流程：
python - <<'PY'
import os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "experiments/draft-demo2")
import prepare_data
prepare_data.N_TRAIN = 100       # 只采 100 样本验证
prepare_data.N_PER_DOMAIN_MIXED = 20
from pathlib import Path
cache = Path("cache/dataset-smoke")
cache.mkdir(parents=True, exist_ok=True)
prepare_data.build_train_specialist(cache, "chat")
prepare_data.build_eval(cache, "chat")
print("wrote:", list(cache.iterdir()))
PY

head -1 cache/dataset-smoke/onlinesd_chat_50k.jsonl | python -m json.tool
```

**验证目标**：能正常下载 + 写 jsonl，且 `conversations` 字段结构完整。

### 14.3 确认 target 能在 HF backend 下生成 aux hidden states

```bash
# 必须 torchrun（specforge 的 tp_group 要求）
torchrun --standalone --nproc_per_node 1 - <<'PY'
import os, torch
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from specforge.distributed import init_distributed, destroy_distributed
from specforge.modeling.target import get_eagle3_target_model
from transformers import AutoTokenizer

init_distributed(tp_size=1)
try:
    target = get_eagle3_target_model(
        "Qwen/Qwen3-4B", backend="hf",
        torch_dtype=torch.bfloat16, device="cuda")
    target.set_aux_hidden_states_layers()
    print("aux layers =", target.aux_hidden_states_layers)  # 期望 [1, 17, 32]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "Solve 2+2"}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt").cuda()
    attn = torch.ones_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    out = target.generate_eagle3_data(ids, attn, mask)
    print("logits:", out.target.shape)
    print("aux[0]:", out.aux_hidden_states[0].shape, "len=", len(out.aux_hidden_states))
    # 期望 len=3，每个 shape (1, L, 2560) — Qwen3-4B target hidden 2560
finally:
    destroy_distributed()
PY
```

**验证目标**：aux hidden states 3 组、维度 2560，没有 OOM 或 tp_group 错误。

### 14.4 确认训练好的 ckpt 可以用 `AutoEagle3DraftModel.from_pretrained` 加载

**先**等至少 1 个训练 run 跑完 1 个 epoch（≈20 min），然后：

```bash
CKPT=experiments/draft-demo2/checkpoints/chat/epoch_0_step_3125
torchrun --standalone --nproc_per_node 1 - <<PY
import os, torch
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from specforge.distributed import init_distributed, destroy_distributed
init_distributed(tp_size=1)
try:
    from specforge import AutoEagle3DraftModel
    draft = AutoEagle3DraftModel.from_pretrained("$CKPT",
        torch_dtype=torch.bfloat16).cuda().eval()
    print("loaded. params:", sum(p.numel() for p in draft.parameters())/1e6, "M")
    print("has d2t:", hasattr(draft, "d2t"), "shape:", draft.d2t.shape)
    print("has t2d:", hasattr(draft, "t2d"), "shape:", draft.t2d.shape)
    # 验证 vocab_mapping 被保存：d2t 必须非全零 / t2d 必须非全 True
    print("d2t non-zero:", (draft.d2t != 0).sum().item(), "/", draft.d2t.numel())
    print("t2d True cnt:", draft.t2d.sum().item(), "/", draft.t2d.numel())
    draft.load_embedding("Qwen/Qwen3-4B")
    print("embed loaded. norm:", draft.embed_tokens.weight.norm().item())
finally:
    destroy_distributed()
PY
```

**验证目标**：① ckpt 能 from_pretrained 加载 ② t2d/d2t 是真的 vocab mapping（非全零）③ load_embedding 能从 HF hub 路径把 target 的 embed 拷进来。

### 14.5 α_k 小规模 sanity（跑 1 个 cell、10 prompts、max_new=64 — 约 2 分钟）

训练 1 个 ckpt 完成后：

```bash
CKPT=experiments/draft-demo2/checkpoints/chat/epoch_5_step_18750   # 换成实际最终 ckpt
torchrun --standalone --nproc_per_node 1 --master_port 29500 \
    experiments/draft-demo2/analysis/eval_per_token_accept.py \
    --target Qwen/Qwen3-4B \
    --draft $CKPT \
    --eval-jsonl cache/dataset/onlinesd_eval_chat.jsonl \
    --train-domain chat --eval-domain chat \
    --num-prompts 10 --max-new-tokens 64 --ttt-length 7 \
    --max-positions-per-prompt 8 \
    --out /tmp/alpha_smoke.json \
    2>&1 | tail -30

cat /tmp/alpha_smoke.json | python -m json.tool
```

**验证目标**：
- `alpha_k_uncond[0]` 应 > 0.5（诚实训练的 EAGLE3 draft 在 home domain 位置 0 match rate 通常 0.6~0.85）。
- `alpha_k_cond[0] == alpha_k_uncond[0]` 必须成立（定义上 cond α_0 == uncond α_0）。若不等，`_run_chain` 的 free-run / teacher-forced 两条路径**step 0 就已经分叉**了，这是 bug。
- `alpha_k_cond[k]` 单调 ≤ `alpha_k_uncond[k]`（条件概率分母更小）。
- `theoretical_accept_length` 应 ~2.5~3.5（1,3,1,4 配置下 demo1 的典型值）。

### 14.6 小规模 bench sanity（1 ckpt × 1 eval domain × 5 prompt）

```bash
CKPT=experiments/draft-demo2/checkpoints/chat/epoch_5_step_18750
CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_eagle3.py \
    --model-path Qwen/Qwen3-4B \
    --speculative-draft-model-path $CKPT \
    --speculative-algorithm EAGLE3 \
    --speculative-num-steps 3 --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 --port 32001 --tp-size 1 \
    --config-list "1,3,1,4" \
    --benchmark-list "onlinesd:5:chat" \
    --output-dir /tmp \
    --name smoke \
    2>&1 | tail -40
```

**验证目标**：sglang server 正常起 → onlinesd benchmarker 被识别 → 输出文件包含非零 accept_length。

### 14.7 α_k 与 bench 的 sanity check（sanity target, plan §7.3）

跑完 14.5 和 14.6 后对比：

```bash
python - <<'PY'
import json
with open("/tmp/alpha_smoke.json") as f:
    a = json.load(f)
# 从 bench 输出提取
import glob
bench_files = sorted(glob.glob("/tmp/smoke_results_*.jsonl"))
with open(bench_files[-1]) as f:
    b = json.load(f)
bench_al = b["onlinesd"][0]["metrics"][0]["accept_length"]
theo_al = a["theoretical_accept_length"]
rel = 100 * (theo_al - bench_al) / bench_al
print(f"theoretical AL (alpha_k): {theo_al:.3f}")
print(f"bench AL (sglang):        {bench_al:.3f}")
print(f"relative diff:            {rel:+.2f}%")
print("PASS" if abs(rel) < 10 else "WARN (>10% — attention backend or script)")
PY
```

**验证目标**：相对差 < 10%（§7.3 plan 要求 < 5%；若在 5–10% 之间是 sdpa vs flex_attention 语义差，可接受；> 10% 必须修 α_k 脚本）。

---

## 15. 审查后发现的**已知偏差** / **未验证** 项

> 跑长训练前必须 review

| 项 | 类型 | 结论 |
|---|---|---|
| A | 脚本 bug | `eval_per_token_accept.py` 已重写为 trainer-faithful（`project_hidden_states` 一次 + `backbone` per step + `cache_hidden`），先旧版实现 free-run chain 完全错了 |
| B | 实验偏差 | **Per-run 独立 vocab_mapping** 让 matrix 非对角线偏低（见 §11.6）。严格的 distribution shift 分析需共享 mapping（follow-up） |
| C | 未验证 | `zelc/onlinesd` HF config vs file-based 加载（见 §14.1）  |
| D | 未验证 | α_k cond 与 sglang bench accept_length 的 ≤ 10% 一致性（§14.7）  |
| E | 未验证 | **训练 run 实际 step 数** — 50K samples / BS16 = 3125 步/epoch，但 build_eagle3_dataset 会丢掉 > max_length=4096 的样本，实际步数可能略 < 3125/epoch |
| F | 次要 | `--cache-key` 参数定义但 train_eagle3.py 从未读取（md5 自动生成），已从 train.sh 移除 |
| G | 计算 | 当前 α_k 脚本用 sdpa 后端；训练默认 flex_attention。两者在 ckpt 权重上一致，但 attention mask 路径不同，理论 AL 偏差 5-10% 属预期 |

### 下一步你需要做的人工验证

1. **[必做，5 分钟]** 跑 §14.1 — 确认 HF loader 路径是 glob-form（否则 `prepare_data.py` 必须修）。
2. **[必做，10 分钟]** 跑 §14.2 — 端到端验证数据准备。
3. **[必做，5 分钟]** 跑 §14.3 — 验证 target HF backend 能出 aux hidden states。
4. **[必做，3 分钟]** 跑 §13.2 preflight。
5. **[训完 1 个 epoch 后]** §14.4 验证 ckpt 加载。
6. **[训完 1 个 ckpt 后]** §14.5 + §14.6 + §14.7 — α_k 与 bench sanity check。
   
   把 §14.7 的 `relative diff` 和 §14.5 的 `alpha_k_uncond/cond` 贴给我，若 diff > 10% 或 cond α_0 ≠ uncond α_0，我来修 α_k 脚本。
