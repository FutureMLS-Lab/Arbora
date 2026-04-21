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
# 以及：cache/dataset/onlinesd_eval_{chat,code,commonsense,finance,math}.jsonl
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
# 写入 experiments/draft-demo2/results/matrix/train_<row>_results_<ts>.jsonl
```

### Step 3: α_k 离线测量

```bash
sbatch experiments/draft-demo2/eval_alpha.sh
# 内部 6 ckpt × 5 eval domain loop
# 产出 experiments/draft-demo2/results/alpha_k/<train>__<eval>.json
# 包含 uncond + cond 双指标 + sanity check vs bench accept_length
```

### Step 4: 分析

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

> 注：§13 里是同一组命令（更完整、带时间估计）。以 §13 为准。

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

## 13. 实验执行 Runbook（从零到出图）

> **前置**：你已在 `gpuh2001` / `gpuh2002` 上有 SpecForge 的 conda 环境 `specforge`（demo1 已验证），仓库 checkout 在 `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`。
>
> **⚠️ 所有命令都从 `SpecForge/` 仓库根目录执行**——不要在其父目录 `speculative-decoding/` 里跑，否则 `experiments/draft-demo2/checkpoints/...` 相对路径会解析错（看起来所有 ckpt 都 MISSING，其实是 pwd 错了）。
>
> **节点分配**：训练在 `gpuh2001`（`train.sh` 里写死），bench / α_k 在 `gpuh2002`（`bench_matrix.sh` / `eval_alpha.sh` 里写死）。想分流或换节点直接 `sbatch -w <node>` 覆盖。

### Step 0 — 数据准备（登录节点，10 分钟，一次性）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
export HF_ENDPOINT=https://hf-mirror.com
python experiments/draft-demo2/prepare_data.py
```

产出 12 个 jsonl 到 `cache/dataset/`（6 × 50K 训练 + 5 × eval）。**完成后**：

```bash
bash experiments/draft-demo2/preflight.sh    # ~10 秒，无 GPU
```

必须打印 `green — submit training`。否则修完再往下。

### Step 1 — 提交 6 个训练 run（gpuh2001，~2.3h/run）

```bash
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done
squeue -u $USER                              # 看排队
tail -f experiments/draft-demo2/logs/train_*.log
```

每 run 产出 `experiments/draft-demo2/checkpoints/${d}/epoch_*_step_*/`，一共 6 个 ckpt（每 epoch 末保存一次），bench 只取最新的。

> **final step 数 ≈ 18750**。实际值取决于 jsonl 经 `normalize_conversations` + `max_length=4096` 截断后剩多少行，每 epoch = `floor(valid_rows / BS=16)`。例如 chat 丢了 9 行剩 49991 → 3124 步/epoch → final=`epoch_5_step_18744`。bench / α_k 脚本都用 `ls epoch_*_step_* | sort -V | tail -1` 自动挑最新，step 数差异无需关心。
>
> **想加速**：6 个 job 串行排在 gpuh2001 要 ~14h。用 `sbatch -w gpuh2002 experiments/draft-demo2/train.sh <d>` 把一半分流到 gpuh2002，wall time 砍半。

### Step 1.5 — 训练完成后核验 6 个 final ckpt 都在

```bash
for d in chat code commonsense finance math mixed; do
    last=$(ls -d experiments/draft-demo2/checkpoints/$d/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
    if [[ -f "$last/config.json" ]]; then
        echo "$d OK  ($last)"
    else
        echo "$d MISSING — sbatch experiments/draft-demo2/train.sh $d"
    fi
done
```

全 OK 才 sbatch bench。**不要**写成硬编码路径如 `ls .../epoch_5_step_18750/config.json`——某域 step 数可能略小就会误报 MISSING。

### Step 2 — Bench 6×5 accept_length matrix（gpuh2002，~2.5h）

**所有**训练 job 都 COMPLETED 后：

```bash
sbatch experiments/draft-demo2/bench_matrix.sh
```

产出 `experiments/draft-demo2/results/matrix/train_<row>_results_<ts>.jsonl`（6 个文件）。

### Step 3 — 离线 α_k 测量（~2-3h）

bench 完成后：

```bash
sbatch experiments/draft-demo2/eval_alpha.sh
```

产出 `experiments/draft-demo2/results/alpha_k/<train>__<eval>.json`（30 个文件）。

### Step 4 — 分析 & 出图（登录节点，5 分钟）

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

出 `matrix.png / matrix.csv / diag_vs_offdiag.png / asymmetry.png / alpha_k_{uncond,cond}.png / alpha_k_sanity.csv / bootstrap_ci.png`。

### Step 5 — α_k sanity（**Step 3 完成后，把这一个输出贴给我**）

只看 chat→chat 一个 cell，和同一个 cell 的 bench accept_length 对比：

```bash
python - <<'PY'
import json, glob
alpha = json.load(open("experiments/draft-demo2/results/alpha_k/chat__chat.json"))
bench = json.load(open(sorted(
    glob.glob("experiments/draft-demo2/results/matrix/train_chat_results_*.jsonl"))[-1]))
theo  = alpha["theoretical_accept_length"]
bench_al = bench["onlinesd"][0]["metrics"][0]["accept_length"]  # 0=chat
print(f"uncond α_k : {alpha['alpha_k_uncond']}")
print(f"cond α_k   : {alpha['alpha_k_cond']}")
print(f"theoretical AL (from cond α_k): {theo:.3f}")
print(f"bench AL (sglang):              {bench_al:.3f}")
print(f"relative diff : {100*(theo-bench_al)/bench_al:+.2f}%")
PY
```

**读这三行**：
- `cond α_k[0] == uncond α_k[0]` → 定义上必等，不等说明 α_k 脚本 bug（贴给我）。
- `cond α_k[k]` 单调递减 ✓。
- `relative diff` 若 > 10% 说明 sdpa↔flex_attention 分歧过大（贴给我，换 backend 重跑）。

---

## 14. 跑之前不需要再验证什么

demo1 已经证明：conda env / Qwen3-4B 下载 / tokenizer / chat template / sglang / trainer / 8-GPU 调度。**demo2 只改了数据源和新增 α_k 脚本**，所以训练前验证就是 §13 的 `preflight.sh`（10 秒，纯数据检查）。GPU 占用满的时候不用做任何 GPU 验证 —— 训练排队时先让数据就绪即可。

GPU 类的验证（α_k 是否对）放到 **Step 3 完成后** 的 Step 5 —— 那时候 ckpt 已经在，跑 sanity 只需一张 GPU 几分钟。

---

## 15. 已知偏差 / 解读时 caveat

| 项 | 结论 |
|---|---|
| Per-run 独立 vocab_mapping | matrix 非对角线会因 specialist 自己的 d2t/t2d 不覆盖跨 domain token 而偏低。当前设计贴合"真实部署"，严格的 distribution shift 分析需共享 mapping（follow-up） |
| α_k cond vs sglang bench 5-10% 差 | sdpa（α_k 脚本用）vs flex_attention（训练默认）的 mask 路径差异，非 bug |
| commonsense MCQ | 答案极短，accept_length 天花板低，per-column normalize |
| finance 单源 | 对角线优势可能虚高（过拟合 Finance Alpaca 风格），解读时标注 |
| Math 分布 | demo2 math (Math Dataset 68% + DeepScaleR 27% + GSM8K 5%) ≠ demo1 MATH-500/GSM8K bench |
| 单 seed | bootstrap CI 抵消；扩到 3 seed 需额外 12×2.3h ≈ 28h |
| 实际 step 数 | build_eagle3_dataset 会 drop > max_length=4096 / schema 不符的样本，导致实际 steps/epoch 略小于 3125（如 chat=3124）。不影响结果，`find_final_ckpt` 自动适配 |
| 节点写死 | `train.sh` → gpuh2001，`bench_matrix.sh` / `eval_alpha.sh` → gpuh2002。想改用 `sbatch -w <node>` 覆盖，或编辑脚本 `#SBATCH --nodelist=` 行 |

---

## 16. 重大事故 & 修复记录（2026-04-19/20）

### 16.1 根因：onlinesd/aurora 训练数据**没有 assistant turn**

- **症状**：第一轮 6 run 训练 6 epoch 下来 tqdm 全程 `loss=0.00 acc=0.00`；bench 30 cells 全部 accept_length ≈ **1.002**（等同 baseline，draft 完全没在 accept）。
- **定位**：`grep -E "acc=" train_*.log` 显示 loss 从 epoch 0 开始就是 0；核查 `cache/dataset/onlinesd_*_50k.jsonl` 发现**所有 6 域每行 conversations 只有 `role=user`**。进一步用 HF `load_dataset("togethercomputer/aurora", data_files="math/train/gsm8k_train.jsonl")` 验证：**原数据集所有 train split 子源**（GSM8K、MBPP 等本来应有 solution 的）**都被作者系统性剥离了 assistant response**。aurora / zelc/onlinesd 是同一数据集，设计目标是 **online speculative decoding**（run time 在线生成 response），故 merged/ 和 sub-source 全是 prompt-only。
- **SpecForge 训练链 `qwen` chat template**（`specforge/data/template.py:113` + `parse.py:143-148, 234-268`）：`assistant_pattern = <|im_start|>assistant\n(...)<|im_end|>\n`，**只有 assistant span 内 `loss_mask=1`**；conversations 无 assistant → apply_chat_template 不输出 `<|im_start|>assistant` → 正则零匹配 → loss_mask 全 0 → loss=0 / 无梯度。

### 16.2 修复：Qwen3-4B 离线预生成 assistant response

新增两个脚本（已在 `experiments/draft-demo2/` 下）：

- **`generate_responses.py`**：单 GPU 工人，sglang offline Engine，读 prompt jsonl，greedy decode，写 user+assistant jsonl。Resume-safe（跳过 already-written ids）。
- **`generate_responses.sh`**：sbatch driver (`gpuh2002 × 8 GPU`)。mode 参数 `smoke`（6×5K，max_new=512）或 `full`（6×50K，max_new=1024）。每个 domain 串行，domain 内 8 shard 并行。

实测 sglang 聚合吞吐 ~80K tok/s，**6×50K / ~500 token avg = 150M token 约 56 分钟跑完**。

### 16.3 Smoke 验证通过

`experiments/draft-demo2/train_smoke.sh`（`gpuh2002 × 8 GPU，3 epoch × 5K）6 runs 串行 ~2h`：

| domain | final `acc` (3-epoch smoke) |
|---|---|
| chat | 0.47 |
| code | 0.61 |
| commonsense | 0.52 |
| finance | 0.48 |
| math | 0.72 |
| mixed | 0.65 |

所有 >0.3 阈值（之前全 0.00）→ pipeline 修好。

### 16.4 Full 重训 + bench 重跑

- `train.sh` 已改 **优先读 `_with_resp.jsonl`** fallback 到老 jsonl；训练 6 runs 全部 COMPLETED，ckpt 都在 `experiments/draft-demo2/checkpoints/<d>/epoch_*_step_*/`。
- 新增 **`bench_all_ckpts.sh`**：bench 每个 (domain, epoch) × 5 eval，共 **6×6×5 = 180 cells**，结果写 `results/matrix-all/`，跟原 30-cell `results/matrix/` 分开不冲突。断点续跑。8 GPU 波次 ~3-3.5h 总时长。
- `bench_matrix.sh` / `eval_alpha.sh` 新增 `HF_HUB_OFFLINE=1 + HF_DATASETS_OFFLINE=1 + TRANSFORMERS_OFFLINE=1`：gpuh2002 计算节点**无外网 DNS**，否则 HF 会每次模型加载都 retry `hf-mirror.com` 5×（~30s × 多个文件 × 6 domain，能卡死 bench 数小时）。
- bench 实测 `accept_len ~2.0-2.6`，healthy。

### 16.5 全流程耗时实测（参考后续类似实验）

| 阶段 | 计划估 | 实测 | 备注 |
|---|---|---|---|
| 数据准备（HF 下载+子采样） | 10 min | ~5 min | 50K × 6 + eval split |
| Smoke 响应生成（6 × 5K） | 45 min | ~10 min | sglang 8 GPU aggregate 80K tok/s |
| Smoke 训练（6 × 3 epoch × 5K） | — | ~2h 串行 | 每 run ~20 min, 验收 acc>0.3 |
| Full 响应生成（6 × 50K） | ~6h（保守） | ~56 min | 同上吞吐 |
| Full 训练（6 × 6 epoch × 50K, 单节点） | 14h | ~12.5h | loss 0 那批跑了 2:06-2:09 × 6 |
| Bench 30-cell matrix | 2.5h | ~1.5h | 6 GPU 并行 |
| Bench 180-cell all-ckpts | 4h | ~3-3.5h | 8 GPU 5 波 |
| Offline α_k 30 cells | 3h | 待测 | single-GPU HF backend |

### 16.6 产出目录最终布局

```
experiments/draft-demo2/
├── EXPERIMENT_PLAN.md          # 本文件
├── prepare_data.py             # HF → jsonl 子采样
├── generate_responses.py       # 单 GPU worker
├── generate_responses.sh       # 8 GPU driver (smoke/full)
├── train_smoke.sh              # 冒烟训练（3 epoch × 5K）
├── train.sh                    # 全量训练（优先 _with_resp.jsonl）
├── preflight.sh                # 训练前数据 / benchmarker 检查
├── bench_matrix.sh             # 6×5 = 30 cell，只 final ckpt
├── bench_all_ckpts.sh          # 6×6×5 = 180 cell，所有 ckpt
├── eval_alpha.sh               # 30 cell offline α_k
├── analysis/
│   ├── eval_per_token_accept.py    # 单 cell α_k 计算
│   ├── build_matrix.py             # accept_length 6×5 热力图
│   ├── diag_vs_offdiag.py          # specialist 对角线 vs 非对角线
│   └── alpha_k_analysis.py         # α_k 衰减曲线 + sanity CSV
├── checkpoints/<domain>/epoch_*_step_*/    # 6 domain × 6 epoch ckpt
├── checkpoints.broken-promptonly/          # ⚠️ 第一次失败产物（loss=0）
├── results.broken-promptonly/              # ⚠️ 第一次失败 bench（~1.002）
├── results/
│   ├── matrix/                      # 30 cell final ckpt bench 结果
│   ├── matrix-all/                  # 180 cell all-ckpt bench 结果
│   └── alpha_k/                     # 30 cell α_k json
├── figures/                         # 分析出图
└── logs/                            # SLURM + per-job logs
```

### 16.7 教训（future experiment checklist）

1. **训练启动 30 min 后必看 `train/acc` 非零**（loss=0 = 数据没 assistant）。
2. **用任何 HF 数据集前**，先 `load_dataset(...)` 看第一行 `conversations` 字段，**亲眼确认** user+assistant 对都在。不要只看 README。
3. **compute 节点无外网** 要显式设 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 三件套，不然 `hf-mirror.com` DNS fail 会 retry 吞时间。
4. **sbatch 脚本写新 job 占坑** 再 scancel 旧 job，避免节点被别人抢占。
5. 预留 **preflight 脚本**，10 秒纯数据检查（无 GPU），快速过筛掉 N 太少、jsonl schema、benchmarker 注册问题。

---

## 17. Codex Code Review Prompt（复制给 codex）

```
你正在 review SpecForge demo2 实验的代码实现。仓库 /data/home/chuyi2024/rw/speculative-decoding/SpecForge
分支 claude/create-experiment-script-rJK3w (或 main 合并后)。

## 实验背景
- EAGLE3 draft model 训练 + 评估，用 Qwen3-4B 作 target（36 层 thinking model）。
- 数据：togethercomputer/aurora 镜像 zelc/onlinesd，5 个 domain + 1 mixed = 6 training runs，每个 50K 样本。
- ⚠️ **重要**：原数据集只有 user prompt，已用 Qwen3-4B 离线 greedy 预生成 assistant response，训练数据在
  `cache/dataset/onlinesd_<d>_50k_with_resp.jsonl`。
- 交付：6×5 accept_length matrix + 30 cell offline α_k（per-token accept rate）。

## 重点 review 以下文件（按优先级）

1. **`experiments/draft-demo2/analysis/eval_per_token_accept.py`**（最重要）
   - 离线 α_k 测量脚本，替代 demo1 的错误 `train/acc_k` 指标
   - 必须验证：`_run_chain` 函数语义是否跟 `specforge/core/eagle3.py:132-272` 的训练 TTT loop 完全一致
     - Step A: `project_hidden_states(aux_3h)` 只调用一次（参考训练 line 171）
     - Step B: 每步 `draft.backbone(input_embeds, hidden, cache_hidden, ...)` 调用 midlayer 不再过 fc
     - Step C: `cache_hidden = [[], []]` 在步间累积（参考训练 line 211）
     - Step D: teacher-forced 路径 (uncond α_k) 跟 free-run 路径 (cond α_k) 在 step 0 必须**完全一致**
   - 检查 `attention_mask_4d` 对 q_len=1 的单 token 前向是否正确（q_len>1 的训练路径 `prepare_decoder_attention_mask`
     返回因果 mask，我们这里 q_len=1 走的分支需独立验证）
   - 检查 `position_ids` 在链步间是否正确：训练里实际是 `position_ids + len(cache_hidden[0])`
     在 attention 层内部处理（参考 `specforge/modeling/draft/llama3_eagle.py:682-698`），
     我在 `_run_chain` 里 position_ids 固定传 0 是否 OK？还是应该显式递增？

2. **`experiments/draft-demo2/generate_responses.py`**
   - sglang offline Engine 调 `engine.generate(prompts, sampling)` 是否正确使用 API
   - sampling_params 里 `temperature=0` + `max_new_tokens=1024` 是否达到 greedy decoding
   - resume 逻辑 `already_done_ids` 用 id 集合去重是否会漏

3. **`experiments/draft-demo2/bench_all_ckpts.sh`**
   - wave 调度 (port 31000-31007) 是否会在波间残留 sglang 进程
   - skip 逻辑 `ls ${RESULTS_DIR}/${NAME}_results_*.jsonl` 的 glob 是否跟 bench_eagle3.py
     写的文件名 `{name}_results_{timestamp}.jsonl` 匹配

4. **`benchmarks/benchmarker/onlinesd.py`**（新增的 benchmarker）
   - `load_data()` 从本地 jsonl 读取、只取第一个 user turn 作 question
   - `get_max_new_tokens() = 512` 对 math/code 长推理够不够？（generate_responses 用的是 1024）

5. **`experiments/draft-demo2/train.sh`**
   - 优先读 `_with_resp.jsonl` fallback 到老 `_50k.jsonl` 的逻辑
   - FSDP + 8 GPU 配置无需动

## 已知 caveat（不是 bug，review 时不用修）
- Per-run vocab_mapping（d2t/t2d）从该 run 自己的训练数据生成 → 跨 domain eval 可能低估
- sdpa (α_k) vs flex_attention (训练默认) 会有 5-10% AL 差
- commonsense 答案短，accept_length 上限低
- Qwen3-4B 输出 `<think>...</think>`，draft 学的也是 thinking 格式

## 不需要 review（已验证无 bug）
- `experiments/draft-demo2/prepare_data.py`（数据下载+子采样，已有 unit-check）
- `experiments/draft-demo2/preflight.sh`（纯数据检查）
- `specforge/**`（demo1 已证明 trainer 正常工作）
- `benchmarks/bench_eagle3.py`（demo1 同款）

## 重点关注
① 有没有导致 α_k cond vs bench AL 差 >10% 的实现 bug；② 有没有脚本健壮性问题（路径假设、环境依赖、断点续跑）；③ 与其它 demo（draft-demo1）风格一致性。

请给出按严重程度排序的问题清单 + 每个问题的具体行号 + 建议修改方向。
```

---


## 18. Codex Review 响应（2026-04-20 夜）

Codex 提了 5 条，我核查后结论：**没有影响当前运行中实验正确性的问题**，全部可推迟。

| # | Codex 意见 | 复核结论 | 处理 |
|---|---|---|---|
| 1 | `position_ids=[[0]]` 和训练不等价 | **改判低**：训练 RoPE 覆盖 `[0..seq_len+K]`，推理用 `[0..K-1]` 是 in-distribution 子集；`LlamaForCausalLMEagle3.forward` 自己 q_len=1 也写 `position_ids=arange(0,1)` | 不改 |
| 2 | α_k 用 HF backend，bench 用 sglang，跨 backend 比较含噪 | **改判中**：Qwen3-4B greedy 两端一致性通常 >95%；靠 sanity 差 <10% 验证，超了再调查 | §15 记为 caveat，sanity 后回头看 |
| 3 | `generate_responses.py` 断点续跑 `id=None` 会误判 | 真 bug 但 onlinesd 所有行有 id，当前数据**触发不了** | 未来修 |
| 4 | 跨脚本 prompt fallback 不一致 | 真 bug 但 onlinesd 每行都是 `[user, assistant]`，fallback **触发不了** | 未来修 |
| 5 | `bench_all_ckpts.sh` `set -e` + `rc=$?` 分支拿不到 | 真问题但失败 cell 才触发；会静默丢 cell 不会整体挂 | 跑完核对 `ls matrix-all/ | wc -l == 36`；未来修 |

**当前运行（73603 bench_all_ckpts + 73604 α_k）不停不改**。醒来按既定流程出图 + sanity。

如果 sanity 的 |rel diff| > 10% → 回头调查 issue 1/2。

---

## 19. 2026-04-21 再整理：state-of-the-art + 双节点并行

### 19.1 当前代码状态快照（commits f55966d → HEAD）

| 部分 | 状态 | 文件 |
|---|---|---|
| 主 6×5 matrix | ✅ 已出图 | `results/matrix/`, `figures/matrix.png` |
| 收敛曲线 (180 cells) | ✅ 已出图 | `results/matrix-all/`, `figures/convergence_curves.png` |
| 对角/非对角 + asymmetry | ✅ 已出图 | `figures/diag_vs_offdiag.png` / `asymmetry.png` |
| **α_k uncond**（trainer 口径） | ✅ 已修 | `alpha_k_uncond` in 30 cells |
| **α_k cond_tf** (teacher-forced 上界) | ✅ 新增 | `alpha_k_cond_tf` |
| **α_k cond_fr_parallel**（seq-parallel 代理） | ⚠️ surrogate（非严格 inference 链）| `alpha_k_cond_fr_parallel` |
| **α_k cond_fr_chain**（严格单 anchor 链，批维并行）| 🚧 未实现 | follow-up |

### 19.2 α_k 指标口径（最终版）

经过三轮 codex review，α_k 脚本现输出三个并列指标：

| 字段 | 语义 | 可信度 | 跟什么比 |
|---|---|---|---|
| `alpha_k_uncond` | 每步独立 top-1 match，分母 `loss_mask.sum()`（trainer acc_k 口径） | **可信** | demo1 `train/acc_i`（修复该错位） |
| `alpha_k_cond_tf` | 累积仍在 teacher-forced 轨道上正确的条件概率 | **可信** | 上界 reference |
| `alpha_k_cond_fr_parallel` | seq-parallel 伪 free-run：pred+d2t 回灌，但跨位置共享 attention → 错误会跨 token 污染 | ⚠️ **surrogate** | bench AL 做松 sanity，允许 > 10% 差 |

`alpha_k_cond` 兼容 alias → `cond_fr_parallel`；`theoretical_accept_length` 用 `cond_fr_parallel` 算。
**bench accept_length 仍是 real-AL 的 ground truth**。

### 19.3 Codex P1 真正的严格 cond_fr 方案（已知但 deferred）

问题：seq-parallel forward 里，某位置错误 pred 通过 self-attention 影响其他位置的 hidden，不同于 sglang 的单 anchor 独立 rollout。

严格修法（follow-up）：批维并行单 anchor — 每个 anchor `p` 作独立 batch element，`q_len=1`，各自的 `cache_hidden=[[],[]]`，K 步链。成本：32-64 anchor × prompt × K 步 × single-token q forward = 慢 10-20×。当前**不做**，因：
1. uncond α_k（trainer 口径）已修好，直接解决 demo1 主诉求
2. bench AL 是真实 AL 的 ground truth，cond_fr_* 仅辅助
3. `cond_fr_parallel` 为"保守上界"有价值，sanity 不超 15% 就 OK

### 19.4 双节点并行执行 runbook（2026-04-21）

**节点状态**：gpuh2001 / gpuh2002 两卡各 8 GPU 全空，其他用户占 120 CPU + 953G RAM。
**我们的 SBATCH 分配**：全部脚本改为 72 CPU / 1000G（跟其他 job 共存 OK）。

#### 情形 A — 保守：只跑 α_k（把 P0/P1/P4 修正后的新 α_k 数字拿到）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# 清旧 α_k 产物（老分母偏差 + 老 cond 是 teacher-forced 都不可用）
rm -f experiments/draft-demo2/results/alpha_k/*.json

# 归档已删用不着的
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly
# 老 α_k 是错的 log
rm -f experiments/draft-demo2/logs/alpha_*.log

sbatch experiments/draft-demo2/eval_alpha.sh   # gpuh2002，~2.7h
squeue -u $USER
```

#### 情形 B — 激进：双节点并行，同时跑 repro-train（gpuh2001）+ 新 α_k（gpuh2002）

目的：对照现有 ckpt，验证训练的 reproducibility（seed=42 下应完全一致）。

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# --- 归档旧产物 ---
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly
rm -f experiments/draft-demo2/results/alpha_k/*.json
rm -f experiments/draft-demo2/logs/alpha_*.log

# --- 把当前 ckpts 先归档为 v1（防丢）---
mv experiments/draft-demo2/checkpoints experiments/draft-demo2/checkpoints.v1
mkdir -p experiments/draft-demo2/checkpoints

# --- 节点 A: gpuh2001 跑全量 repro-train 6 domain 串行（每 ~2.3h）---
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d   # train.sh 里写死 gpuh2001
done

# --- 节点 B: gpuh2002 跑新 α_k（对 checkpoints.v1 的 final ckpt）---
# eval_alpha.sh 默认取 checkpoints/ 下的 final ckpt，我们临时改指到 v1
# 小修 eval_alpha.sh 里 CKPT_ROOT 或用环境变量覆盖：
CKPT_ROOT=./experiments/draft-demo2/checkpoints.v1 \
sbatch experiments/draft-demo2/eval_alpha.sh
# （eval_alpha.sh 已从 env 读 CKPT_ROOT 的话直接覆盖；否则先 symlink：
#  ln -sfn checkpoints.v1 experiments/draft-demo2/checkpoints_eval ）

squeue -u $USER
# 预期：6 个 train jobs 串排 gpuh2001，1 个 α_k jobs 跑 gpuh2002
```

**建议先走情形 A** —— 训练已充分验证过，reproducibility 不是交付必需。拿到新 α_k 数字后看是否超 10% 差异，再决定要不要查别的。

### 19.5 α_k 跑完后的出图 + sanity（命令）

```bash
ls experiments/draft-demo2/results/alpha_k/*.json | wc -l   # 应 = 30

python experiments/draft-demo2/analysis/alpha_k_analysis.py \
    experiments/draft-demo2/results/alpha_k \
    --bench-dir experiments/draft-demo2/results/matrix \
    --out-dir experiments/draft-demo2/figures

# 三列 α_k sanity
python - <<'PY'
import json, glob
a = json.load(open("experiments/draft-demo2/results/alpha_k/chat__chat.json"))
b = json.load(open(sorted(glob.glob(
    "experiments/draft-demo2/results/matrix/train_chat_results_*.jsonl"))[-1]))
bench_al = b["onlinesd"][0]["metrics"][0]["accept_length"]

def fmt(xs):
    return [f'{x:.3f}' if x is not None else 'n/a' for x in xs]

print(f"uncond              α_k : {fmt(a['alpha_k_uncond'])}")
print(f"cond_tf             α_k : {fmt(a['alpha_k_cond_tf'])}")
print(f"cond_fr_parallel    α_k : {fmt(a['alpha_k_cond_fr_parallel'])}")
print(f"theoretical AL (tf)       = {a['theoretical_accept_length_tf']:.3f}")
print(f"theoretical AL (fr_parallel) = {a['theoretical_accept_length_fr_parallel']:.3f}")
print(f"bench AL (sglang)            = {bench_al:.3f}")
print(f"rel diff fr_parallel vs bench = "
      f"{100*(a['theoretical_accept_length_fr_parallel']-bench_al)/bench_al:+.2f}%")
PY
```

判断（贴给 Claude）：
- `cond_tf > cond_fr_parallel` 单调（TF 是上界）
- `rel diff fr_parallel vs bench` 若 < 15% → 整体健康（parallel surrogate 偏乐观，预期 0~+15%）
- 若 rel diff > 15% 或 cond_tf < cond_fr → 脚本 bug（贴给我）

### 19.6 已完成 follow-up / 未完成 follow-up 清单

| # | 项 | 状态 | 触发条件 / 说明 |
|---|---|---|---|
| F1 | cond_fr_chain（严格批维单 anchor） | **未做** | sanity fr_parallel vs bench > 15% 时启动；code path 要用 bsz=N anchor + q_len=1 + 独立 cache_hidden 链 |
| F2 | `generate_responses.py` id=None 去重保护 | ✅ **已做**（commit §20） | 只把非空 str id 放入 done；当前 onlinesd 不触发，保险 |
| F3 | `generate_responses.py` prompt fallback 对齐 onlinesd benchmarker | ✅ **已做**（commit §20） | 抽成 `_extract_user_prompt` helper：user → first non-system |
| F4 | `bench_all_ckpts.sh` `set -e` + `rc=$?` 兼容 | ✅ **已做**（commit §20） | 改 `if python ... then ... else ...`，失败 cell 写 `logs/bench_all_ckpts_failures.log` |
| F5 | 共享 vocab_mapping（mixed 预算 d2t 给所有 run） | ✅ **已做 helper**（commit §20） | 新 `prepare_shared_vocab_mapping.py`；要用得**retrain 一次**，运行成本 ~14h |
| F6 | 多 seed（3 seed） | 未做 | 补方差区间；12 个额外 run × 2.3h = ~28h |

如果 `matrix-all/` 文件数 < 36 → F4 前是静默丢，F4 后看 `logs/bench_all_ckpts_failures.log`。

---

## 20. 2026-04-21 下午：comprehensive cleanup + F2-F5 落地 + 双节点部署

### 20.1 本轮代码改动概要

| 文件 | 改动 | 对应 codex |
|---|---|---|
| `README.md` (新) | 快速入门 + 目录结构 + debug 流程 | 组织可读性 |
| `generate_responses.py` | F2: `already_done_ids` 只收非空 str；F3: 抽 `_extract_user_prompt` helper 跟 benchmarker 对齐 | codex review #3 #4 |
| `bench_all_ckpts.sh` | F4: `if python ... ; then ... else ... fi` + 失败 cell 汇总 `bench_all_ckpts_failures.log` | codex review #5 |
| `prepare_shared_vocab_mapping.py` (新) | F5: 预生成共享 d2t/t2d 并复制到 6 个 run 的 `{cache_key}.pt` 路径 | plan §11.6 caveat |
| 所有 `.sh` SBATCH | 资源统一 `72 CPU / 1000G`（适配 gpuh2001/2002 被 jhli 共占的 120 核场景） | 资源分配 |
| `eval_per_token_accept.py` | 上轮已改：`alpha_k_cond_fr` → `alpha_k_cond_fr_parallel`（surrogate 命名）+ docstring 诚实化 | codex P1（新一轮） |

### 20.2 F5 用法（可选启用，要重训）

```bash
# 前置：已跑完 prepare_data.py + generate_responses.sh full
#       即 cache/dataset/onlinesd_*_50k_with_resp.jsonl 齐全

# 1. 登录节点（或 gpuh2001 CPU 都行，不占 GPU），~15-30 min
python experiments/draft-demo2/prepare_shared_vocab_mapping.py \
    --target-model Qwen/Qwen3-4B \
    --draft-config ./configs/qwen3-4b-eagle3.json

# 验证 6 个 cache_key 路径下的 mapping 都指向同一个 .pt（或互为 copy）
ls -lh cache/vocab_mapping/

# 2. 重训 6 个 run（SpecForge 的 generate_vocab_mapping_file 看到已存在 .pt 就复用）
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done
```

效果：所有 specialist 共享 mixed 数据生成的 top-32000 target token。跨 domain eval 不再被"specialist vocab 不覆盖"人为压低，distribution-shift 信号更纯净。

**代价**：retrain 6 × 2.3h = ~14h（gpuh2001 串行）。是否启用看你是否需要更严谨的 distribution-shift 比较（plan §11.6）。

### 20.3 双节点并行部署（2026-04-21 建议）

**用户当前硬件**：gpuh2001 / gpuh2002 两节点各 8 GPU 全空，其他 user 占 120 CPU + 953G RAM。我们的脚本全改 72 CPU / 1000G，可共存。

#### 情形 A — 保守（~2.7h）：**只拿新 α_k 数字，立即验收**

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# 清理
rm -f experiments/draft-demo2/results/alpha_k/*.json
rm -f experiments/draft-demo2/logs/alpha_*.log
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly

# 新 α_k（P0/P1/P4 + 3 列指标）
sbatch experiments/draft-demo2/eval_alpha.sh   # gpuh2002
squeue -u $USER
```

#### 情形 B — 激进（~20h）：**双节点并行，拿 F5 后"纯净" distribution-shift matrix**

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# 清理 + 归档当前 per-run ckpts 为 v1（防丢）
rm -f experiments/draft-demo2/results/alpha_k/*.json
rm -f experiments/draft-demo2/logs/alpha_*.log
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly
mv experiments/draft-demo2/checkpoints experiments/draft-demo2/checkpoints.v1
mv experiments/draft-demo2/results     experiments/draft-demo2/results.v1
mkdir -p experiments/draft-demo2/{checkpoints,results/matrix,results/matrix-all,results/alpha_k}

# --- gpuh2001: F5 prep + retrain 6 domains with shared vocab_mapping ---
# F5 prep 纯 CPU，在登录节点跑即可
python experiments/draft-demo2/prepare_shared_vocab_mapping.py   # ~20 min
# 6 个 train jobs 串排 gpuh2001（每 ~2.3h，总 ~14h）
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done

# --- gpuh2002: 新 α_k 跑在 v1 ckpts 上（验证 α_k 本身 + 作对照 baseline） ---
# eval_alpha.sh 默认从 experiments/draft-demo2/checkpoints/ 取，先软链到 v1
rm -rf experiments/draft-demo2/checkpoints   # 空的那个
ln -sfn checkpoints.v1 experiments/draft-demo2/checkpoints
sbatch experiments/draft-demo2/eval_alpha.sh    # gpuh2002，~2.7h

# 等 α_k 完（~2.7h）：
# - 拿到 v1 ckpt 的 α_k（三列指标）
# 删软链，为新 ckpt 让路：
rm experiments/draft-demo2/checkpoints
mkdir experiments/draft-demo2/checkpoints

squeue -u $USER    # 此时 gpuh2001 还在训练 6 domain（剩 ~10h），gpuh2002 空闲

# 等 gpuh2001 全部完成（6 train jobs）：
for d in chat code commonsense finance math mixed; do
    last=$(ls -d experiments/draft-demo2/checkpoints/$d/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
    [[ -f "$last/config.json" ]] && echo "$d OK" || echo "$d MISSING"
done

# --- gpuh2002: 新 ckpt 上跑 bench_all_ckpts + α_k ---
sbatch experiments/draft-demo2/bench_all_ckpts.sh          # ~3.5h
# bench 完后
sbatch experiments/draft-demo2/eval_alpha.sh               # ~2.7h，这次 eval_alpha 路径会指向新训的
```

### 20.4 用户必跑命令（**情形 B 双节点并行**的完整精简版）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# 归档
rm -f experiments/draft-demo2/results/alpha_k/*.json
rm -f experiments/draft-demo2/logs/alpha_*.log
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly

# F5 预生成共享 vocab_mapping（~20 min，登录节点 CPU 跑即可）
python experiments/draft-demo2/prepare_shared_vocab_mapping.py

# gpuh2001: retrain 6 domain（串行 ~14h）
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done

# gpuh2002: α_k on 当前 v1 ckpts（~2.7h）— 先把当前 checkpoints/ 软链到 v1
mv experiments/draft-demo2/checkpoints experiments/draft-demo2/checkpoints.v1 2>/dev/null || true
ln -sfn checkpoints.v1 experiments/draft-demo2/checkpoints
sbatch experiments/draft-demo2/eval_alpha.sh

# 监控
squeue -u $USER
```

等 α_k 完（~2.7h 后）把 v1 α_k 结果归档另存，再把软链切回真 `checkpoints/` 目录等 gpuh2001 训完后重 bench + 重 α_k。

### 20.5 验收 checklist（跑完后 Claude 要看的）

1. `ls experiments/draft-demo2/results/alpha_k/*.json | wc -l == 30`
2. chat→chat cell `uncond α_0` 0.5-0.75、`cond_tf ≥ cond_fr_parallel` 单调、`rel diff fr_parallel vs bench < 15%`
3. 6×5 matrix / convergence / asymmetry 图重建无误（和 v1 相比大方向相同，若启用 F5 则非对角应更高）
4. F4 汇总：`cat logs/bench_all_ckpts_failures.log` 空文件
5. `git status --short` 只有 logs/ 下的临时新文件，无代码脏修改

---

## 21. 2026-04-21 下午第 3 轮：codex 最终补刀 + 自动化依赖链 runbook

Codex 又给了 5 条小坑，都补了：

| # | 坑 | 修法 | commit |
|---|---|---|---|
| a | README 的 "候选 follow-up" 表跟前文 "已做" 自相矛盾 | 把 F2/F3/F4/F5 改成 ✅ 已做状态表，v1/v2 语义写清楚 | §21 |
| b | `bench_all_ckpts.sh` 只 append 不 truncate `bench_all_ckpts_failures.log`，历史失败会混进本次统计 | 脚本开头 `: > logs/bench_all_ckpts_failures.log`；结尾打印 `expected/done/failed` 三元 | §21 |
| c | `generate_responses.py` 只接受非空 str id，遇到 int id 断点续跑失效 | 改成任何非空 scalar → `str(rid).strip()`，兼容 int | §21 |
| d | F5 retrain 前旧 `cache/processed_dataset/*.pkl` + `cache/vocab_mapping/*.pt` 可能被复用，新 mapping 生效不了 | §21.2 runbook 里显式清理 cache（只清 demo2 相关 key） | §21 |
| e | 双节点手工切 symlink 有夜间操作风险 | §21.2 用 `sbatch --dependency=afterok:<jobid>` 把 prep → train → bench → α_k 串起来，一次发完自动流转 | §21 |

### 21.1 产物命名最终约定：**v1 vs v2**

| 命名 | 含义 | 路径 |
|---|---|---|
| **v1** | realistic pipeline: per-run vocab_mapping，specialist 自带自己 top-32000 target token | `checkpoints/` + `results/matrix/` + `results/alpha_k/` + `figures/*.png` |
| **v2** | controlled: 所有 run 共享 mixed-data 生成的 vocab_mapping（F5） | `checkpoints_v2/` + `results_v2/{matrix,matrix-all,alpha_k}/` + `figures_v2/` |

v1 作**主**结果（publishable，证实 distribution shift 存在）；v2 作**去混杂对照**（证实非对角偏低不是因 specialist vocab 不覆盖造成）。两版**独立命名，独立目录**，不可直接并表（vocab mapping 不同，数字不同向对齐）。

### 21.2 最终推荐流程（情形 B 激进双节点，full end-to-end，~20h，全自动）

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
git pull

# ─────────────────────────────────────────────────────
# Phase 0: 清理 + 归档 v1（登录节点，~30 秒）
# ─────────────────────────────────────────────────────

# 删掉历史无效产物
rm -rf experiments/draft-demo2/checkpoints.broken-promptonly
rm -rf experiments/draft-demo2/results.broken-promptonly
rm -f  experiments/draft-demo2/logs/alpha_*.log

# 归档当前 v1（已有的可 publish 产物）到 *.v1
[[ -d experiments/draft-demo2/checkpoints ]] && \
    mv experiments/draft-demo2/checkpoints experiments/draft-demo2/checkpoints_v1
[[ -d experiments/draft-demo2/results     ]] && \
    mv experiments/draft-demo2/results     experiments/draft-demo2/results_v1
[[ -d experiments/draft-demo2/figures     ]] && \
    mv experiments/draft-demo2/figures     experiments/draft-demo2/figures_v1

mkdir -p experiments/draft-demo2/{checkpoints_v2,results_v2/{matrix,matrix-all,alpha_k},figures_v2}

# ─────────────────────────────────────────────────────
# Phase 1: F5 清理旧 cache（避免 per-run mapping 被误复用）
# ─────────────────────────────────────────────────────

# 清 demo2 相关的 processed_dataset + vocab_mapping cache
# （cache_key 是 md5，只有 demo2 的 6 个 key 会被重建；其他项目的 key 不受影响）
python - <<'PY'
import hashlib, os, glob
DOMAINS = ["chat", "code", "commonsense", "finance", "math", "mixed"]
def key(p, ml=4096, ct="qwen", t="Qwen/Qwen3-4B"):
    return hashlib.md5(f"{p}-{ml}-{ct}-{t}".encode()).hexdigest()
for d in DOMAINS:
    jsonl = f"./cache/dataset/onlinesd_{d}_50k_with_resp.jsonl"
    k = key(jsonl)
    for p in [f"./cache/processed_dataset/{k}.pkl",
              f"./cache/vocab_mapping/{k}.pt"]:
        if os.path.exists(p):
            os.remove(p)
            print(f"  removed {p}")
PY

# ─────────────────────────────────────────────────────
# Phase 2: F5 预生成共享 vocab_mapping（GPU 节点，~20 min）
# ─────────────────────────────────────────────────────
# 注：specforge 导入链 (yunchang) 强制 torch.cuda.get_device_capability()，
# login 节点跑会报 "Found no NVIDIA driver"。必须用 sbatch 发到 GPU 节点。
# 资源极小：1 GPU（仅 import 触发），72 CPU（并行 tokenize），几百 GB RAM。

PREP_JOB=$(sbatch --parsable experiments/draft-demo2/prepare_shared_vocab_mapping.sh)
echo "prep vocab jobid: $PREP_JOB"
# Phase 3 的 train job 会用 --dependency=afterok:$PREP_JOB 等它完成；
# 不用手动等。想手动验证就：
#   scontrol show job $PREP_JOB  # State=COMPLETED
#   ls -lh cache/vocab_mapping/  # 6 个 cache_key 下 .pt 字节数一致（copy）

# ─────────────────────────────────────────────────────
# Phase 3: gpuh2001 依赖链 — F5 retrain × 6（~14h 串行）
# ─────────────────────────────────────────────────────

# 改 train.sh 的 OUTPUT_DIR 到 checkpoints_v2（临时，通过环境变量覆盖）
# 注：train.sh 里写死了 ./experiments/draft-demo2/checkpoints/${DOMAIN}/。
# 最小侵入：训练后 mv 到 checkpoints_v2。用 sbatch 依赖串起来。
#
# 步骤：
#   (a) 确保 checkpoints/ 目录是空的（F5 新 ckpt 写在这）
#   (b) 6 个 train job 依赖串行（1→2→3→4→5→6），确保不抢 GPU
#   (c) 最后一个训练完后 mv checkpoints → checkpoints_v2

mkdir -p experiments/draft-demo2/checkpoints

# 串行提交 6 个训练：第一个 train 等 PREP_JOB 完，后续各等前一个
prev=$PREP_JOB   # first train depends on vocab-mapping prep
for d in chat code commonsense finance math mixed; do
    jid=$(sbatch --parsable --dependency=afterok:$prev \
          experiments/draft-demo2/train.sh $d)
    echo "submitted train_$d jobid=$jid (dep on $prev)"
    prev=$jid
done
LAST_TRAIN=$prev
echo "last train jobid: $LAST_TRAIN"

# 训完自动 rename → checkpoints_v2，并在 gpuh2002 上 bench + α_k
# 这里用一个小 helper job（CPU 够）来做 mv + submit follow-on
RENAME_JOB=$(sbatch --parsable --dependency=afterok:$LAST_TRAIN \
    --job-name=mv-v2 --partition=h200 --time=00:05:00 \
    --nodes=1 --cpus-per-task=4 --mem=16G \
    --output=experiments/draft-demo2/logs/mv_v2_%j.log \
    --wrap "mv experiments/draft-demo2/checkpoints experiments/draft-demo2/checkpoints_v2 && \
            ln -sfn checkpoints_v2 experiments/draft-demo2/checkpoints && \
            echo 'v2 ckpts renamed at $(date)'")
echo "rename jobid: $RENAME_JOB (after last train)"

# ─────────────────────────────────────────────────────
# Phase 4: gpuh2002 依赖链 — bench_all_ckpts + α_k（~6h）
# 依赖 rename 完成，保证读到 v2 ckpts
# ─────────────────────────────────────────────────────

BENCH_V2=$(sbatch --parsable --dependency=afterok:$RENAME_JOB \
    experiments/draft-demo2/bench_all_ckpts.sh)
echo "v2 bench jobid: $BENCH_V2 (after rename)"

ALPHA_V2=$(sbatch --parsable --dependency=afterok:$BENCH_V2 \
    experiments/draft-demo2/eval_alpha.sh)
echo "v2 alpha jobid: $ALPHA_V2 (after bench)"

# ─────────────────────────────────────────────────────
# Phase 5 (可选): gpuh2002 在训练还没完时先跑 v1 α_k
# ─────────────────────────────────────────────────────
# gpuh2002 在 Phase 4 依赖链触发之前是空闲的（等训练 ~14h）。
# 可以先用它跑 v1 ckpts 的新 α_k（当前 eval_per_token_accept.py 已是 P0/P1/P4
# 修好的版本，给 v1 ckpts 一个干净的 α_k 数字）。

# 切 checkpoints 软链到 v1
[[ -e experiments/draft-demo2/checkpoints ]] && rm experiments/draft-demo2/checkpoints
ln -sfn checkpoints_v1 experiments/draft-demo2/checkpoints

# v1 α_k 结果写到 results_v1/alpha_k/
mkdir -p experiments/draft-demo2/results_v1/alpha_k
# eval_alpha.sh 写死了 ./experiments/draft-demo2/results/alpha_k/
# 临时软链 results → results_v1
[[ -e experiments/draft-demo2/results ]] && rm experiments/draft-demo2/results
ln -sfn results_v1 experiments/draft-demo2/results

ALPHA_V1=$(sbatch --parsable experiments/draft-demo2/eval_alpha.sh)
echo "v1 alpha jobid: $ALPHA_V1 (runs NOW on v1 ckpts)"

# v1 α_k 完后拆链（用另一个 helper job 自动拆）
UNLINK_JOB=$(sbatch --parsable --dependency=afterok:$ALPHA_V1 \
    --job-name=unlink-v1 --partition=h200 --time=00:02:00 \
    --nodes=1 --cpus-per-task=1 --mem=4G \
    --output=experiments/draft-demo2/logs/unlink_v1_%j.log \
    --wrap "rm -f experiments/draft-demo2/checkpoints experiments/draft-demo2/results && \
            echo 'v1 symlinks removed at $(date)'")
echo "unlink jobid: $UNLINK_JOB (after v1 α_k)"

# ─────────────────────────────────────────────────────
# 总览: 看整条依赖链
# ─────────────────────────────────────────────────────
squeue -u $USER --format="%.10i %.20j %.2t %.10M %.16R %.40E"
```

**时序**：
```
gpuh2001: train_chat → train_code → ... → train_mixed (6×2.3h=14h)
                                              ↓
                                              mv ckpts → checkpoints_v2
                                              ↓
gpuh2002:                                     bench_all_ckpts_v2 (~3.5h)
                                              ↓
                                              α_k_v2 (~2.7h)
gpuh2002 (并行):  α_k_v1 (~2.7h) → unlink    
```

`gpuh2002` 前期空闲 → 跑 v1 α_k；跑完等 gpuh2001 训完再做 v2 bench + v2 α_k。

### 21.3 Phase 6 最后出图（等所有 job COMPLETED）

```bash
# ──── v1 图 ────（从 results_v1/ 出）
# results_v1/matrix/ 里需要 final ckpt 的 jsonl；从 matrix-all/ 拷
mkdir -p experiments/draft-demo2/results_v1/matrix
for d in chat code commonsense finance math mixed; do
    last=$(ls experiments/draft-demo2/results_v1/matrix-all/train_${d}_epoch_*_results_*.jsonl 2>/dev/null | sort -V | tail -1)
    [[ -n "$last" ]] && cp "$last" "experiments/draft-demo2/results_v1/matrix/train_${d}_results_final.jsonl"
done

python experiments/draft-demo2/analysis/build_matrix.py \
    experiments/draft-demo2/results_v1/matrix \
    --out experiments/draft-demo2/figures_v1/matrix.png \
    --csv experiments/draft-demo2/figures_v1/matrix.csv
python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
    experiments/draft-demo2/results_v1/matrix \
    --out-dir experiments/draft-demo2/figures_v1
python experiments/draft-demo2/analysis/convergence_curves.py \
    experiments/draft-demo2/results_v1/matrix-all \
    --out-dir experiments/draft-demo2/figures_v1
python experiments/draft-demo2/analysis/alpha_k_analysis.py \
    experiments/draft-demo2/results_v1/alpha_k \
    --bench-dir experiments/draft-demo2/results_v1/matrix \
    --out-dir experiments/draft-demo2/figures_v1

# ──── v2 图 ────（同上但 _v1 → _v2）
mkdir -p experiments/draft-demo2/results_v2/matrix
for d in chat code commonsense finance math mixed; do
    last=$(ls experiments/draft-demo2/results_v2/matrix-all/train_${d}_epoch_*_results_*.jsonl 2>/dev/null | sort -V | tail -1)
    [[ -n "$last" ]] && cp "$last" "experiments/draft-demo2/results_v2/matrix/train_${d}_results_final.jsonl"
done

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

# ──── 对比 sanity ────（两版的 chat→chat）
python - <<'PY'
import json, glob
for ver in ["v1", "v2"]:
    try:
        a = json.load(open(f"experiments/draft-demo2/results_{ver}/alpha_k/chat__chat.json"))
        b = json.load(open(sorted(glob.glob(
            f"experiments/draft-demo2/results_{ver}/matrix/train_chat_results_*.jsonl"))[-1]))
        bench_al = b["onlinesd"][0]["metrics"][0]["accept_length"]
        f = lambda xs: [f'{x:.3f}' if x is not None else 'n/a' for x in xs]
        print(f"=== {ver} ===")
        print(f"  uncond α_k           = {f(a['alpha_k_uncond'])}")
        print(f"  cond_tf α_k          = {f(a['alpha_k_cond_tf'])}")
        print(f"  cond_fr_parallel α_k = {f(a['alpha_k_cond_fr_parallel'])}")
        print(f"  theo AL (fr_parallel) = {a['theoretical_accept_length_fr_parallel']:.3f}")
        print(f"  bench AL              = {bench_al:.3f}")
        print(f"  rel diff              = {100*(a['theoretical_accept_length_fr_parallel']-bench_al)/bench_al:+.2f}%")
    except Exception as e:
        print(f"=== {ver} === skipped ({e})")
PY
```

### 21.4 验收 checklist（每版都要过）

1. `ls results_{v1,v2}/alpha_k/*.json | wc -l == 30` 各 30 个
2. `ls results_{v1,v2}/matrix-all/*.jsonl | wc -l == 36` 各 36 个
3. chat→chat cell：`uncond α_0` 0.5-0.75、`cond_tf ≥ cond_fr_parallel` 单调、`rel diff fr_parallel vs bench < 15%`
4. `cat logs/bench_all_ckpts_failures.log` 空文件
5. `figures_v1/` 和 `figures_v2/` 各有 `matrix.png / diag_vs_offdiag.png / asymmetry.png / convergence_curves.png / alpha_k_*.png / alpha_k_sanity.csv`
6. v1 vs v2 的对角线数字方向一致（主 claim 不翻盘）；v2 非对角普遍 ≥ v1 非对角（F5 消除了 vocab-coverage 惩罚，应该抬升）
