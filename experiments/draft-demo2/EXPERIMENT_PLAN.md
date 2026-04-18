# EAGLE3 Draft Model 实验计划 — draft-demo2

## 实验总览

| 类别 | 项目 | 值 |
|------|------|-----|
| **目标** | 本次核心实验问题 | 在 domain 层面建立 draft model 的 **distribution shift matrix**：训练 domain × 评估 domain 的 accept length 网格 |
| **模型** | Target model | Qwen/Qwen3-4B (36 层, thinking model, ~8GB BF16), **frozen** |
| | Draft model | 1 层 LlamaForCausalLMEagle3 (hidden=2560, heads=32, kv_heads=8) |
| | 架构 | 在线 forward target，提取 layer 1/17/32 hidden states，拼接投影后输入 draft (同 demo1) |
| **数据** | 数据集 | **`zelc/onlinesd`** (Hugging Face Hub)，原生 5 domain 的 train + test/eval |
| | 训练 domain | `chat` / `code` / `commonsense` / `finance` / `math` / `mixed` = **6 个 specialist + 1 个 mixed = 6 runs** |
| | 评估 domain | 5 个 domain 的 test/eval split（纯内部，无外部 benchmark） |
| **训练参数** | GPU | 8 × H200 (gpuh2002, 192 CPU, 1900G mem), batch_size=2/卡, effective global BS = **16** |
| | Epochs | **2** (跨 domain 统一，数据量差异由 "domain 自然大小" 吸收) |
| | Optimizer | AdamW (betas=(0.9, 0.999), eps=1e-8, weight_decay=**0.01**) |
| | Learning rate | **1e-4**, cosine annealing, warmup ratio 0.03 |
| | 训练精度 | BF16 mixed precision (参数 FP32 master copy, 计算 BF16) |
| | Loss | Soft cross-entropy: `-Σ(target_p · log_softmax(draft_logits))` |
| | TTT length | 7 (展开 7 步，loss 按 0.8^i 衰减) |
| | Max sequence length | 4096 |
| | Gradient clipping | 0.5 |
| | Save interval | 最终 checkpoint only（per domain 1 个，共 6 个 ckpt） |
| | 日志 | `--report-to tensorboard`（记录 acc_0~acc_6 per-position，修 demo1 缺陷） |
| **推理参数** | Speculative 配置 | **单配置** `1,3,1,4` (= BS=1, steps=3, topk=1, draft_tokens=4)，控制 bench 规模 |
| **矩阵** | 形状 | 6 行(train domain) × 5 列(eval domain) = **30 个 bench 点** |
| **预计耗时** | 训练 | ~14h (见 §5) |
| | Bench | ~2.5–3h (30 runs × ~5 min) |
| | 合计 | **~17h** |

---

## 1. 实验目标与假设

**核心问题**：demo1 只在 ShareGPT 混合语料上训练一个 draft model，用 MT-Bench/GSM8K/MATH-500 evaluate。无法回答 "domain shift 对 EAGLE3 draft model 的影响有多大"。

**Demo2 目标**：用 onlinesd 的 5 个**原生对齐** domain（chat/code/commonsense/finance/math）训练 5 个 specialist + 1 个 mixed，在每个 domain 的 test/eval split 上测 accept length，产出 6×5 矩阵。

**假设**：
1. **对角线 >> 非对角线**：specialist 在 home domain 的 accept length 显著高于其他 domain
2. **Mixed 行接近各列均值**：mixed run 在各 domain 都有不错 accept length，但不如对应 specialist
3. **domain 间的 transferability 非对称**：例如 code specialist 可能在 math 上也好（都是 reasoning），但 math specialist 在 code 上未必好

若假设 3 被验证，则 draft model 的"通用性"不能假设，domain-specialized draft 有实际部署价值。

---

## 2. 训练数据 — zelc/onlinesd

**数据集**: [`zelc/onlinesd`](https://huggingface.co/datasets/zelc/onlinesd)，统一 conversational 格式 (`{"id", "conversations": [{"role", "content"}...]}`)，与 SpecForge 的 `TextDataset` 兼容。

### 2.1 Per-domain train 数据量（merged/shuffled 文件）

| Domain | Train samples | Size | Source |
|--------|---------------|------|--------|
| `chat` | 100,000 | 14 MB | Chatbot Instructions |
| `code` | 200,764 | 82 MB | CodeSearchNet, MBPP, Tiny-Codes, HumanEval |
| `commonsense` | 101,913 | 24 MB | WinoGrande, Social IQA, PIQA, CommonsenseQA, ARC |
| `finance` | 68,712 | 9 MB | Finance Alpaca |
| `math` | 147,788 | 27 MB | GSM8K, Math Dataset, DeepScaleR |
| `mixed` | 300,000 | ~50 MB | 上述 5 domain 每个 shuffle 采样 60K → concat → shuffle (seed=42) |

### 2.2 Per-domain eval split（矩阵列）

| Domain 列 | Split 名 | Samples | HF 路径（`data_files=`） |
|-----------|---------|---------|-------------------------|
| `chat` | test | 200 | `chat/test/*.jsonl` |
| `code` | test | 364 | `code/test/*.jsonl` |
| `commonsense` | test | 400 | `commonsense/test/*.jsonl` |
| `finance` | eval | 200 | `finance/eval/*.jsonl` |
| `math` | test | 400 | `math/test/*.jsonl` |

> 命名说明：finance 原生把 test-equivalent 集合叫 `eval/`（语义上就是 test，只是命名不同），不是"没有 test"。commonsense 的 `validation/` (800) 语义是 hyperparam 选集，本实验不用。code 的 `eval/` (200) 亦不用（用更大的 test 364）。

### 2.3 加载代码片段

训练：
```python
# 5 个 specialist
load_dataset("zelc/onlinesd",
             data_files=f"merged/merged_{domain}_train_shuffled.jsonl",
             split="train")
# domain ∈ {chat, code, commonsense, finance, math}

# mixed（代码在 data prep 阶段做一次，产出 mixed_train.jsonl 缓存）
from datasets import load_dataset, concatenate_datasets
parts = []
for d in ["chat", "code", "commonsense", "finance", "math"]:
    ds = load_dataset("zelc/onlinesd",
                      data_files=f"merged/merged_{d}_train_shuffled.jsonl",
                      split="train")
    parts.append(ds.shuffle(seed=42).select(range(60000)))
mixed = concatenate_datasets(parts).shuffle(seed=42)
mixed.to_json("cache/dataset/onlinesd_mixed_train.jsonl")
```

评估（6×5 矩阵每一列的加载）：
```python
# chat/code/commonsense/math 直接走 config split
load_dataset("zelc/onlinesd", domain, split="test")

# finance 特殊
load_dataset("zelc/onlinesd", "finance", split="eval")
# 或 data_files="finance/eval/*.jsonl"
```

---

## 3. Demo1 遗留问题与本次处理

| # | Demo1 问题 | Demo2 处理 |
|---|----------|-----------|
| 1 | ShareGPT 120K 是混合语料，无法分 domain | ✅ 改用 onlinesd，5 domain 原生对齐 |
| 2 | `--report-to none` 导致 acc_0~acc_6 没写进 tensorboard，只能从 tqdm log 解析平均 acc | ✅ 所有 run 改 `--report-to tensorboard` |
| 3 | Benchmark 用 MT-Bench/GSM8K/MATH-500，与训练语料无对应关系 | ✅ 改用 onlinesd test/eval split，训练-评估**同域** |
| 4 | 只跑了 1 个 training config，无 domain 层面对照 | ✅ 6 runs (5 specialist + mixed) 形成矩阵 |
| 5 | 9 个 checkpoint × 3 spec config × 3 bench = 81 bench runs，矩阵过密、分析散 | ✅ **final ckpt only × 单 spec config × 5 eval split = 30 runs**，干净 |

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
| 数据集 | ShareGPT 120K 全量 | onlinesd × 6 domain runs | 核心变更——为矩阵实验提供原生 domain |
| Epochs | 6 | **2** | demo2 有 6 runs，总 compute 预算不变；2 epoch 在 100K+ 规模上足以收敛（demo1 实测 epoch 5-6 已过峰） |
| Save interval | 5000 步 (~9 ckpt) | 仅 final | 矩阵实验只关心收敛态 |
| Bench 数量 | 9 ckpt × 3 cfg × 3 bench = 81 | 6 ckpt × 1 cfg × 5 eval = **30** | 聚焦矩阵，去掉 spec-config 扫描 |
| `--report-to` | `none` | `tensorboard` | 修 demo1 acc_0~acc_6 丢失 |

---

## 5. 训练与 bench 时间估算

### 5.1 训练（2 epochs，effective BS 16）

| Run | Samples | Steps (samples × 2 / 16) | Est. time |
|-----|---------|--------------------------|-----------|
| chat | 100K | 12.5K | ~1.5h |
| code | 200.7K | 25.1K | ~3.1h |
| commonsense | 101.9K | 12.7K | ~1.6h |
| finance | 68.7K | 8.6K | ~1.1h |
| math | 147.8K | 18.5K | ~2.3h |
| mixed | 300K | 37.5K | ~4.6h |
| **总计** | 919K | 114.9K | **~14.2h** |

> 吞吐基准：demo1 测 45K 步耗 5.5h → ~8.2K 步/小时。demo2 每 run 推算按此折算。实际会因 domain token 平均长度、tokenizer 速度略有浮动。

### 5.2 Bench

6 ckpt × 5 eval domain × 1 spec config = **30 runs**，每 run ~5 min（sglang 启 target + load draft + 生成几百条 prompt），约 **2.5h**。

### 5.3 合计：~17h，贴近 15h 估算区间

---

## 6. 评估矩阵

|  | eval→ | `chat` | `code` | `commonsense` | `finance` | `math` |
|--|-------|-------|-------|--------------|----------|-------|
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

分析：
- **对角线 vs 非对角线差**：specialist 的 in-domain 优势幅度
- **Mixed 行 vs 对应 specialist 对角线**：`mixed_to_X - specialist_X_diag`，衡量混训的 domain-specific 损失
- **非对角线非对称性**：`M[train=A, eval=B] vs M[train=B, eval=A]`

---

## 7. 评估指标

### 7.1 训练阶段（tensorboard）

| 指标 | 含义 |
|------|------|
| `train/loss` | Soft CE loss |
| `train/acc_0` ~ `train/acc_6` | 逐 position 接受率（7 个 TTT position），本次通过 `--report-to tensorboard` 完整记录 |
| `train/acc` | 7 个 position 的均值（兼容 demo1 的 tqdm 输出） |

### 7.2 Bench 阶段（每 cell）

| 指标 | 公式 |
|------|------|
| Accept length | `output_tokens / spec_verify_ct` |
| Throughput | `output_tokens / latency` |

Baseline (target-only) 不在主矩阵中：若需要 speedup 比，额外跑 1 次 `1,0,0,0` on MT-Bench-like set，不放进矩阵。

---

## 8. 执行步骤

### Step 0: 数据准备（本地一次性）

```bash
python experiments/draft-demo2/prepare_data.py
# 下载 onlinesd，产出 cache/dataset/onlinesd_{chat,code,commonsense,finance,math,mixed}_train.jsonl
# 以及 cache/dataset/onlinesd_{chat,code,commonsense,finance,math}_eval.jsonl
```

### Step 1: 6 个训练 runs（串行提交，可并行若有多节点）

```bash
for d in chat code commonsense finance math mixed; do
  sbatch experiments/draft-demo2/train.sh $d
done
```

`train.sh` 接受 `$1=domain`，根据 domain 选对应 train jsonl，output 到 `experiments/draft-demo2/checkpoints/$d/`。

### Step 2: Bench 6×5 矩阵

```bash
sbatch experiments/draft-demo2/bench_matrix.sh
# 内部 6 个 ckpt × 5 eval domain loop，写入 experiments/draft-demo2/results/matrix.jsonl
```

### Step 3: 分析

```bash
python experiments/draft-demo2/analysis/build_matrix.py \
  experiments/draft-demo2/results/ \
  --out experiments/draft-demo2/figures/matrix.png

python experiments/draft-demo2/analysis/diag_vs_offdiag.py \
  experiments/draft-demo2/results/matrix.jsonl
```

产出：
- `matrix.png`：6×5 heatmap
- `matrix.csv`：原始数字表
- `diag_vs_offdiag.png`：按行展开的对角线 vs 非对角线柱状图
- `asymmetry.png`：`M[A→B] - M[B→A]` 下三角图

---

## 9. 期望结果

1. **矩阵能打出来**（基础交付）
2. **对角线 > 同行非对角线**（显著性不必严格，肉眼能看见差即可）——验证 specialist 效应
3. **mixed 行各 cell 介于对应 specialist 对角线与该列其它非对角线之间**——验证混训权衡
4. 对 demo1 的遗留问题 #2（acc_0~acc_6 丢失）通过 `--report-to tensorboard` 彻底修复

---

## 10. 最终决策记录

| 决策点 | 选择 | 备注 |
|-------|-----|------|
| 训练 domain 数量 | **β：5 specialist + mixed = 6 runs** | 用足 onlinesd 原生 5 domain，保证矩阵每列都有 in-distribution 对角线 |
| 外部 benchmark (MT-Bench/GSM8K/MATH-500) | **不加** | 本实验换的只是数据集、不是框架，无需跨 demo 对比；纯内部 onlinesd test 口径最干净 |
| Bench checkpoint 粒度 | **X：最终 ckpt only** | 矩阵关心收敛态；training dynamics 靠 tensorboard |
| Mixed 构造 | **等比采样 60K × 5 → concat → shuffle (seed=42)** | 5 domain 均权重，总 300K 控制在可接受训练时长 |
| Epochs | **2** | 跨 6 runs 控 compute 预算在 ~14h |
| 各列 eval split | test 为主，finance 用 eval | 尊重 onlinesd 原生命名，不强制统一 |
