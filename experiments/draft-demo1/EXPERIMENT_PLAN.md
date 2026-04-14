# EAGLE3 Draft Model 实验计划 — draft-demo1

## 实验总览

| 类别 | 项目 | 值 |
|------|------|-----|
| **模型** | Target model | Qwen/Qwen3-4B (36 层, thinking model, ~8GB BF16), **frozen** (不参与训练) |
| | Draft model | 1 层 LlamaForCausalLMEagle3 (hidden=2560, heads=32, kv_heads=8) |
| | Target → Draft 信息传递 | 在线 forward target model，提取第 1/17/32 层 hidden states (0-indexed)，拼接投影后输入 draft model |
| **数据** | 训练集 | ShareGPT ~120K 条 (全量，不划分，demo 级别非生产数据) |
| | 数据处理 | qwen chat template → tokenize (max_len=4096) → loss_mask (仅 assistant 部分参与训练) |
| **训练参数** | GPU | 8 × H200 (gpuh2002, 192 CPU, 1900G mem), batch_size=2/卡, effective global BS = **16** |
| | Epochs / 总步数 | 6 epochs / ~45000 步 |
| | Optimizer | AdamW (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01) |
| | Learning rate | **1e-4**, cosine annealing, warmup 0.03 (~1350 步) |
| | 训练精度 | **BF16 mixed precision** (参数 FP32 master copy, 计算 BF16) |
| | Loss | Soft cross-entropy: `-Σ(target_p · log_softmax(draft_logits))` |
| | TTT length | 7 (训练时展开 7 步自回归，loss 按 0.8^i 衰减) |
| | Max sequence length | 4096 |
| | Gradient clipping | 0.5 |
| | Gradient accumulation | 1 (未使用累积) |
| | Save interval | 每 5000 步 (~9 个 checkpoint) |
| **推理参数** | Speculative draft tokens | 4 (= steps + 1, 链式投机生成 4 个 candidate token) |
| | Speculative num steps | 3 |
| | Speculative topk | 1 (链式，SpecBundle 数据表明 topk=1 accept length 优于 topk>1) |
| | Benchmark configs | `1,0,0,0` (baseline, 跑 1 次) + `1,3,1,4` / `1,5,1,6` / `1,7,1,8` (每个 checkpoint 都跑) — 格式: `BS,steps,topk,draft_tokens` |
| | Benchmarks | MT-Bench, GSM8K, MATH-500 |
| **Draft model 指标** | 逐 token 接受率 | `train/acc_0` ~ `train/acc_6`: 第 1~7 个 token position 的预测准确率 |
| | Accept length | `output_tokens / verify_count` (全局平均，benchmark 时测) |
| | Speedup | `throughput(draft) / throughput(baseline)` |
| **预计耗时** | 训练 | ~5-6 小时 |
| | Benchmark | ~8-12 小时 (1 次 baseline + 9 checkpoints × 3 configs × 3 benchmarks) |

---

## 1. 实验对象

训练一个 **EAGLE3 draft model** 来加速 Qwen3-4B (target model) 的推理。

**Draft model**: 1 层 LlamaForCausalLMEagle3 decoder (hidden=2560, heads=32, kv_heads=8)
**Target model**: Qwen/Qwen3-4B (~8GB BF16, 36 层, thinking model)

- **Target model 冻结**: `requires_grad_(False)` + `eval()` + `@torch.no_grad()`，不参与训练，仅提供 hidden states
- **Hidden states 获取**: 在线模式 (is_online=True)，每步 forward target model 实时获取，非预计算

### 工作原理

1. Target model 在输入上做 forward，提取 3 个中间层的 hidden states (第 1、17、32 层，0-indexed，公式: `[1, num_layers//2-1, num_layers-4]`)
2. 3 个 hidden states 拼接后投影: `(B, T, 3×hidden) → (B, T, hidden)`
3. Draft model 接收投影后的 hidden states + token embedding，预测 next token
4. 训练使用 TTT (Test-Time Training) 方式展开多步自回归

### Lookahead 与 Draft Token 生成

**训练时 (TTT)**:
- `--ttt-length 7`: draft model 自回归展开 **7 步**，每步用上一步的 hidden states 预测下一个 token
- 每步都有独立的 loss 和 accuracy，按 `0.8^i` 衰减加权：step 0 权重 1.0, step 1 权重 0.8, ..., step 6 权重 0.26
- 这 7 个 position 的 accuracy (`acc_0` ~ `acc_6`) 就是**逐 token 的预测准确率**，反映 draft model 在不同预测距离上的能力衰减
- **Loss function**: Soft cross-entropy `-Σ(position_mask × target_p × log_softmax(draft_logits))`，其中 `target_p` 是 target model 的完整概率分布 (soft label)

**推理时 (Speculative Decoding)**:
- `--speculative-num-steps 3`: draft model 展开 3 步
- `--speculative-eagle-topk 1`: 每步取 top-1，链式 (非树形)
- `--speculative-num-draft-tokens 4`: 共生成 4 个 candidate tokens (= steps + 1)
- Target model 对 4 个 draft tokens **并行做一次 forward** 验证
- 从第 1 个 token 开始顺序检查：接受则保留，遇到拒绝则丢弃该位置及之后所有 draft tokens
- **一轮验证的产出**: 接受 k 个 tokens (0 ≤ k ≤ 4) + target model 重新采样 1 个 = 共 k+1 个 tokens

**为什么 topk=1 (链式) 而不是树形 (topk>1)?**
SpecBundle benchmark 数据表明 topk=1 的 accept length **优于** topk>1：

| steps | topk | draft_tokens | Accept Length |
|-------|------|-------------|---------------|
| 3 | 1 | 4 | 2.64 |
| 5 | **1** | 6 | **3.01** |
| 5 | 3 | 6 | 2.53 |
| 7 | **1** | 8 | **3.15** |
| 7 | 4 | 8 | 2.52 |

原因: `num_draft_tokens` 总量固定，topk>1 分支越多每条路径越短，accept length 反而下降。topk=1 链式是 EAGLE3 的标准最优配置。

---

## 2. 训练数据

**数据集**: ShareGPT (`Aeala/ShareGPT_Vicuna_unfiltered`)，约 120K 条多轮对话，全量用于训练，不划分验证集。

> **注意**: ShareGPT 120K 仅为 demo 级别数据集，SpecForge 文档明确指出 "performance is not optimal due to the size and limited coverage"。正式实验应使用 PerfectBlend (1.4M) 或 Magpie-Qwen2.5-Pro-1M (1M)。本次实验仅作为流程验证。

数据已就绪: `cache/dataset/sharegpt_train.jsonl`

**数据处理流程**:
1. ShareGPT 对话 → qwen chat template 格式化
2. Tokenizer 编码 → `input_ids` (max_length=4096，超出截断)
3. 根据 chat template 生成 `loss_mask`：assistant 回复部分 = 1，user/system 部分 = 0
4. 训练时只有 `loss_mask=1` 的 token 参与 loss 计算

---

## 3. 之前实验的问题

| # | 问题 | 代码位置 | 影响 |
|---|------|---------|------|
| 1 | **严重过拟合** | README: "accept length 在 epoch 5 达峰值后缓慢下降"。15 epochs 中后 9 个 epochs 全在过拟合 | 浪费算力 + 模型泛化变差 |
| 2 | **无正则化** | `optimizer.py:30`：`weight_decay=0.0` 硬编码，`train_eagle3.py` 无 CLI 参数传递 | 加剧过拟合 |
| 3 | **checkpoint 粒度太粗** | `save-interval=15000`，每 epoch 只存一个 checkpoint | 无法精确定位最优点 |
| 4 | **benchmark 无 target-only baseline** | `bench_all_core.sh:74`：只用 `config-list "4,3,1,4"`，无 `1,0,0,0` | 无法计算 draft model 带来的 speedup |
| 5 | **benchmark BS 不一致** | baseline `1,0,0,0` (BS=1) vs draft `4,3,1,4` (BS=4)，throughput 不可直接对比 | speedup 被 batching 效应污染 |

---

## 4. 修改内容

### 代码修改

| 文件 | 修改 |
|------|------|
| `scripts/train_eagle3.py` | 新增 `--weight-decay` CLI 参数，传递给 `BF16Optimizer` |
| `scripts/compare_results.py` | 重写：支持多 config 展示 (draft=4/6/8)，计算 speedup，去掉 target model accuracy |
| `scripts/visualize_results.py` | 重写：生成 accept_length / speedup / draft_tokens_tradeoff 多图 |
| `scripts/parse_train_acc.py` | **新增**：从训练日志提取平均 acc/loss 曲线 |
| `scripts/eval_per_token_acc.py` | **新增**：加载 checkpoint 在全量数据上 forward，计算逐 position acc_0~acc_6 |
| `scripts/plot_per_token_acc.py` | **新增**：可视化 eval_per_token_acc.py 的输出 (逐 token 接受率柱状图) |

### 参数修改

| 参数 | 旧值 (flash-v2) | 新值 (draft-demo1) | 修改原因 |
|------|-----------------|-------------------|---------|
| `--num-epochs` | 15 | **6** | 旧实验 epoch 5-6 达到峰值，之后过拟合。6 epochs 覆盖峰值区域 |
| `--batch-size` | 1 | **2** | 提高 GPU 利用率 (Qwen3-4B 仅 8GB，H200 有 141GB 显存)，加速训练 |
| `--learning-rate` | 5e-5 | **1e-4** | effective BS 从 8 翻倍到 16，LR 线性缩放 ×2。Phase 1 flex-v1 (BS=2, LR=1e-4) 验证过此搭配 |
| `--weight-decay` | 0.0 (无此参数) | **0.01** | 新增正则化。AdamW weight decay 防止参数过大，减缓过拟合 |
| `--save-interval` | 15000 | **5000** | 更细粒度保存 checkpoint (~9 个)，精确定位最优 checkpoint |
| `--warmup-ratio` | 0.015 | **0.03** | 总步数 ~45K (vs 旧 ~225K)，保持绝对 warmup 步数合理 (45K×0.03=1350 vs 225K×0.015=3375) |
| bench config | `4,3,1,4` only | **`1,0,0,0` + `1,3,1,4` + `1,5,1,6` + `1,7,1,8`** | BS=1 统一，测不同 draft token 数的 tradeoff |

### 不变参数

| 参数 | 值 | 说明 |
|------|-----|------|
| GPU 数 | 8 × H200 | 固定 |
| `--max-length` | 4096 | 序列最大长度 |
| `--ttt-length` | 7 | TTT 展开步数 (lookahead training depth) |
| `--max-grad-norm` | 0.5 | 梯度裁剪 |
| `--chat-template` | qwen | Qwen3-4B 格式 |
| `--tp-size` | 1 | target model tensor parallel |
| `--target-model-backend` | sglang | target model 推理后端 |
| `--draft-accumulation-steps` | 1 | 梯度累积步数 (未使用累积) |

---

## 5. 训练估算

```
数据集大小: ~120K (全量，不划分)
Effective global batch size: batch_size(2) × num_gpus(8) = 16
每 epoch 步数 (steps_per_epoch): floor(120000 / 16) = 7500
总步数 (total_steps): 7500 × 6 = 45000
Warmup 步数: 45000 × 0.03 = 1350 步 (约 0.18 个 epoch)
Cosine annealing: 从 step 1350 开始衰减到 0
Checkpoint 数: floor(45000 / 5000) = 9 个
预计耗时: ~5-6 小时
```

---

## 6. Benchmark 配置

| bench config | draft tokens | 含义 |
|-------------|-------------|------|
| `1,0,0,0` | 0 | target-only baseline (只跑 1 次，结果与 checkpoint 无关) |
| `1,3,1,4` | 4 | 标准配置 |
| `1,5,1,6` | 6 | 更多 draft tokens |
| `1,7,1,8` | 8 | 最激进 lookahead |

> BS 统一为 1。baseline 只跑 1 次 (结果与 draft checkpoint 无关)，3 个 speculative config 在每个 checkpoint 上都跑。
> 展示投机解码核心 tradeoff: draft 越多 token → accept length 越高，但单次 verify 开销也越大 → throughput 不一定线性增长。

Benchmark 列表: **mtbench, gsm8k, math500**

---

## 7. 评估指标

### Draft model 核心指标：逐 token 接受率

训练时 `acc_i` = draft model 在第 i 个 position 预测的 token 与 target model argmax 一致的比例，即该 position 的**逐 token 接受率**。

| 指标 | 含义 |
|------|------|
| `train/acc_0` | draft model 预测第 1 个 token 的接受率 (预期最高) |
| `train/acc_1` | draft model 预测第 2 个 token 的接受率 |
| `train/acc_2` | draft model 预测第 3 个 token 的接受率 |
| ... | 随 position 增大逐步衰减 |
| `train/acc_6` | draft model 预测第 7 个 token 的接受率 (预期最低) |

这组指标直接反映 draft model 在不同预测距离上的能力。`acc_0` ~ `acc_6` 的衰减曲线是评估 draft model 质量的核心依据。

### 训练阶段 (每 50 步 log)

| 指标 | 含义 |
|------|------|
| `train/acc` | **逐 token 接受率的平均值** (acc_0~acc_6 的均值)，从 tqdm 进度条提取 |
| `train/loss` | prediction loss 平均值 |

> 注: 逐 position 的 acc_0~acc_6 由 `record_metrcs()` 打印，但被 tqdm 覆盖。下次训练已改为 `--report-to tensorboard` 解决此问题。本次通过 eval job 单独获取逐 position 数据。

### Eval 阶段 (最优 checkpoint)

| 指标 | 含义 |
|------|------|
| `acc_0` ~ `acc_6` | **逐 token 接受率** — draft model 在第 1~7 个 position 的预测准确率 |
| `ploss_0` ~ `ploss_6` | 逐 token 的 prediction loss |

通过 `eval_per_token_acc.py` 对最优 checkpoint 在全量数据上做 forward 获取（~30 分钟）。

### Benchmark 阶段 (每个 checkpoint × 每个 config)

| 指标 | 公式 | 含义 |
|------|------|------|
| **Accept length** | `num_output_tokens / spec_verify_ct` | 每次 target verify 平均接受多少 draft tokens (全局平均)。>2.0 好, >3.0 优秀 |
| **Throughput** (tok/s) | `num_output_tokens / latency` | 实际推理速度 |
| **Speedup** | `throughput(draft) / throughput(baseline)` | draft model 带来的实际加速比，对比不同 draft token 数 |

---

## 8. 执行步骤

### Step 1: 训练

```bash
sbatch experiments/draft-demo1/train.sh
squeue -u chuyi2024
tail -f experiments/draft-demo1/logs/train_<jobid>.log
```

### Step 2: Benchmark (可在训练进行中提交，训练结束后自动开始)

```bash
sbatch experiments/draft-demo1/bench_all.sh
tail -f experiments/draft-demo1/logs/bench_<jobid>.log
```

### Step 3: Eval 逐 token 接受率 (benchmark 完成后提交)

```bash
sbatch experiments/draft-demo1/eval_acc.sh
tail -f experiments/draft-demo1/logs/eval_acc_<jobid>.log
```

### Step 4: 查看已有结果 (训练 + benchmark)

```bash
# 训练曲线 (平均 acc 和 loss 随步数变化)
python scripts/parse_train_acc.py experiments/draft-demo1/logs/train_<jobid>.log

# Benchmark 对比表 (多 config accept length + throughput + speedup)
python scripts/compare_results.py experiments/draft-demo1/results/

# Benchmark 可视化
python scripts/visualize_results.py experiments/draft-demo1/results/
```

### Step 5: 查看 eval 结果 (eval job 完成后)

```bash
# 逐 token 接受率可视化
python scripts/plot_per_token_acc.py experiments/draft-demo1/results/per_token_acc.json

# 查看所有图表
ls experiments/draft-demo1/figures/
```

### 产出文件

| 文件 | 来源 | 内容 |
|------|------|------|
| `training_curves.png` | 训练日志 | 平均 acc 和 loss 随训练步数的变化 |
| `per_token_acceptance_rate.png` | eval job | acc_0~acc_6 柱状图 + 逐 position loss (核心指标) |
| `accept_length.png` | benchmark | 各 config (draft=4/6/8) 的 accept length vs training step |
| `speedup.png` | benchmark | 各 config 的 speedup vs training step |
| `draft_tokens_tradeoff.png` | benchmark | 最优 checkpoint 上 draft tokens vs accept length / speedup |
| `summary_table.txt` | benchmark | 全部数字汇总 |

---

## 9. 期望结果

1. 获得 draft model 逐 token 接受率曲线 (`train/acc_0` ~ `train/acc_6`)，观察不同 position 上的衰减趋势
2. 通过 benchmark 的 accept length 曲线定位最优 checkpoint
3. Accept length >= 2.4 (至少达到旧实验 flash-v2 最佳水平 2.46)
4. 获得 draft_tokens=4/6/8 的 accept length 和 throughput tradeoff 曲线，展示投机解码的核心特性
5. 获得 target-only baseline throughput，计算不同配置下 draft model 的实际 speedup ratio
