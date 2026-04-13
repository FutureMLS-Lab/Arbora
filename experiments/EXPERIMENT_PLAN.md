# EAGLE3 Draft Model 实验计划

## 实验总览

| 类别 | 项目 | 值 |
|------|------|-----|
| **模型** | Target model | Qwen/Qwen3-4B (36 层, thinking model, ~8GB BF16) |
| | Draft model | 1 层 LlamaForCausalLMEagle3 (hidden=2560, heads=32, kv_heads=8) |
| | Target → Draft 信息传递 | 提取 target 第 1/17/32 层 hidden states，拼接投影后输入 draft model |
| **数据** | 训练集 | ShareGPT 120K × 95% ≈ 114K 条 (demo 级别，非生产数据) |
| | 验证集 | ShareGPT 120K × 5% ≈ 6K 条 |
| | 数据处理 | qwen chat template → tokenize (max_len=4096) → loss_mask (仅 assistant 部分参与训练) |
| **训练参数** | GPU | 8 × H200, effective global batch size = 8 |
| | Epochs / 总步数 | 6 epochs / ~85500 步 |
| | Learning rate | 5e-5, cosine annealing, warmup 0.03 (~2565 步) |
| | Weight decay | 0.01 (新增，之前为 0) |
| | TTT length | 7 (训练时展开 7 步自回归，loss 按 0.8^i 衰减) |
| | Max sequence length | 4096 |
| | Gradient clipping | 0.5 |
| | Save / Eval interval | 每 5000 步 (~17 个 checkpoint) |
| **推理参数** | Speculative draft tokens | 4 (lookahead = 4, draft model 一次生成 4 个 candidate token) |
| | Speculative num steps | 3 (EAGLE3 tree-based 展开) |
| | Speculative topk | 1 |
| | Benchmark configs | `1,0,0,0` (target-only baseline) + `4,3,1,4` (draft 加速) — 格式: `BS,steps,topk,draft_tokens` |
| | Benchmarks | MT-Bench, GSM8K, MATH-500 |
| **Draft model 指标** | 逐 token 接受率 | `eval/acc_0` ~ `eval/acc_6`: 第 1~7 个 token position 的接受率 |
| | 过拟合检测 | train/acc vs eval/acc 的 gap |
| | Accept length | `output_tokens / verify_count` (全局平均，推理时) |
| | Speedup | `throughput(draft) / throughput(target-only)` |
| **预计耗时** | 训练 | ~9.5 小时 (训练 8.6h + eval 0.85h) |

## 1. 实验对象

训练一个 **EAGLE3 draft model** 来加速 Qwen3-4B (target model) 的推理。

**Draft model**: 1 层 LlamaForCausalLMEagle3 decoder (hidden=2560, heads=32, kv_heads=8)
**Target model**: Qwen/Qwen3-4B (~8GB BF16, 36 层, thinking model)

### 工作原理

1. Target model 在输入上做 forward，提取 3 个中间层的 hidden states (第 1 层、第 17 层、第 32 层)  <!-- aux_layers = [1, num_layers//2-1, num_layers-4] = [1, 17, 32] -->
2. 3 个 hidden states 拼接后投影: `(B, T, 3×hidden) → (B, T, hidden)`
3. Draft model 接收投影后的 hidden states + token embedding，预测 next token
4. 训练使用 TTT (Test-Time Training) 方式展开多步自回归

### Lookahead 与 Draft Token 生成

**训练时 (TTT)**:
- `--ttt-length 7`: draft model 自回归展开 **7 步**，每步用上一步的 hidden states 预测下一个 token
- 每步都有独立的 loss 和 accuracy，按 `0.8^i` 衰减加权：step 0 权重 1.0, step 1 权重 0.8, ..., step 6 权重 0.26
- 这 7 个 position 的 accuracy (`acc_0` ~ `acc_6`) 就是**逐 token 的预测准确率**，反映 draft model 在不同预测距离上的能力衰减

**推理时 (Speculative Decoding)**:
- `--speculative-num-draft-tokens 4`: draft model 一次生成 **4 个 candidate tokens** (即 lookahead = 4)
- `--speculative-num-steps 3`: EAGLE3 用 tree-based 方式展开 3 步，构建一棵候选 token 树
- Target model 对这 4 个 draft tokens **并行做一次 forward** 进行验证
- 从第 1 个 token 开始顺序检查：如果 draft token 被 target model 接受则保留，遇到第一个被拒绝的 token 则丢弃该位置及之后的所有 draft tokens，由 target model 在该位置重新采样
- **一轮验证的产出**: 接受 k 个 tokens (0 ≤ k ≤ 4) + target model 重新采样的 1 个 token = 共 k+1 个 tokens

**Lookahead 的意义**: 如果 draft model 质量高，4 个 draft tokens 中大部分被接受，则一次 target forward 产出多个 token，throughput 提升约为 accept_length 倍

## 2. 训练数据

**数据集**: ShareGPT (`Aeala/ShareGPT_Vicuna_unfiltered`)，约 120K 条多轮对话

> **注意**: ShareGPT 120K 仅为 demo 级别数据集，SpecForge 文档明确指出 "performance is not optimal due to the size and limited coverage"。正式实验应使用 PerfectBlend (1.4M) 或 Magpie-Qwen2.5-Pro-1M (1M)。本次实验仅作为流程验证。

准备方式:
```bash
python scripts/prepare_data.py --dataset sharegpt --split-eval
```
产出 95/5 split:
- `cache/dataset/sharegpt_train.jsonl` (~114K 条)
- `cache/dataset/sharegpt_test.jsonl` (~6K 条)

**数据处理流程**:
1. ShareGPT 对话 → qwen chat template 格式化
2. Tokenizer 编码 → `input_ids` (max_length=4096，超出截断)
3. 根据 chat template 生成 `loss_mask`：assistant 回复部分 = 1，user/system 部分 = 0
4. 训练时只有 `loss_mask=1` 的 token 参与 loss 计算

## 3. 之前实验的问题

| # | 问题 | 代码位置 | 影响 |
|---|------|---------|------|
| 1 | **从未启用 eval** | `train_eagle3.py:956-958`：`should_evaluate` 依赖 `eval_data_path`，之前所有实验均未设置此参数 | 无法检测 draft model 过拟合 |
| 2 | **严重过拟合** | README: "accept length 在 epoch 5 达峰值后缓慢下降"。15 epochs 中后 9 个 epochs 全在过拟合 | 浪费算力 + 模型泛化变差 |
| 3 | **无正则化** | `optimizer.py:30`：`weight_decay=0.0` 硬编码，`train_eagle3.py` 无 CLI 参数传递 | 加剧过拟合 |
| 4 | **checkpoint 粒度太粗** | `save-interval=15000`，每 epoch 只存一个 checkpoint | 无法精确定位最优点 |
| 5 | **benchmark 无 target-only baseline** | `bench_all_core.sh:74`：只用 `config-list "4,3,1,4"`，无 `1,0,0,0` | 无法计算 draft model 带来的 speedup |
| 6 | **Phase 1 多变量混淆** | flex-v1 (7 GPU, BS=2, effective global BS=14) vs flash-v1 (8 GPU, BS=2, effective global BS=16) 同时改了 GPU 数和 effective BS | 无法归因性能差异 |

## 4. 修改内容

### 代码修改

**`scripts/train_eagle3.py`**: 新增 `--weight-decay` CLI 参数
- 添加 argparse 定义 (default=0.0 保持向后兼容)
- 构建 optimizer 时传递给 `BF16Optimizer(weight_decay=args.weight_decay)`

### 参数修改

| 参数 | 旧值 (flash-v2) | 新值 (draft-baseline) | 修改原因 |
|------|-----------------|----------------------|---------|
| `--num-epochs` | 15 | **6** | 旧实验 epoch 5-6 (step 75000-90000) 达到峰值，之后过拟合。6 epochs 刚好覆盖峰值区域 |
| `--weight-decay` | 0.0 (无此参数) | **0.01** | 新增正则化。AdamW weight decay 防止参数过大，减缓过拟合 |
| `--eval-data-path` | 未设置 | **sharegpt_test.jsonl** | 启用 eval loop 监控 eval loss，检测过拟合时间点 |
| `--save-interval` | 15000 | **5000** | 更细粒度保存 checkpoint (~17 个)，精确定位最优 checkpoint |
| `--eval-interval` | 15000 | **5000** | 与 save-interval 对齐，每个 checkpoint 都有 eval 数据 |
| `--warmup-ratio` | 0.015 | **0.03** | 总步数 ~85.5K (vs 旧 ~225K)，保持绝对 warmup 步数在同一量级 (85.5K×0.03=2565 vs 225K×0.015=3375) |

### 不变参数

| 参数 | 值 | 说明 |
|------|-----|------|
| GPU 数 | 8 × H200 | 固定 |
| `--batch-size` | 1 | 每 GPU batch size |
| effective global batch size | 1 × 8 = **8** | `batch_size × num_gpus`。`DistributedSampler` 将数据分到 8 个 GPU，每个 GPU 每步处理 1 条样本 |
| `--learning-rate` | 5e-5 | 与 flash-v2 一致 |
| `--max-length` | 4096 | 序列最大长度 |
| `--ttt-length` | 7 | TTT 展开步数 (lookahead training depth) |
| `--max-grad-norm` | 0.5 | 梯度裁剪 |
| `--chat-template` | qwen | Qwen3-4B 格式 |
| `--tp-size` | 1 | target model tensor parallel |
| `--target-model-backend` | sglang | target model 推理后端 |
| `--draft-accumulation-steps` | 1 | 梯度累积步数 |

## 5. 训练估算

```
数据集大小: ~114K (120K × 95%)
每 GPU 每 epoch 样本数: 114K / 8 = 14250
每 epoch 步数 (steps_per_epoch): floor(14250 / 1) = 14250
总步数 (total_steps): 14250 × 6 = 85500
Warmup 步数: 85500 × 0.03 = 2565 步 (约 0.18 个 epoch)
Cosine annealing: 从 step 2565 开始衰减到 0
Checkpoint 数: floor(85500 / 5000) = 17 个
预计耗时: 训练 85500 × 0.363s ≈ 8.6h + eval ~0.85h ≈ 9.5 小时
```

## 6. Benchmark 配置

| bench config | 含义 | 目的 |
|-------------|------|------|
| `1,0,0,0` | BS=1, steps=0: **target-only baseline** (不加载 draft model) | 获取无投机解码的 throughput 作为 baseline |
| `4,3,1,4` | BS=4, steps=3, topk=1, 4 draft tokens | 标准投机解码配置，与旧实验可比 |

Benchmark 列表: **mtbench, gsm8k, math500**

## 7. 评估指标

### Draft model 核心指标：逐 token 接受率

训练时 `acc_i` = draft model 在第 i 个 position 预测的 token 与 target model argmax 一致的比例。这就是 draft model 的**逐 token 接受率**。

| 指标 | 含义 |
|------|------|
| `eval/acc_0` | draft model 预测第 1 个 token 的接受率 (预期最高) |
| `eval/acc_1` | draft model 预测第 2 个 token 的接受率 |
| `eval/acc_2` | draft model 预测第 3 个 token 的接受率 |
| ... | 随 position 增大逐步衰减 |
| `eval/acc_6` | draft model 预测第 7 个 token 的接受率 (预期最低) |

这组指标直接反映 draft model 在不同预测距离上的能力。`acc_0` ~ `acc_6` 的衰减曲线是评估 draft model 质量的核心依据。

### 训练阶段 (每 5000 步记录)

| 指标 | 含义 |
|------|------|
| `eval/acc_0` ~ `eval/acc_6` | **eval 集上的逐 token 接受率** — draft model 质量的核心指标 |
| `train/acc_0` ~ `train/acc_6` | train 集上的逐 token 接受率 — 与 eval 对比检测过拟合 |
| `eval/ploss_0` ~ `eval/ploss_6` | eval 集上逐 token 的 prediction loss |
| `train/ploss_0` ~ `train/ploss_6` | train 集上逐 token 的 prediction loss — 与 eval 对比检测过拟合 |
| `train/lr` | 当前学习率 |

**过拟合判断**: 当 `train/acc_*` 持续上升而 `eval/acc_*` 开始下降，说明 draft model 过拟合了。

### Benchmark 阶段 (每个 checkpoint)

| 指标 | 公式 | 含义 |
|------|------|------|
| **Accept length** | `num_output_tokens / spec_verify_ct` | 每次 target verify 平均接受多少 draft tokens (全局平均)。>2.0 好, >3.0 优秀 |
| **Throughput** (tok/s) | `num_output_tokens / latency` | 实际推理速度 |
| **Speedup** | `throughput(4,3,1,4) / throughput(1,0,0,0)` | draft model 带来的实际加速比 |

> 注: SGLang 推理侧只提供全局 accept_length，不提供逐 position 接受率。逐 token 接受率以训练/eval 的 `acc_0` ~ `acc_6` 为准。

## 8. 执行步骤

```bash
# 1. 准备数据 (login 节点, 有网络)
python scripts/prepare_data.py --dataset sharegpt --split-eval

# 2. 提交训练
sbatch experiments/draft-baseline/train.sh

# 3. 监控训练
tail -f experiments/draft-baseline/logs/train_<jobid>.log
# 关注: eval/ploss_* 是否在某个 step 后持续上升 (= 过拟合)

# 4. 训练完成后 benchmark
sbatch experiments/draft-baseline/bench_all.sh

# 5. 分析结果
python scripts/compare_results.py experiments/draft-baseline/results/
python scripts/visualize_results.py experiments/draft-baseline/results/
```

## 9. 期望结果

1. 获得 draft model 逐 token 接受率曲线 (`eval/acc_0` ~ `eval/acc_6`)，观察不同 position 上的衰减趋势
2. 通过 train/acc vs eval/acc 的 gap 确定 draft model 过拟合时间点，定位最优 checkpoint
3. Accept length >= 2.4 (至少达到旧实验 flash-v2 最佳水平 2.46)
4. 获得 target-only baseline throughput，计算 draft model 实际 speedup ratio
