# Draft Model 实验计划

## 实验目标

训练并评估 EAGLE3 draft model (1-layer, hidden=2560) for Qwen3-4B target model。

## 之前实验的问题

| # | 问题 | 影响 |
|---|------|------|
| 1 | **从未启用 eval**：`--eval-data-path` 从未设置，eval loop 从未执行 | 无法检测 draft model 过拟合 |
| 2 | **过拟合**：15 epochs，epoch 5 已达峰值，后 10 epochs accept length 持续下降 | 浪费算力 + 损害泛化 |
| 3 | **weight_decay=0.0**：无正则化 | 加剧过拟合 |
| 4 | **save/eval interval=15000**：粒度太粗（每 epoch 才存一个 checkpoint） | 无法精确定位最优点 |
| 5 | **Bench 无 baseline**：只跑 `4,3,1,4` 配置，没有 target-only `1,0,0,0` | 无法计算 draft model 带来的实际 speedup |
| 6 | **Phase 1 多变量混淆**：flex-v1 vs flash-v1 同时改了 GPU 数/BS/attention | 结果不可归因 |

## Baseline 实验: `draft-baseline`

### 训练配置

| 参数 | 旧值 (flash-v2) | 新值 | 修改原因 |
|------|-----------------|------|---------|
| `--num-epochs` | 15 | **5** | 之前 epoch 5 即达峰值，后续过拟合 |
| `--weight-decay` | 0.0 (硬编码) | **0.01** | 新增 CLI 参数，防止过拟合 |
| `--eval-data-path` | 未设置 | **sharegpt_test.jsonl** | 必须监控 eval loss |
| `--save-interval` | 15000 | **3000** | 更细粒度捕捉最优 checkpoint |
| `--eval-interval` | 15000 | **3000** | 配合 save-interval |
| `--warmup-ratio` | 0.015 | **0.03** | 总步数变少，适当增加 warmup 比例 |

### 不变参数

| 参数 | 值 | 说明 |
|------|-----|------|
| GPU | 8 × H200 | 固定 |
| `--batch-size` | 1 (eff=8) | 固定 |
| `--learning-rate` | 5e-5 | 固定 |
| `--max-length` | 4096 | 固定 |
| `--ttt-length` | 7 | TTT 展开步数 |
| `--max-grad-norm` | 0.5 | 固定 |
| target model | Qwen/Qwen3-4B | 固定 |
| 训练数据 | ShareGPT (95% train / 5% eval) | 120K conversations |

### 训练估算

```
数据集样本数: ~114K (95% of 120K)
每 epoch 步数: 114K / 8 = ~14250 步
总步数: 14250 * 5 = ~71250 步
Checkpoint 数: 71250 / 3000 = ~24 个
Warmup 步数: 71250 * 0.03 = ~2138 步
预计耗时: ~7 小时 (基于 flash-v2 的 0.363s/step)
```

### Benchmark 配置

| 配置 | 含义 | 目的 |
|------|------|------|
| `1,0,0,0` | target-only, 无 draft | **baseline**: 获取无投机解码的 throughput |
| `4,3,1,4` | BS=4, 3 steps, top1, 4 draft tokens | **主配置**: 与之前实验可比 |

### 核心 Metrics

**训练阶段** (每 3000 步记录):
- `train/ploss_0` ~ `train/ploss_6`：draft model 每个 TTT position 的 loss
- `train/acc_0` ~ `train/acc_6`：draft model 每个 TTT position 的 top-1 accuracy
- `eval/ploss_*`, `eval/acc_*`：eval 集上的对应指标
- **train loss vs eval loss gap**：过拟合检测

**Benchmark 阶段** (每个 checkpoint):
- **Accept length** (draft model 核心指标): `output_tokens / verify_tokens`
- **Throughput** (tok/s): 对比 `1,0,0,0` vs `4,3,1,4` 计算 speedup
- Accuracy (GSM8K/MATH-500): sanity check，不应因 speculative decoding 变化

### 数据准备 (训练前在 login 节点执行)

```bash
# 重新准备数据，带 eval split
python scripts/prepare_data.py --dataset sharegpt --split-eval
# 产出: cache/dataset/sharegpt_train.jsonl (~114K)
#        cache/dataset/sharegpt_test.jsonl (~6K)
```

**注意**: `--split-eval` 会重写 `sharegpt_train.jsonl`，原有的无 split 版本会被覆盖。

### 执行步骤

```bash
# 1. 准备数据 (login 节点)
python scripts/prepare_data.py --dataset sharegpt --split-eval

# 2. 训练 (提交 SLURM job)
sbatch experiments/draft-baseline/train.sh

# 3. 监控
tail -f experiments/draft-baseline/logs/train_<jobid>.log
# 重点关注: eval loss 是否在某个 step 后开始上升 (过拟合信号)

# 4. Benchmark (训练完成后)
sbatch experiments/draft-baseline/bench_all.sh

# 5. 分析
python scripts/compare_results.py experiments/draft-baseline/results/
python scripts/visualize_results.py experiments/draft-baseline/results/
```

### 期望结果

1. **Eval loss 不应持续上升** — 如果 weight_decay=0.01 有效，train-eval gap 应该可控
2. **最优 checkpoint 应在 epoch 3-4 附近** — 不再是硬顶 epoch 5 然后下降
3. **Accept length >= 2.4** — 至少达到 flash-v2 最佳水平
4. **Target-only baseline throughput** — 用来计算 draft model 的实际 speedup ratio

### 代码修改

1. `scripts/train_eagle3.py`: 新增 `--weight-decay` CLI 参数，传递给 `BF16Optimizer`
2. `experiments/draft-baseline/train.sh`: 新的训练脚本
3. `experiments/draft-baseline/bench_all.sh`: 新的 benchmark 脚本 (含 target-only baseline)
