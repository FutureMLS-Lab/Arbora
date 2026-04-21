# draft-demo2 进度（2026-04-21，给师兄的通俗版）

## 术语速览

- **accept_length**：Qwen3-4B 推理时，draft 模型一次猜测被 target 接受的平均 token 数。越大越好。1.0 = 没加速（相当于目标模型自己跑）；3.2 = 每次目标模型前向，能白嫖 2.2 个 token。
- **specialist**：只用一种领域数据（比如全 math）训出来的 draft 模型。
- **6×5 matrix**：行 = 训 draft 用什么数据（chat/code/commonsense/finance/math + mixed），列 = 测试数据的领域。对角线 = "draft 的训练领域和测试领域一样"（in-domain），非对角 = 跨领域。

## 一句话汇报

> **Qwen3-4B 上训了 6 个 EAGLE3 draft（5 个单领域专家 + 1 个混合版），在 5 个领域各测一遍，拿到 6×5 accept_length 矩阵。in-domain 平均 2.53 vs cross-domain 2.01（+26%）；math 专家最极端（in-domain 3.24 但跨领域只有 1.70），mixed 最稳（2.26~3.10 全域贴着专家）；非对称图显示 distribution shift 方向性——math 是"易评估难迁移"的单向领域。v1 α_k（修 demo1 per-token accept rate 测量 bug）+ v2（共享 vocab_mapping 去混杂）今晚 SLURM 自动跑完。**

## 主结果：4 张图的故事

### 图 1 `matrix.png` — 6×5 主矩阵

```
train\eval     chat    code    cs      finance  math
chat           2.33    2.02    2.14    2.16     2.49
code           1.79    2.49    1.85    1.85     2.31
commonsense    2.07    1.84    2.30    2.00     2.06
finance        2.15    2.11    2.08    2.29     2.55
math           1.58    1.90    1.68    1.66     3.24   ← 最极端
mixed          2.28    2.42    2.26    2.27     3.10   ← 最通用
```

**怎么读**：
- 每一列的最大值基本都在对角线 → "同领域训的 draft 在这个领域最厉害" 成立
- math 列最高（所有 train 行在 math 上 accept_length 都 ≥ 1.66，最高 3.24）→ **math 文本最"可预测"**（数字/公式重复模式强），任何 draft 都能蹭到便宜
- mixed 行 2.26~3.10 接近对角线 → **部署时不知道用户是什么领域，就用 mixed**

### 图 2 `diag_vs_offdiag.png` — specialist 效应有多强

| specialist | in-domain | cross-domain 均值 | 特化率 |
|---|---|---|---|
| math | 3.24 | 1.70 | **+90% 最狠** |
| code | 2.49 | 1.95 | +28% |
| commonsense | 2.30 | 1.99 | +16% |
| chat | 2.33 | 2.20 | +6% |
| finance | 2.29 | 2.22 | +3% |

**启示**：math/code 训 specialist 性价比高（+28~90% 加速）；chat/finance specialist 几乎白训（diff 只有 3~6%，因为这两类文本本身就多样，specialist 没真正学到"窄分布"）。

### 图 3 `convergence_curves.png` — 训练质量佐证

30 个 (train, eval) 小图都在 step ~12500（4 epoch）已 plateau；final (step 18750) 与 peak 差 ≤1.15%。**训 6 epoch 合适，既没欠训也没过拟合。**

### 图 4 `asymmetry.png` — 最有意思的发现

M[A→B] − M[B→A]，也就是"用 A 训、测 B" 减 "用 B 训、测 A"。

- **math 行全负 (-0.38 ~ -0.91)**，**math 列全正 (+0.38 ~ +0.91)**
  - 翻译："用 math 训 draft，在别的领域表现差很多；但任何 draft 放到 math 上测，都不输多少"
  - 结论：**math 是单向领域——容易被 accept，但难泛化出去**
- 其他领域之间对称性较好（±0.25 内）
  - 翻译：chat↔finance 这种之间，无论谁训谁测大致对等
- chat↔math (+0.91) 和 finance↔math (+0.89) 是两个最强非对称信号

**对研究的启示**：distribution shift 不是"两个领域相互远"这么简单，**有明确方向**——"训练领域越窄，泛化越差；测试领域越结构化（像 math），越容易被任何 draft 打中"。

## 数据集的坑（值得记录）

1. **onlinesd 数据集的 merged 训练 jsonl 只有 user prompt，没 assistant turn**。数据集名字里的 "online SD" 是指 response 应该运行时在线生成。我们必须先用 Qwen3-4B 离线 greedy 补齐 assistant，否则 `loss_mask` 全零、训练 loss=0 学不到东西。这个坑我们第一次踩坑花了 14h 才发现（第一版训练全 loss=0 但没检查 log），已写进 `EXPERIMENT_PLAN.md` §16 事故记录防止以后再踩。

2. **SpecForge 默认 per-run vocab_mapping**：每个 specialist 用自己训练数据的 top-32000 target token 作 draft 输出空间。math specialist 的 token 子集不覆盖 chat 高频词 → math→chat 的 accept_length 被**能力 + vocab 覆盖**双重压低。**v2 实验就是去掉这个混杂**：用 mixed 数据预生成一份共享 vocab mapping 给所有 6 个 run。如果 v2 的 math→chat 比 v1 抬升很多，说明之前 math specialist 的跨域差一部分是 vocab 问题不是能力问题；如果一样低，说明是真能力差。

## 正在后台跑的对照实验（~20h SLURM 自动串）

```
gpuh2002 NOW:  v1 α_k         (2.7h)  ← 修 demo1 `train/acc_k` bug
gpuh2001 Q:    v2 retrain × 6 (14h)  ← 共享 vocab，对照
gpuh2002 Q:    v2 bench       (3.5h)
               v2 α_k         (2.7h)
```

明早看：
1. v1 α_k 3 列数字（per-token accept rate 的"修好版"）和 bench accept_length 的一致性
2. v2 matrix 是否与 v1 方向一致（结论稳）+ v2 非对角线是否普遍高于 v1（说明 v1 的低非对角有 vocab 混杂成分）

## 当前可展示的文件

```
experiments/draft-demo2/figures_v1/
├── matrix.png              ★ 主交付 6×5 heatmap
├── matrix.csv
├── diag_vs_offdiag.png     ★ specialist 效应强度
├── asymmetry.png           ★ 非对称发现
├── convergence_curves.png  ★ 训练质量佐证
├── convergence_curves.csv
└── convergence_summary.csv   每 cell 的 peak/final 对比表
```

完整设计 + 事故记录 + runbook 见 `EXPERIMENT_PLAN.md`；快速入门见 `README.md`。

## 给师兄邮件版（直接复制）

---
Subject: demo2 初版结果

师兄：

Qwen3-4B 上训了 6 个 EAGLE3 draft（5 个单领域专家：chat/code/commonsense/finance/math，再加 1 个混合数据训的 mixed），在 5 个领域测试集各跑一遍，产出 6×5 accept_length 矩阵：

1. **specialist 效应成立**：in-domain 对角线平均 2.53，跨领域平均 2.01（+26%）
2. **math 最极端**：in-domain 3.24 vs 跨领域 1.70（差距 +90%）—— math 数据特别"窄"，训出来的 draft 很强但迁移差
3. **mixed 最稳定**：2.26-3.10 几乎贴着每个领域的 specialist 对角线 —— 部署用 mixed 最安全
4. **non-symmetry**：最意外的发现是 math 是"单向"领域：任何 draft 在 math 上测都不错（math 列全正偏移），但 math-trained draft 在别处表现很差（math 行全负偏移）
5. **训练收敛**：6 epoch plateau，final 与 peak 差 ≤1.15%

今晚还在跑两组对照：(a) v1 α_k 修 demo1 per-token accept rate 测量 bug；(b) v2 retrain 用共享 vocab_mapping 消除 specialist 自带 vocab 的混杂。~20h 后出结果，明早给您发完整对比。

主图 4 张（附件）：matrix.png / diag_vs_offdiag.png / asymmetry.png / convergence_curves.png
---
