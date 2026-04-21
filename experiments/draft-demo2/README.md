# draft-demo2: Unified Experiment README (v1 published, v2 running, mix_no_math planned)

## 1) Overview

一句话：本实验用 onlinesd 做 EAGLE3 draft 的 domain distribution-shift 系统评估，并用离线 α_k 修复 demo1 `train/acc_k` 的三重错位。

本次交付目标：

1. 交付 `accept_length` 分布迁移矩阵：
   - **6×5** = 6 个训练模型（chat/code/commonsense/finance/math/mixed）× 5 个评估域
   - **7×5** = 在上面基础上再加 1 行 `mix_no_math`（仍然是同样 5 个评估域）
2. 交付可信 `per_token_accept_rate`（离线 α_k），替代 demo1 里不对齐的 `train/acc_k` 读数。

---

## 2) 当前进度（2026-04-21 晚）

### v1（realistic, per-run vocab）

已完成并出图（`figures_v1/`）：
- matrix
- diag_vs_offdiag
- asymmetry
- convergence
- per_token_accept_rate
- vocab_coverage_matrix

### v2（controlled, shared vocab，F5 后 retrain）

- 共享 vocab mapping 已准备完成。
- retrain 正在串行（gpuh2002），预计明早跑完。
- 后续顺序：`bench_all_ckpts_v2` → `α_k_v2`。

### mix_no_math

- 当前状态：计划中。
- 执行策略：v2 全部跑完后，追加约 4.3h 的单次消融（train + bench + α_k）。

---

## 3) 核心发现（v1 阶段）

1. specialist 效应强弱分层明显：**math +90%** 最强；chat/finance 仅 **+3~6%**，收益接近白训。  
2. mixed 是通用部署 sweet spot：各列大致在 **2.26~3.10**，总体贴近对角线表现。  
3. math 呈现“单向领域”特征：任何 draft 到 math 列都不低（≥1.66），但 math specialist 外溢最差。  
4. 跨域掉分可分解为：约 **25~40% vocab coverage** + **60~75% capability gap**（由 vocab_coverage_matrix 量化）。  
5. `per_token_accept_rate`（α_k uncond）修复了 demo1 的统计错位：chat→chat 从“0.72 过高平顶”回到“约 0.61 起步、随 k 缓降”的合理形态。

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

### 动机（直白版）

你要回答的问题就是：

> “math 看起来最好。那如果把 mixed 训练集里的 math 去掉，会怎么样？”

对应到实验就是比较两行：
- `mixed`（包含 math 子集）
- `mix_no_math`（不含 math 子集）

重点看它们在 **math 列** 的差值。

### 数据与对称性

- 数据组成：`chat + code + commonsense + finance`，各 `12.5K`，合计 `50K`。
- 与 specialist/mixed 在样本数与训练配置上保持 compute 对称。

### vocab mapping 策略

- 使用 v2 的 shared mapping（5 域 shared，包含 math 的那份），确保与 v2 `mixed` 可直接比较。

### 预算

- train 一次：约 `2.3h`
- bench：约 `1h`
- α_k：约 `1h`
- 总计：约 `4.3h`

### 先验预测

- `mix_no_math → math` 预计从 `3.10` 降至约 `2.4~2.5`。
- 其它列预计与 `mixed` 接近。

若该预测成立，可支持结论：mixed 对 math 的额外优势主要来自“看过 math 数据”，而非“多域混合的通用神效应”。

### 读图方式（避免歧义）

- 列数一直是 5（chat/code/commonsense/finance/math 这 5 个 eval 域）。
- 行数代表“训练出来的 draft 模型个数”：
  - 先跑完 v1/v2 常规模型时是 6 行；
  - 再补跑 `mix_no_math` 后就变 7 行。
- 这个消融最关键只看一件事：
  - `mixed → math` 和 `mix_no_math → math` 谁高、差多少。
- 其它列用于验证“去掉 math 后，非 math 领域是否基本不受影响”。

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

---

## 8) Metrics & Analysis

1. `accept_length`（主指标）
   - 来自 bench，是真实推理口径，作为 AL 的 ground truth。

2. `per_token_accept_rate`（`alpha_k_uncond`）
   - 修复 demo1 的统计错位后，用于可信地观察每个 k 的匹配率衰减。

3. `alpha_k_cond_tf`
   - teacher-forced 条件上界。

4. `alpha_k_cond_fr_parallel`
   - seq-parallel free-run surrogate（非严格单 anchor 链）。

5. `theoretical_accept_length` vs `bench accept_length`
   - 用于 sanity check 理论值和实测值是否一致。

6. `vocab_coverage_matrix`
   - 独立 CPU 分析，把“token 不覆盖”与“建模能力差”拆开看。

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
