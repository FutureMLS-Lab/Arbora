# draft-demo2 进度（2026-04-21）

## 一句话汇报

> **Qwen3-4B 的 EAGLE3 draft 跨 6 个 onlinesd domain 训练完成，6×5 accept_length matrix 已出：对角线均值 2.70 vs 非对角均值 2.09 (+29%)，math specialist 最窄 (对角 3.24 vs 非对角 1.70)、mixed 最泛化 (2.26~3.10)、M[A→B]−M[B→A] 显示 distribution shift 非对称；v1 α_k（修 demo1 per-token accept rate）+ v2（共享 vocab_mapping 去 per-run 偏差）正在 gpuh2001/2002 自动串行，~20h 后出对照结果。**

## 已交付（可展示）

| 图 | 结论 | 文件 |
|---|---|---|
| **`matrix.png`** 6×5 accept_length 热力图 | 主交付：对角线显著高于非对角，math/code/commonsense specialist 效应强；finance/chat 效应弱 | `experiments/draft-demo2/figures_v1/matrix.png` |
| **`diag_vs_offdiag.png`** specialist 对角 vs 同行非对角均值 | 量化特异化：math +90%, code +28%, chat/finance 微弱 | 同目录 |
| **`asymmetry.png`** M[A→B]−M[B→A] 非对称性 | math 行全负、math 列全正 → "math 难泛化出去，但容易被泛化到"；finance↔math 单向优势 +0.89 | 同目录 |
| **`convergence_curves.png`** 6×5 小图收敛曲线 | 训练 6 epoch 全部收敛，final 与 peak 差 ≤1.15% → 不欠训也不过拟合 | 同目录 |
| **`matrix.csv` / `convergence_summary.csv`** | 数字表 | 同目录 |

## 进行中（~20h 自动跑完）

| job | 目的 | ETA |
|---|---|---|
| **74019** v1 α_k (gpuh2002 R) | 修 demo1 `train/acc_k` 三重错位，在 eval split + `.eval()` 模式 + free-run chain 上测真实 per-token accept rate | ~2.7h |
| **74021-74026** v2 retrain × 6 (gpuh2001 Q) | F5 共享 vocab_mapping 去掉 specialist 自带 d2t 对跨 domain eval 的覆盖偏差，作为干净对照 | ~14h |
| **74033-74034** v2 bench + v2 α_k (gpuh2002 Q) | 新 ckpts 的 180-cell matrix + 30-cell α_k | +6h |

## 数据集陷阱与修复（记录）

1. **onlinesd merged 训练 jsonl 只有 user prompt，没 assistant turn** —— 原数据集是为 "online speculative decoding" 设计（response 运行时生成）。必须用 Qwen3-4B 离线 greedy 补齐 assistant，否则 `loss_mask` 全零、训练 loss=0.00 学不到。
2. **Per-run vocab_mapping** —— 每个 specialist 用自己训练数据的 top-32000 target token，math specialist 的 `d2t` 可能不覆盖 chat 高频 token，跨 domain eval 会被 vocab coverage 双重压低。v2 用 mixed data 预生成共享 mapping 消除这个混杂。
3. **计算节点无外网 DNS** —— sglang 启动会 retry `hf-mirror.com` 卡死；所有 SBATCH 脚本强制 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。

## v1 vs v2 命名约定

- **v1**：realistic pipeline（per-run vocab_mapping）。当前主结果。Publishable。
- **v2**：controlled（共享 vocab_mapping）。对照实验强化"distribution shift 不是 vocab coverage 造成"的归因。

两版**独立目录独立命名**，数字不直接并表：v1 vs v2 比的是"效应方向一致性"（对角 > 非对角应两版都成立；v2 非对角应普遍 ≥ v1 非对角）。

## 怎么给师兄看（5 分钟）

1. 开 `figures_v1/matrix.png` → 讲 6×5 heatmap 主结论
2. 开 `figures_v1/diag_vs_offdiag.png` → specialist 效应强弱谱
3. 开 `figures_v1/asymmetry.png` → 最意外的发现（math 的"不对称"）
4. 开 `figures_v1/convergence_curves.png` → 训练质量佐证
5. 口头补充：v1 α_k 今晚跑完；v2 对照实验 20h 内出结果

## 已知 caveat（解读时声明）

1. 单 seed (seed=42)——bootstrap CI 做到 cell 级，但未做 3-seed 方差（F6 follow-up）
2. commonsense 是 MCQ，回答短，accept_length 天花板低（per-column normalize 时注意）
3. finance 单源 Finance Alpaca，对角线可能有过拟合成分
4. α_k `cond_fr_parallel` 是 sequence-parallel 代理（见 plan §19.3），bench AL 仍是 real-AL ground truth

完整设计文档见 `experiments/draft-demo2/EXPERIMENT_PLAN.md`，快速入门见 `README.md`。
