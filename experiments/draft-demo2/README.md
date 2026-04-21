# draft-demo2: EAGLE3 Draft Distribution-Shift Matrix

**Quick-start read.** 完整设计见 [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)，师兄汇报版见 [`ADVISOR_REPORT.md`](ADVISOR_REPORT.md)。

## 目标

1. 用 onlinesd 5 个 domain 训 5 specialist + 1 mixed，在 5 eval domain 上
   建 **6×5 accept_length matrix**，量化 EAGLE3 draft 的 domain distribution shift。
2. 用离线 α_k 脚本修 demo1 `train/acc_k` 的三重错位
   （训练数据 / 训练时 / teacher-forced），产出**可信的 per-token accept rate**。

## 现状（2026-04-21）

**v1（realistic，per-run vocab_mapping）**：
| 产物 | 状态 | 位置 |
|---|---|---|
| 6×5 accept_length matrix | ✅ 出完 | `figures_v1/matrix.png` `figures_v1/matrix.csv` |
| specialist diag vs off-diag | ✅ 出完 | `figures_v1/diag_vs_offdiag.png` |
| 非对称性 M[A→B]−M[B→A] | ✅ 出完 | `figures_v1/asymmetry.png` |
| 训练收敛曲线 (6×5×6 = 180 cells) | ✅ 出完 | `figures_v1/convergence_curves.png` + `.csv` |
| α_k（三列指标） | 🏃 job 74019 R on gpuh2002，~2.7h | 跑完在 `results_v1/alpha_k/*.json` |

**v2（controlled，共享 vocab_mapping，用于干净对照）**：
| 产物 | 状态 |
|---|---|
| F5 prep (共享 d2t/t2d) | ✅ 完（job 74017，6 文件 size 一致） |
| retrain × 6 | ⏳ job 74021-74026 PD on gpuh2001，~14h（等 jhli 释放节点） |
| v2 bench_all_ckpts | ⏳ job 74033 PD 等 74032 rename |
| v2 α_k | ⏳ job 74034 PD 等 74033 |

## 目录

```
experiments/draft-demo2/
├── README.md                          # 本文件
├── EXPERIMENT_PLAN.md                 # 完整设计 + runbook + 事故日志
│
├── prepare_data.py                    # 数据准备：onlinesd → 50K/domain jsonl + eval split
├── generate_responses.py              # 单 GPU sglang offline Engine worker
├── generate_responses.sh              # 8-GPU driver（smoke 5K or full 50K）
├── prepare_shared_vocab_mapping.py    # [F5] 共享 vocab_mapping 预生成（消除 per-run 偏差）
│
├── preflight.sh                       # 无 GPU 检查（12 jsonl + benchmarker + schema）
│
├── train.sh                           # 全量训练（每域 50K × 6 epoch，FSDP 8 GPU）
├── train_smoke.sh                     # 冒烟训练（5K × 3 epoch，验证 pipeline）
│
├── bench_matrix.sh                    # 6×5 bench，仅 final ckpt（30 cells）
├── bench_all_ckpts.sh                 # 6×6×5 bench，所有 epoch（180 cells，收敛曲线用）
├── eval_alpha.sh                      # 30 cell 离线 α_k（3 个指标并列）
│
├── analysis/
│   ├── eval_per_token_accept.py       # α_k 核心脚本（seq-parallel TTT，trainer-faithful）
│   ├── build_matrix.py                # matrix.png + matrix.csv
│   ├── diag_vs_offdiag.py             # diag_vs_offdiag.png + asymmetry.png
│   ├── convergence_curves.py          # 6×5 小图收敛曲线
│   └── alpha_k_analysis.py            # α_k 曲线 + 95% CI + sanity csv
│
├── checkpoints/<domain>/epoch_*_step_*/    # 训出的 ckpt（6 × 6 = 36 目录）
├── results/
│   ├── matrix/                        # 30-cell bench
│   ├── matrix-all/                    # 180-cell bench
│   └── alpha_k/                       # 30-cell α_k json
├── figures/                           # 所有出图 + csv
└── logs/                              # SLURM + 各 job 日志
```

## 跑一遍（端到端，从干净 repo 开始）

所有命令从 `SpecForge/` 仓库根目录执行。节点：`gpuh2001` 训练、`gpuh2002` 生成/bench/α_k（可以 `sbatch -w <node>` 覆盖）。

```bash
# --- Step 0: 数据准备（登录节点，5-10 min） ---
export HF_ENDPOINT=https://hf-mirror.com
python experiments/draft-demo2/prepare_data.py
bash experiments/draft-demo2/preflight.sh

# --- Step 1: target 预生成 assistant response（gpuh2002，~56 min） ---
# onlinesd 原 merged/ 里只有 user prompt，必须先用 Qwen3-4B greedy
# 离线补 response 才能训（否则 loss=0）
sbatch experiments/draft-demo2/generate_responses.sh full

# --- Step 1.5: [F5 可选] 共享 vocab_mapping（消除 per-run 偏差） ---
# 见 EXPERIMENT_PLAN.md §20。注意：specforge 导入链需要 CUDA 初始化，
# login 节点跑会炸；必须 sbatch 到 GPU 节点。
sbatch experiments/draft-demo2/prepare_shared_vocab_mapping.sh
# （或 sbatch -w gpuh2001 ... 指定节点）

# --- Step 2: 训练 6 domain（gpuh2001，单节点 ~14h 串行 / 双节点 ~7h） ---
for d in chat code commonsense finance math mixed; do
    sbatch experiments/draft-demo2/train.sh $d
done

# --- Step 3: bench（gpuh2002，~3-4h all-ckpts / ~1.5h 仅 final） ---
sbatch experiments/draft-demo2/bench_all_ckpts.sh        # 180 cells（含收敛曲线）
# 或 sbatch experiments/draft-demo2/bench_matrix.sh      # 30 cells（只 final）

# --- Step 4: α_k（gpuh2002，~2.7h） ---
sbatch experiments/draft-demo2/eval_alpha.sh

# --- Step 5: 出图 + sanity（登录节点，5 min） ---
# 从 all-ckpts 拷 final 到 matrix/ 供 build_matrix 识别
mkdir -p experiments/draft-demo2/results/matrix
for d in chat code commonsense finance math mixed; do
    last=$(ls experiments/draft-demo2/results/matrix-all/train_${d}_epoch_*_results_*.jsonl | sort -V | tail -1)
    cp "$last" "experiments/draft-demo2/results/matrix/train_${d}_results_final.jsonl"
done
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
```

## 关键知识点（新手入坑必读）

1. **onlinesd 的坑**：`merged/*_train_shuffled.jsonl` **只含 user prompt**（数据集是为 "online SD" 设计，response 预期运行时生成）。必须用 `generate_responses.sh` 离线补 target greedy response，否则 `loss_mask` 全 0、训练 `loss=0.00` 学不到。

2. **α_k 三列指标**（`eval_per_token_accept.py` 输出）：
   - `alpha_k_uncond`：trainer `acc_k` 口径（分母 `loss_mask.sum()`，分子 `pred==gold & position_mask`）。**直接对标 demo1 `train/acc_i`，修复三重错位。**
   - `alpha_k_cond_tf`：teacher-forced 上界——同一次 forward 里累积 still-correct 的条件概率。
   - `alpha_k_cond_fr_parallel`：free-run 代理——draft 的 argmax 回灌 input_ids，但**同一 sequence 内位置跨步共享 attention**，与 sglang 单 anchor 链不完全等价（记为 surrogate，见 `EXPERIMENT_PLAN.md` §19.3）。
   - `bench accept_length` 始终是 real-AL 的 ground truth。

3. **节点分配**：
   - `train.sh` / `train_smoke.sh` → `gpuh2001`（写死 `#SBATCH --nodelist`）
   - `generate_responses.sh` / `bench_*.sh` / `eval_alpha.sh` → `gpuh2002`
   - 全部 `72 CPU / 1000G`（允许和其他 user 共占 gpuh2001/2002）
   - 想换节点：`sbatch -w <node>` 覆盖

4. **HF 镜像 + 离线**：计算节点无外网 DNS，所有 sbatch 脚本都 `export HF_HUB_OFFLINE=1` 强制吃本地缓存。demo1 已把 Qwen3-4B 下到 `~/.cache/huggingface/`，无需重下。

5. **ckpt 命名不规则**：`epoch_<e>_step_<s>` 里 step 可能略小于 18750（`chat` 是 18744，因 `prepare_data.py` 过滤了 9 行 schema-invalid 行 → 49991/16 = 3124 步/epoch）。`bench_all_ckpts.sh` / `find_final_ckpt` 都用 `ls epoch_*_step_* | sort -V | tail -1`，不硬编码。

## 碰到问题怎么 debug

| 症状 | 先看 |
|---|---|
| 训练 loss=0 / acc=0 | `grep "acc=" logs/train_*.log` — 若全程 0，数据没 assistant turn（回头跑 `generate_responses.sh`） |
| bench accept_length ≈ 1.0 | ckpt 没训出来 OR ckpt 加载失败（`grep WARN logs/bench_train_*.log`） |
| α_k cell 秒挂 | `tail -80 logs/alpha_*__*.log`——通常是 HF DNS / backend 问题 |
| 某个 ckpt 少了 | `find_final_ckpt` 自动挑最新；硬编码 step 号会误报（fixed commit `89de49c`） |
| 结果数差一位 | 可能是 vocab mapping 不一致（draft vocab 32000 vs target 151936）。α_k 里 `pred` 必须跟 `target[..., draft.t2d].argmax` 比，不能跟 `target.argmax` 直接比（fixed commit `e131d76`） |

完整事故记录看 `EXPERIMENT_PLAN.md` §16、§18、§19（按时间倒序）。

## Follow-up 状态（EXPERIMENT_PLAN §19.6 / §20）

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| F1 | 严格 `cond_fr_chain`（批维并行单 anchor） | 未做 | surrogate 跨位置 attention 有轻度污染；`fr_parallel vs bench` > 15% 时再做 |
| F2 | `generate_responses.py` id=None / int id 断点续跑保护 | ✅ 已做 | `already_done_ids` 接受 str / int，统一转 str 规范化 |
| F3 | `generate_responses.py` prompt fallback 对齐 onlinesd benchmarker | ✅ 已做 | 抽 `_extract_user_prompt` helper 共用 |
| F4 | `bench_all_ckpts.sh` 失败 cell 汇总 | ✅ 已做 | `if python ... ; then ... else ...` + `logs/bench_all_ckpts_failures.log`（每次开跑 truncate）+ 结尾 `expected/done/failed` 三元 |
| F5 | 共享 vocab_mapping（`prepare_shared_vocab_mapping.py`） | ✅ 已做 helper | 启用要 retrain 一次；用于产出"去 per-run vocab 混杂"的 **v2** matrix |
| F6 | 多 seed（3 seed）方差 | 未做 | 12 个额外 run × ~2.3h ≈ 28h |

v1 vs v2 产物命名（启用 F5 后）：
- **v1** = realistic pipeline，每个 specialist 用自己 top-32000 vocab（当前主 matrix）
- **v2** = controlled，所有 specialist 共享 mixed top-32000 vocab（F5 后 retrain 的对照）

v1 已 publishable，v2 作对照实验强化"distribution shift"归因（不是 vocab 覆盖造成的偏差）。
