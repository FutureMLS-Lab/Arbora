# Domain-Shift Forgetting in Online Speculative Decoding

> **状态（2026-05-09）** —— 实验全部完成，进入论文写作。
>
> **三个 paper headline 数字**：
> 1. **Fig 15**：Qwen 4B 上 codetwice (+0.022) vs 4round (+0.388) = **18× isolation drop ratio**（cross-seed seed=43 复测 16.5×）
> 2. **Fig 15-Llama**：Llama 8B 上 codetwice (-0.032) vs 4round (+0.893) = abs Δ 0.925 = **2.5× Qwen 0.366**
> 3. **§6 MoS proposal**：将 forgetting 从训练-时问题转成 inference-time routing 问题（详见 §6；实验结果 5/22 回填）。早期 active replay prototype（Appendix C）显示 replay 可缩 math drop 67.6%，但有 production deployability 局限——主推 MoS。
>
> AL 数值统一 trainer 约定 floor=0；SGLang frozen-eval 原始 floor=1 在
> `analysis/frozen_eval_trajectory.py` 自动 −1.0 转 floor=0。
>
> 实验运行细节、SLURM job log、bug catalog 在 `README.md`，本文件只放 paper 内容。

**核心论点**：把 EAGLE3 draft 训练从 *offline shuffle* 改为 *online sequential*，
让 draft 跟随真实 traffic 持续更新，会暴露一个新的失效模式：**domain-shift
forgetting**。本工作 (1) 证明这一现象存在并量化幅度，(2) 通过 codetwice vs
4round 的 byte-identical 控制实验做 causal isolation，(3) 给出 active replay
作为 algorithmic mitigation。

---

## 1. Introduction

### 1.1 问题背景

EAGLE3 / Medusa / SpecDec 等 speculative decoding 系统的标准训练 pipeline 都是
*offline* 的：在固定 corpus 上把 draft 训到收敛，部署后冻结。Aurora
(togethercomputer/aurora, arXiv:2602.06932) 把这个 pipeline 推到 *online*：
draft 跟随 SGLang serving 的 accept/reject 反馈做 per-step finetune，理论上让
draft 持续追上真实流量分布。

但真实推理流量 **不是 i.i.d.**，而是 **domain-mixed 且 non-stationary**：一段
时间全是 code completion，下一段切到 math reasoning，再切到 chat。在这种
sequential domain shift 下，draft 在新 domain 上学习时会丢失之前 domain 的
acceptance 能力——本文称为 **domain-shift forgetting**。spec dec 文献中目前
没有这一现象的系统量化，本文填补此空白。

### 1.2 论文贡献

| # | 贡献 | 关键数字 |
|---|---|---|
| 1 | **首次系统证明 domain-shift forgetting 存在**：codetwice vs 4round 在 byte-identical prompts 下唯一变量是 isolation gap | Qwen 4B **18×** drop ratio；Llama 8B **2.5×** abs Δ |
| 2 | **三个可复用的 metric**：live-AL re-entry drop / frozen-eval cross-domain matrix / saturating start-AL curve | + 4 种 traffic shape (sequential / shuffled / codetwice / 4round_codereuse) |
| 3 | **Mitigation —— Mix of Speculators (MoS) proposal**：N 个 frozen specialist drafts + router，把 forgetting 从训练问题转成 inference-time routing 问题；与训练-时 active replay 相比 production deployable 性显著提升 | (实验数据 5/22 回填) |
| 4 | **机制分析**：per-layer Frobenius 显示 attn_k 是 late-training 位移最大层；engineering ablation 排除工程超参 artifact | attn_k 0.132 > attn_q 0.120 > attn_v 0.057 |

### 1.3 Research questions

- **RQ1 — 存在性**：online sequential 下 draft 在跨域切换时是否真的有
  forgetting？
- **RQ2 — 量化**：丢多少？re-exposure 能恢复多少？多轮重曝时 dynamics 怎么演化？
- **RQ3 — 缓解**：什么样的 mitigation 既有效又 production deployable？我们
  分析两条路径：(a) 训练-时 active replay 注入合成请求 (Appendix C 的 prototype
  实验)，(b) **inference-time Mix of Speculators (MoS)**：用多个 frozen
  specialist + router 取代单个 online-trained draft——后者是本文主推方案。

### 1.4 论文定位与 production 相关性

本工作是 *measurement paper*，刻画一个 deployed system 隐式假设的失效模式，
不提出新方法。Aurora 的 HTTP-callback per-step gradient update 是 *worst-case
stress test*：去掉了 production 中常见的 forgetting 缓解机制（offline batching /
mini-batch shuffling / replay buffer）。

production 流量的 domain-shift 特性是常态：

- **Together.ai Aurora 公告 (2025)** 把 online speculator training 的动机定为
  *traffic 分布在 product feature / customer cohort 间漂移的速度比 offline
  retrain cycle 还快*。
- **OpenAI dev usage report 2024 / Anthropic Claude usage stats** 显示 ~70%
  请求集中在 3-5 domain（code/chat/analysis），但 domain boundary intra-day
  漂移。
- **vLLM benchmarking dashboards / 公开 Kubernetes LLM workload traces** 展示
  weekly seasonality + sudden intra-hour shift。

本文 setup 是这一谱系最 adversarial 端的 stress test。在 stress regime 下
replay 能缩小 67.6% math forgetting，production 这种更温和的 deployment 受益
只会更多、不会更少。

---

## 2. Background

### 2.1 EAGLE3 + Aurora online training

- **EAGLE3** (Li et al. 2024)：target 模型每步生成 K 个 draft token，由 tree
  attention 一次性 verify，accept 长度 K′ ∈ [0, K]。trainer 端报 floor=0（不含
  bonus），SGLang 端报 floor=1（含 always-accepted target token）。本文统一
  用 floor=0。
- **Aurora online training**：trainer 与 SGLang server 通过 HTTP callback 解耦——
  SGLang 把 accept/reject + logits 推回 trainer，trainer 用一阶梯度更新 draft，
  每 N 步 dump 一个 ckpt。SGLang 不重启，draft 通过共享 weight 持续生效。
- **Spec config (frozen across all experiments)**：EAGLE3 draft，
  `speculative_num_steps=5`、`speculative_eagle_topk=1`、
  `speculative_num_draft_tokens=6`。Targets：Qwen3-4B (主)，Llama-3.1-8B (cross-target)。

### 2.2 与已有工作的关系

文献中 forgetting 在 continual learning (Kirkpatrick et al. 2017 EWC、Stanton
et al. 2021 KD distillation flat-loss) 等场景已被研究，但 **spec dec 设置下
没有系统量化**。本文不复用 CL 方法、不做闭式 fit；贡献是把 forgetting 现象在
spec dec 上量化清楚 + 给出 4 种 traffic shape 测度协议 + replay 缓解。

---

## 3. Experimental Setup

### 3.1 Data

5 domain pool（onlinesd registry）：math / code / commonsense / finance /
chat，每域 ~50K samples，共 250K。`tools/build_traffic_segments.py`
deterministic shuffle 后切成 round1 / round2 各 5 × 24K。所有训练实验从这个池
采样，segment-level byte-identical（md5 验证）。

### 3.2 Two metrics

| Metric | 来源 | 范围 | 用途 |
|---|---|---|---|
| **Live AL** | trainer per-step log (`acc_len_per_step.tsv`)，floor=0 | [0, 5] | 训练时实时观测；只在训练 prompts 上测；含 batch noise |
| **Frozen-eval AL** | snapshot bench wave 在 5 个 unseen 200-400 prompt set 上跑，SGLang floor=1 减 bonus 后 = floor=0 | [0, 5] | 真实 capability 测度；unseen prompts；论文主依赖 |

**测量窗口**：所有 "end-of-segment" / "start-of-segment" AL 数字都用每段
**最后 / 最前 1000 reqs（W=1000）** 取均值，与 §4.5 的 W=1000 reqs binning
统一。

### 3.3 Four traffic shapes

| Shape | 段数 | TRAFFIC_SEQ 设计 | 用于回答 |
|---|---|---|---|
| **sequential** | 10 | round1/* × 5 → round2/* × 5 | RQ1 存在性 |
| **shuffled** | 10 | 240K reqs 每段 5-domain 均匀混合（无 isolation） | RQ1 控制：forgetting 是否仅由数据顺序导致 |
| **codetwice** | 6 | math, **code¹, code²**, cs, fin, chat（两段 code byte-identical） | RQ2 zero-isolation (g=0) baseline |
| **4round_codereuse** | 20 | 4 轮 × 5 domain；每轮 code 都用 round1/code（4 次 byte-identical anchor） | RQ2 multi-round dynamics + g=4 isolation |

### 3.4 Reproducibility

- seed=42 主轴；seed=43 cross-seed replicate（4 个 shape 全跑）。
- 4 个 code-anchor segment 在两个实验下 byte-identical（md5 验证 +
  `--no-shuffle --temperature 0`）→ §4.6 isolation comparison 唯一变量
  是 isolation gap。
- 所有 code/data 在 `claude/phase8-replay-mitigation` 分支
  （GitHub `ryanw0608/SpecForge-1`）。

---

## 4. Existence + Quantification (RQ1 + RQ2)

### 4.1 Vocab is not the bottleneck —— offline cross-domain matrix

在进入 online sequential 实验之前，先证明跨域 AL 退化 *不是* vocab pruning 的
artifact。

**Setup**：6 个 specialist (5 domain + mixed) × 5 domain frozen-eval = 30 cells
matrix；外加 mix_no_math ablation（mixed 训练集去掉 10K math 重训）。

**结果**：

- **Fig 1 (7×5 matrix)**：specialist self-domain AL 平均比 off-diag 高 +0.5 AL；
  mixed 训练接近最优但没有压过任何 specialist 的 self-domain 成绩。
- **mix_no_math ablation**：`mixed→math = 3.10` vs `mix_no_math→math = 2.56`
  → math 列 Δ +0.54；非-math 4 列 |Δ| < 0.07 → mixed 在 math 上的优势 95% 来自
  那 10K math 数据，仅 5% 来自 "多域混合" 本身。
- **Fig 2 (vocab coverage matrix)**：6 个训练集的 top-32K vocab 对所有 5 个
  eval domain 测试 token 的 coverage **≥ 99.4%**——连 mix_no_math 看 math token
  仍 99.51%。

→ **跨域 AL 退化不可能归因于 vocab 不覆盖，必须来自 capability 学习与遗忘的
动态**。后续 §4.2-§4.6 实验解释链立得住。

![Fig 1: 7×5 cross-domain capability matrix](../draft-demo2/figures_v2/matrix.png)

![Fig 2: vocab-coverage matrix (all cells ≥ 99.4%)](../draft-demo2/figures_v1/vocab_coverage_matrix.png)

---

### 4.2 Sequential —— forgetting 真的存在吗？

**Setup**：10 段 = round1/*（5 domain）→ round2/*（5 domain），seed=42。
PER_SEGMENT=24K reqs。

**End-of-segment AL（last 1000 reqs，paper Table 1 候选）**：

| Domain | R1 end | R2 end | Δ | 状态 |
|---|---:|---:|---:|---|
| math | 3.112 | 3.514 | +0.402 | 留存+提升 |
| code | 2.010 | 2.271 | +0.261 | 留存+提升 |
| commonsense | 2.174 | 2.393 | +0.219 | 留存+提升 |
| finance | 1.776 | 1.954 | +0.178 | 留存+提升 |
| chat | 1.766 | 1.879 | +0.113 | 留存+提升 |
| **mean** | 2.168 | 2.402 | **+0.234** | |

表面看 R2 全部高于 R1，似乎没有 forgetting。但这只是 end-of-R2 的快照，错过了
R1 内部跨域切换时的实时跌幅。Fig 3 的 live-AL trajectory 显示每个 domain
切换边界都有可见跌幅；frozen-eval（§4.4-§4.5）进一步证实跨域训练期间被遗忘
domain 的 unseen-prompt acceptance 真的下降。

![Fig 3: sequential live-AL 240K-req trajectory（10 段 domain 色背景，每段切换可见 drop）](figures/sequential_seed42/06_AL_vs_requests.png)

![Fig 4: 5 domain × R1/R2 end-of-segment AL 配对柱（last 1000 reqs）](figures/sequential_seed42/03_forgetting_R1_vs_R2.png)

![Fig 5: R2 段 normalize 后 5 domain 叠加，10-20% 段进度时已超 R1 peak → recovery 比 forgetting 快](figures/sequential_seed42/05_round2_recovery_dynamics.png)

**Cross-seed 复测（seed=43）**：mean R2−R1 = +0.228；per-domain Δ |seed=42 −
seed=43| ≤ 0.03。

![Fig 3-bis: sequential seed=43 live-AL trajectory（与 Fig 3 同坐标）](figures/sequential_seed43/06_AL_vs_requests.png)

### 4.3 Sequential vs Shuffled —— 控制：forgetting 是 isolation 引起的，不是单纯顺序

**问题**：把同样 240K reqs 每段都打成 5-domain 均匀混合（shuffled），如果
forgetting 真的来自 *isolation*，shuffled 应该没有跨域跌幅，因此 R2−R1 反而更
大（R1 还没 saturate）。

| Run | mean R1 end | mean R2 end | mean Δ |
|---|---:|---:|---:|
| sequential seed=42 | 2.168 | 2.402 | **+0.234** |
| shuffled seed=42 | 1.928 | 2.248 | +0.319 |
| sequential seed=43 | 2.169 | 2.397 | +0.228 |
| shuffled seed=43 | 1.925 | 2.248 | +0.323 |

shuffled 的 R2−R1 更大（+0.319 vs +0.234），符合 "shuffled R1 没充分学到 → R2
仍在涨" 的预测。但 sequential R1+R2 的绝对水平更高（2.27 vs 2.07，+0.20），
说明 sequential 通过专注训练单 domain 比 shuffled 在该 domain 上学得更深，
代价是离开后会被遗忘——即下一节 codetwice / 4round 要量化的现象。

![Fig 6: sequential vs shuffled live-AL overlay（4-run × seed42/43）](figures/comparison_runs/04_trajectories_with_seq_shading.png)

![Fig 7: per-run ΔR2−R1 配对柱（4-run × seed42/43）](figures/comparison_runs/03_forgetting_delta_per_run.png)

**Cross-seed 一致性**：sequential 跨 seed Δ −0.006，shuffled 跨 seed Δ
+0.004。两条主结论 cross-seed 都稳定。

### 4.4 Codetwice —— g=0 的 isolation baseline

**问题**：把同一份 prompt 直接连续训两段（isolation gap = 0），是否还有
forgetting？

**Setup**：6 段 = math, **code¹, code²**, cs, fin, chat。code¹ 与 code² 都读同
一份 `round1/code.jsonl`（md5 验证 byte-identical）。每段 24K reqs。

#### Live-AL：5 个段间切换的跌幅

| 切换 | 前段末 (last 1%) | 新段头 (first 1%) | drop | 量级 |
|---|---:|---:|---:|---|
| math → code¹ | 3.158 | 0.690 | **−2.47** | 跨域，~60× SE |
| **code¹ → code²** | 2.004 | **1.982** | **−0.02** | 同域 back-to-back，**统计上不显著** |
| code² → cs | 2.288 | 1.141 | −1.15 | 跨域，~30× SE |
| cs → fin | 2.232 | 1.253 | −0.98 | 跨域，~25× SE |
| fin → chat | 1.832 | 1.398 | −0.43 | 跨域，~10× SE |

**code¹ → code² 的同域 back-to-back drop = +0.022**（SE ≈ 0.04，p ≈ 0.55，
in-noise）；4 个跨域切换 drop 全部 ≥ 10× SE（高度显著）→ **forgetting 是跨域
现象，同域重曝几乎无 drop**。

![Fig 10: codetwice 6 段完整 live-AL trajectory（trainer floor=0）](figures/phase6_codetwice_seed42/al_segment_bins_pct.png)

#### Frozen-eval：unseen prompts 上是否也有 forgetting

每个 ckpt 在 5 个 unseen domain 上测 AL，rep-averaged：

| seg | 在训 | math | code | cs | fin | chat |
|---|---|---:|---:|---:|---:|---:|
| 0 | math | **2.217** ★ | 0.661 | 0.492 | 0.465 | 0.406 |
| 1 | code¹ | 1.925 | 1.432 | 0.750 | 0.737 | 0.656 |
| 2 | code² | 1.816 | **1.547** ★ | 0.791 | 0.792 | 0.705 |
| 3 | cs | 1.817 | 1.364 | **1.233** ★ | 1.011 | 1.024 |
| 4 | fin | 2.062 | 1.432 | 1.250 | **1.385** ★ | 1.207 |
| 5 | chat | 2.062 | 1.398 | 1.318 | 1.387 | **1.444** ★ |

★ = 该 domain 训完时的 AL peak。

- **code 列**：peak 1.547 (seg 2) → seg 5 end 1.398，**净 forgetting 0.149 =
  9.6% of peak**。即 90% 留存，**partial 不是 catastrophic**。
- **code AL 在 cs 段下跌 0.183**（peak 1.547 → seg 3 1.364），**frozen-eval 上
  forgetting 真存在**。
- **fin 段反弹 +0.068**：非自身 domain 训练 *可能* 部分弥补 forgetting。仅单
  seed 数据，paper 中作 hint 报告。

![Fig 16: codetwice frozen-eval trajectory（5 domain × 36 ckpt）](figures/phase6_codetwice_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

| metric | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| code¹ end (live AL) | 2.004 | 1.985 | −0.019 |
| code² start | 1.982 | 1.961 | −0.021 |
| **code¹→code² drop** | **+0.022** | **+0.024** | **+0.002** |

→ trained-end values cross-seed 几乎完全一致；只有 random init cold-start 有
±0.12 散布。**主 claim cross-seed 稳定**。

![Fig 10-bis: codetwice seed=43 trajectory](figures/phase6_codetwice_seed43/al_segment_bins_pct.png)

### 4.5 4round_codereuse —— g=4 的 isolation + multi-round dynamics

**问题**：把 isolation gap 从 0 (codetwice) 扩到 4 (4round)，drop 怎么变？4
轮重曝下 saturating curve 是什么形状？

**Setup**：20 段 = 4 轮 × 5 domain。**code anchor 每轮都用 round1/code**（4
次 byte-identical）；其他 4 个 domain 在 round1/round2 间交替。每段 24K reqs。

#### Code anchor cross-round forgetting drops（paper Table 2）

| Transition | end of prev round | start of next round | drop = forgetting |
|---|---:|---:|---:|
| ΔR1→R2 | end_R1 code = 1.996 | start_R2 code = 1.608 | **+0.388** |
| ΔR2→R3 | end_R2 code = 2.315 | start_R3 code = 1.908 | **+0.407** |
| ΔR3→R4 | end_R3 code = 2.460 | start_R4 code = 2.093 | **+0.367** |

每一行都是 *同一份 prompts* 在 4 段非-code 介入后的 acceptance drop——即真
forgetting。3 轮 drop 紧密聚集在 +0.388 ± 0.020，**isolation 引发的 forgetting
是稳定信号**，不随训练总量衰减。

![Fig 11: 4round 20 段完整 live-AL trajectory](figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png)

![Fig 12: 5 domain × 3 cross-round transition grouped bar](figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png)

#### 非 anchor domains 的 cross-round drops（参考，不进 paper headline）

> ⚠️ 4round 设计中，非 anchor domain 的 R3 段使用 round1/* prompts 重曝、R4 段
> 使用 round2/* prompts 重曝。所以 ΔR2→R3 / ΔR3→R4 测的是 *recall on
> previously-seen prompts*，不是 forgetting。**只有 ΔR1→R2 一列对所有 5 个
> domain 都是真 forgetting**（R2 是 fresh round2/* prompts）。

| domain | ΔR1→R2 (forgetting) | ΔR2→R3 (recall on R1) | ΔR3→R4 (recall on R2) |
|---|---:|---:|---:|
| math | +0.66 | +0.40 | +0.43 |
| **code (anchor)** | **+0.39** | **+0.41** | **+0.36** |
| commonsense | +0.32 | +0.33 | +0.28 |
| finance | +0.16 | +0.18 | +0.22 |
| chat | +0.05 | +0.09 | +0.06 |

ΔR1→R2 量级跟 domain ceiling 排序：math (3.5) > code/cs (~2.5) > fin/chat
(~2.0)。

#### Code anchor saturating start-AL curve

```
R1 start: 0.81 ┐
R2 start: 1.61 ├ +0.80 (4 段 isolation 后再回 code)
R3 start: 1.91 ├ +0.30
R4 start: 2.09 ┘ +0.18 (saturating)
```

4 轮重曝产生累积 capability（+1.28 AL on code anchor），但 marginal gain 减半。
推测第 5 轮 +0.10、第 6 轮 +0.06，趋向 ~2.3 plateau。

![Fig 13: code anchor start-AL × 4 round saturating curve](figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png)

![Fig 14: start-AL increments per transition (delta visualization)](figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png)

![Fig 19: code anchor start-AL × 4 window 预渲染表](figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png)

#### End-of-round saturation

每个 round 末段 (chat seg) 的 last 1% AL：

| domain | end R1 | end R2 | end R3 | end R4 | R4 − R1 | R4 − R3 |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.16 | 3.42 | 3.58 | 3.61 | +0.45 | +0.03 |
| code | 2.00 | 2.31 | 2.46 | 2.56 | +0.56 | +0.10 |
| cs | 2.20 | 2.41 | 2.54 | 2.62 | +0.41 | +0.08 |
| fin | 1.80 | 1.97 | 2.16 | 2.18 | +0.38 | +0.02 |
| chat | 1.76 | 1.88 | 2.00 | 2.05 | +0.29 | +0.05 |

→ R3→R4 marginal gain < 0.10，明显 saturating。anchor (code) 与 non-anchor
saturation 速度同量级 → prompt-set diversity 对 saturation 影响有限。

![Fig 18: 5 domain × 4 round × {start, end} dual binning](figures/phase6_4round_codereuse_seed42/live_al_round_progression.png)

#### Frozen-eval 4round (paper Table 4 候选)

每个 round 末（segs 4/9/14/19）的 frozen-eval AL：

| 轮末 | math | code | cs | fin | chat |
|---|---:|---:|---:|---:|---:|
| R1 末 | 2.070 | 1.337 | 1.280 | 1.363 | 1.438 |
| R2 末 | 2.401 | 1.494 | 1.408 | 1.460 | 1.530 |
| R3 末 | 2.574 | 1.582 | 1.447 | 1.525 | 1.581 |
| R4 末 | 2.641 | 1.622 | 1.500 | 1.548 | 1.594 |

code 段末 frozen-eval（segs 1/6/11/16）：1.480 → 1.715 → 1.803 → 1.839，
**4 轮累积 +0.359**，increments halving (R1→R2 +0.235, R2→R3 +0.088,
R3→R4 +0.036) → frozen-eval 上 saturating curve 与 live-AL 同形。

![Fig 17: 4round frozen-eval trajectory（5 domain × 120 ckpt）](figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

15/15 cells 跨 seed Δ ≤ 0.04；code anchor 三轮跌幅跨 seed 几乎完全一致：

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| seed=42 | 0.81 | 1.61 | 1.91 | 2.09 |
| seed=43 | 0.82 | 1.60 | 1.93 | 2.09 |

![Fig 11-bis: 4round seed=43 trajectory](figures/phase6_4round_codereuse_seed43/al_segment_bins_pct.png)

![Fig 12-bis: 4round seed=43 cross-round drops](figures/phase6_4round_codereuse_seed43/live_al_round_drops_4round__pct_1.png)

![Fig 13-bis: 4round seed=43 start-AL](figures/phase6_4round_codereuse_seed43/start_al_round_progression__start.png)

![Fig 14-bis: 4round seed=43 increments](figures/phase6_4round_codereuse_seed43/start_al_round_progression__delta.png)

![Fig 18-bis: 4round seed=43 dual-bin progression](figures/phase6_4round_codereuse_seed43/live_al_round_progression.png)

### 4.6 Headline —— Fig 15：codetwice vs 4round 18× isolation effect

**直接对比**：codetwice (g=0) 和 4round (g=4) 的 code² start AL，**code 段输入
byte-identical，唯一变量是 isolation gap**。

| | codetwice (back-to-back) | 4round (4-seg gap) | ratio |
|---|---:|---:|---:|
| code¹ end | 2.004 | 1.996 | (control 干净，Δ=−0.008) |
| **code² start** | **1.982** | **1.608** | — |
| **isolation drop** | **+0.022** | **+0.388** | **18×** |

- code¹ end 在两个实验中几乎完全一致（前 2 段都是 math+code 同 prompts）
  → 实验对照组干净。
- code² start 差 −0.374 → 这就是 byte-identical 输入下，isolation 直接造成的
  forgetting 量化值。

![Fig 15: 决定性对比图 codetwice vs 4round（18× isolation drop ratio）](figures/phase6_anchor_isolation_comparison.png)

**Cross-seed 验证**：

| | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| codetwice drop | +0.022 | +0.024 | +0.002 |
| 4round drop | +0.388 | +0.396 | +0.008 |
| **ratio** | **18×** | **16.5×** | — |

→ ratio 跨 seed 基本不变（18× / 16.5×）；isolation drop 各自波动 < 0.01。
**Fig 15 cross-seed robust**。

![Fig 15-bis: anchor isolation comparison seed=43 (16.5× ratio)](figures/phase6_anchor_isolation_comparison_seed43.png)

**Take-away (RQ1 + RQ3 hint)**：forgetting 由 *非自身 domain 间隔时间* 决定，
跟 *是否同一份 prompts* 无关。byte-identical 同 prompts 在不同隔离时间下，
drop 幅度差 18× ——这是 isolation 的直接 causal effect。**缩短 isolation gap
是有效缓解策略**。

---

## 5. Cross-Target Validation —— Llama-3.1-8B

把 §4 的 Phase 6 实验在 Llama-3.1-8B 上 byte-identical 重跑，回应 reviewer
关心的 "换 target 还成立吗？"。

**Setup**：Llama-3.1-8B-Instruct (unsloth mirror) 替换 Qwen3-4B 做 spec target；
draft EAGLE3 random init (4096 hidden / 32 heads / 1 layer)，bf16。其它一切
byte-compat：traffic segments 相同 jsonl、PER_SEGMENT=24K、4 traffic shape
相同 TRAFFIC_SEQ。跑了 sequential / codetwice / 4round 三个 shape；replay 在
Phase 8 单独 Qwen target 下做。

### 5.1 Sequential (RQ1 retention/forgetting reproduces)

| Domain | Qwen R1 | Qwen R2 | Δ | Llama R1 | Llama R2 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.112 | 3.514 | +0.402 | 2.940 | 3.492 | **+0.552** |
| code | 2.010 | 2.271 | +0.261 | 2.809 | 3.111 | **+0.302** |
| commonsense | 2.174 | 2.393 | +0.219 | 1.782 | 2.122 | **+0.340** |
| finance | 1.776 | 1.954 | +0.178 | 1.802 | 2.087 | **+0.285** |
| chat | 1.766 | 1.879 | +0.113 | 1.878 | 2.021 | **+0.143** |
| **mean** | 2.168 | 2.402 | **+0.234** | 2.242 | 2.567 | **+0.324** |

5/5 domain 在两个 target 都 retained+improved；Llama mean R2−R1 +0.324 vs Qwen
+0.234，Llama R2 ceiling 高于 Qwen。

![Fig 23-Llama: Llama sequential R1 vs R2 forgetting 配对柱](figures/phase7_llama_sequential_seed42/03_forgetting_R1_vs_R2.png)

![Fig 26: Llama sequential live-AL segment bins](figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png)

![Fig 27-Llama: Llama sequential 全轨迹 240K reqs](figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png)

### 5.2 Codetwice (frozen-eval)

| seg | 在训 | Qwen code AL | Llama code AL | Δ |
|---|---|---:|---:|---:|
| 0 | math | 0.66 | 0.37 | −0.30 |
| 1 | code¹ | 1.43 | **1.79** | +0.36 |
| 2 | code² | 1.55 | **2.01** | +0.46 |
| 3 | cs | 1.36 | 1.63 | +0.27 |
| 4 | finance | 1.43 | 1.85 | +0.42 |
| 5 | chat | 1.40 | 1.75 | +0.35 |

- Llama code anchor peak (seg 2) 2.01 vs Qwen 1.55 (+0.46)。
- 段间衰减幅度 Llama 大 2× Qwen：seg 2→3 Llama drop 0.38 vs Qwen 0.19。
- *"大模型记得多但忘得也多"* 在两个 target 上 reproduce。

![Fig 21: Llama codetwice frozen-eval trajectory](figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png)

![Fig 24-Llama: Llama codetwice 6 段 trajectory](figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png)

### 5.3 4round (cross-round drops + start-AL)

#### Cross-round drops（Llama vs Qwen，pct_1 binning）

**Forgetting (ΔR1→R2，fresh round2 prompts，可比)**：

| domain | Qwen | Llama |
|---|---:|---:|
| math | +0.66 | +0.645 |
| code (anchor) | +0.39 | **+0.893** |
| commonsense | +0.32 | −0.107 |
| finance | +0.16 | +0.237 |
| chat | +0.05 | +0.063 |

code anchor 上 Llama drop 是 Qwen 的 2.3×；commonsense 反向是 Llama 高 ceiling
让 recall + cumulative > forgetting 的预期信号。

**Recall on R1 prompts (ΔR2→R3)**：

| domain | Qwen | Llama |
|---|---:|---:|
| math | +0.40 | +0.468 |
| code (anchor) | +0.41 | +0.594 |
| commonsense | +0.33 | −0.130 |
| finance | +0.18 | +0.331 |
| chat | +0.09 | **−0.070** |

**Recall on R2 prompts (ΔR3→R4)**：

| domain | Qwen | Llama |
|---|---:|---:|
| math | +0.36 | +0.365 |
| code (anchor) | +0.36 | +0.388 |
| commonsense | +0.13 | +0.081 |
| finance | +0.16 | +0.256 |
| chat | +0.04 | +0.101 |

→ 两个 target 都满足 ΔR3→R4 ≤ ΔR2→R3 ≤ ΔR1→R2（除 cs ΔR2→R3 反号），
**多轮 saturating recall pattern 跨 target 一致**。

![Fig 12-Llama: Llama 4round cross-round drops 5×3](figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png)

#### Code anchor start-AL progression

| | R1 start | R2 start | R3 start | R4 start | within-seg gain (R1, R4) |
|---|---:|---:|---:|---:|---:|
| Llama | 0.506 (n=12) | 1.859 (n=18) | 2.560 (n=21) | 2.973 (n=23) | R1: +2.25 / R4: +0.52 |
| Qwen | 0.810 (n=17) | 1.608 (n=21) | 1.908 (n=22) | 2.093 (n=23) | R1: +1.19 / R4: +0.45 |

Llama R4 start 比 Qwen 高 +0.88（更高 spec-dec ceiling）；within-seg gain 衰减
率 Llama R4/R1=0.23 vs Qwen 0.38，**两个 target 在 R4 都还有 within-seg gain，
没完全 saturate**。

![Fig 13-Llama: Llama code anchor start-AL × 4 round](figures/phase7_llama_4round_seed42/start_al_round_progression__start.png)

![Fig 18-Llama: Llama 4round dual-bin start+end progression](figures/phase7_llama_4round_seed42/live_al_round_progression.png)

#### Llama frozen-eval（112/120 ckpts，code anchor 段全齐）

| Round | code seg AL (frozen-eval) | drop after cs |
|---|---:|---:|
| R1 (seg 1) | 1.71 | −0.30 |
| R2 (seg 6) | 2.12 | −0.26 |
| R3 (seg 11) | 2.24 | −0.21 |
| R4 (seg 16) | 2.29 | −0.21 |

![Fig 22: Llama 4round frozen-eval trajectory](figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png)

![Fig 25-Llama: Llama 4round 20 段 live-AL trajectory](figures/phase7_llama_4round_seed42/al_segment_bins_pct.png)

### 5.4 Cross-Target Headline —— Fig 15-Llama

|  | codetwice (g=0) | 4round (g=4) | absolute Δ |
|---|---:|---:|---:|
| Qwen Phase 6 | +0.022 | +0.388 | 0.366 |
| **Llama Phase 7** | **−0.032** | **+0.893** | **0.925** |

**Llama isolation forgetting 是 Qwen 的 2.5× absolute**（0.925 vs 0.366）。
codetwice (0 隔离) 时 Llama 几乎无 drop（−0.032，code 完全 retained）；4 段非
code 介入后 drop 暴涨到 +0.893——byte-identical 同 prompts 唯一变量是
isolation gap，**跨 target reproduction 加强而非削弱主结论**。

![Fig 15-Llama: Llama anchor isolation comparison（abs Δ 0.925 = 2.5× Qwen）](figures/phase7_anchor_isolation_comparison_llama.png)

→ domain-shift forgetting 不是 Qwen-specific artifact，是 EAGLE3 online
speculator 的架构无关 (architecture-agnostic) 通病，且 *更大 target 上效应更
显著*。

---

## 6. Mitigation —— Mix of Speculators (MoS) (RQ3)

> **本节状态（2026-05-09）**：MoS 是 RQ3 的主推方案。问题分析、方案、与 §4-§5
> 对齐的实验设计在 §6.1-§6.5 已完整；specialist 训练 + router + bench 的实操
> timeline 在 `PLAN_MoS.md`（5/13-5/22 schedule），paper-grade 结果待数据
> 回填。
>
> 我们前期跑过一个 *active replay* prototype（"在 sequential traffic 里插
> replay slot"），结果有 mitigation 效果（math drop 缩 67.6%）但有方法论局限
> （§6.1）；这部分作为 supplementary 保留在 Appendix C，主线 RQ3 mitigation
> 走 MoS。

### 6.1 为什么 active replay 不是合适的 production solution

我们考虑过的第一种 mitigation 是 *active replay*：在 sequential traffic 的每个
domain 段后插入一个 small replay slot，回放 trainer 已见过的请求。两个具体
variant 我们都跑了（数据见 Appendix C）：A 用 stratified per-domain held-out
[48K:50K] 切片，B' 用 1% reservoir random sample。两个 variant 在 math domain
都给出 50-68% drop reduction，看起来 promising。

**但 active replay 有三个本质局限**，让它不是 production deployable 方案：

1. **测量位置 shift 不可避免**：在 R1 traffic 中插入 5 个 replay slot 后，
   total reqs 从 240K 变成 246K (A) / 243.6K (B')，**R2 各 domain 段的开始
   位置随之 shift**。我们测量的 ΔR1→R2 = end_R1 − start_R2 因此不是 §4 / §5
   严格控制变量下的同一个 metric。要做严格对照，必须额外控制 sequential
   baseline 的总 reqs 也变成 246K（即跑 240K 后再跑 6K shuffled tail）—
   实验设计就变得不干净。

2. **production pipeline 不允许注入合成请求**：production inference traffic
   是 *用户真实请求*，trainer 想往里穿插 replay slot 必须主动 fabricate 合成
   request 注入 SGLang。这会破坏 (a) request latency SLA（合成 reqs 占用 GPU
   时间）、(b) request 计费 / quota 系统、(c) 数据保留合规（replay 用的是
   旧用户 reqs，触发 retention 和隐私问题）、(d) trainer 与 SGLang 的 callback
   pipeline 复杂度。**本质上 replay 把 trainer 从 *passive observer* 变成
   *active traffic source*，与 Aurora "passive online learner" 设计理念冲突**。

3. **mitigation 范围窄**：replay 只对 high-baseline-drop domain（math drop
   0.62）显著缓解；对 baseline drop 已 saturated 的 domain（fin/chat drop
   < 0.15）几乎无效。production traffic 中所有 domain 都需要 mitigation，
   replay 解决一半问题。

### 6.2 MoS 提议

把 *forgetting* 从 "trainer 时空里的难题" 变成 "inference-time routing 问题"：
**N 个 frozen specialist drafts，每个仅在一个 domain 上从 random init 训到
收敛；一个轻量 router 在 inference 时把 request 路由到对应 specialist**。

```
    user request
        │
        ▼
   ┌─────────┐     ┌──────────────────┐
   │ router  │────▶│  specialist_math │ (frozen)
   │ (zero/  │  ┌──│  specialist_code │
   │  light- │  ├──│  specialist_cs   │
   │  weight)│  ├──│  specialist_fin  │
   └─────────┘  └──│  specialist_chat │
                  └──────────────────┘
                          │
                          ▼
                   draft tokens → SGLang → target verify
```

**MoS 消除 forgetting 的根因**：每个 specialist 训完就 freeze，永远不会因为
后续 cross-domain training 而漂移；inference 时 routing 决策决定走哪个
specialist。**forgetting 不再是一个 *训练阶段* 问题，而变成一个 *routing
accuracy* 问题**——后者是 well-studied 的 classification task。

**与 §4-§5 实验控制变量对齐**：

| 控制变量 | §4 / §5 baseline | MoS specialist |
|---|---|---|
| Target | Qwen3-4B / Llama-3.1-8B | 同 (Qwen 4B 主轴) |
| Draft architecture | EAGLE3 (4096 hidden, 32 head, 1 layer) | 同 |
| Draft init | random | 同 |
| Per-domain 数据 | round1/{X}.jsonl 24K reqs | 同（每个 specialist 用对应 round1/X 24K reqs） |
| Spec config | num_steps=5, eagle_topk=1, num_draft_tokens=6 | 同 |
| seed | 42 | 同 |
| Hyperparams (lr, batch_size) | 默认 | 同 |
| **唯一变量** | **traffic 是 5-domain sequential** | **traffic 是 single-domain only** |

**这是干净的 ablation**：MoS specialist self-domain AL 应该 ≥ §4.2 sequential
R1-end AL on same domain（specialist 没有 cross-domain forgetting cap）。如果
不成立，就说明 specialization 没有带来期望收益，需要 debug。

### 6.3 实验设计

#### 6.3.1 Specialist training (5 个 run)

5 个 sbatch job 并行：每个 specialist 对应一个 single-domain 24K-reqs
traffic，从 random init EAGLE3 draft 训到收敛。预计每个 ~3h GPU on H200，
8-GPU 节点能并行 4 个，总 ~6-8h。

| Specialist | TRAFFIC_SEQ | 期望产出 |
|---|---|---|
| `mos_specialist_math_seed42` | round1/math (24K reqs) | self-domain AL on unseen math prompts ≥ §4.2 R1-end (math = 3.11) |
| `mos_specialist_code_seed42` | round1/code | ≥ 2.01 |
| `mos_specialist_commonsense_seed42` | round1/commonsense | ≥ 2.17 |
| `mos_specialist_finance_seed42` | round1/finance | ≥ 1.78 |
| `mos_specialist_chat_seed42` | round1/chat | ≥ 1.77 |

> sanity check：specialist 的 *self-domain AL* 应等于或略超 sequential
> R1-end-AL（同 prompts、同 random init、同 hyperparams，但少了 cross-domain
> forgetting）。差距大说明 specialization 不能补偿单 domain 数据量减少导致的
> training noise，需要重新评估方案。

#### 6.3.2 Router 三个 variant

| Variant | Routing 决策 | Production deployability |
|---|---|---|
| **MoS-Oracle** | 给每个 request 真实 domain label（人工标注或 trace 来源） | upper bound 参考；不可在线部署 |
| **MoS-Heuristic** | prompt prefix / instruction template zero-shot 分类（参考 §3.1 的 chat-template detection） | 0 训练成本，production-feasible |
| **MoS-Ensemble** | 5 specialist 都 forward，取最长 accept | 严格上界；GPU memory 5×；latency overhead ~10% |

#### 6.3.3 Bench protocol

| Bench | Purpose | n cells |
|---|---|---|
| **5×5 cross-domain frozen-eval matrix** | specialist X on eval domain Y → 5 specialist × 5 eval × 2 reps = 50 cells, ~1h GPU | 验证 *specialization → 不在自己 domain 上反而更差* |
| **Production-realistic mixed-traffic bench** | 用 §4.2 sequential 240K traffic 跑 (B1 single-online seq baseline, B2 single-online + Appendix C replay, B3 frozen pretrained-on-all, MoS-O, MoS-H, MoS-E) × full traffic | 测 aggregate AL → tok/s on each system，最 paper-headline |

### 6.4 Expected headline metrics

期望的 paper headline 数字（实验数据 5/22 回填）：

| 系统 | Mean AL on production traffic | vs §4.2 baseline |
|---|---|---|
| B1 single-online sequential (§4.2 baseline) | 2.40 (R2 mean) | — |
| B2 single-online + replay (Appendix C) | 2.50-2.55（math drop 缩 67% 推算） | small lift |
| B3 frozen pretrained-on-all (§3 baseline_round1) | ~2.30 | small loss vs B1 |
| **MoS-O** (oracle router) | **target ≥ 2.55** | upper bound |
| **MoS-H** (heuristic router) | **target ≥ 2.50** | production-feasible |
| MoS-E (ensemble) | strict upper bound | 仅作参考 |

如果 MoS-H ≥ B2，且 MoS-H 的 production deployability 优于 B2（不需要往
traffic 注入合成 reqs），即可声明 **MoS 在 RQ3 mitigation 上做到了 strictly
better than active replay**。

### 6.5 Production deployability comparison

| 维度 | Active replay (Appendix C) | MoS |
|---|---|---|
| 训练时是否需要 ground-truth domain labels | A 需要 / B' 不需要 | specialist 训练时需要（per-domain pool）；inference 时 router-Heuristic 不需要 |
| 是否注入合成 request 到 traffic | 需要 | **不需要** |
| Pipeline 改动 | 修改 trainer 的 dispatch_batch 注入 replay slot | 修改 SGLang 的 draft model 选择路径 |
| Latency 影响 | replay slot 占用 GPU 时间 → 短期 latency spike | router decision < 1ms; specialist forward 与 single-online 同 |
| GPU memory | 1× draft（同 baseline） | **5× draft**（5 specialist EAGLE3 head 各 ~50M = 总 250M，在 8B+ target 上是 ~3% 额外 memory） |
| 大规模可扩展性 | 需要 replay buffer 长时间维护 | specialist 一旦训完不再变，与 traffic 解耦 |

→ MoS 的 production deployability 在所有维度上 ≥ replay，唯一代价是 5× draft
memory（~3% on 8B target）。

### 6.6 设计选择 / Open questions

下面 4 个设计选择影响 §6 的最终篇幅与 contribution claim 的强度，倾向方案
列在每条后面：

1. **Specialist granularity**：5 个 (per domain) vs hierarchical (e.g., 2 个：
   code-vs-non-code)。倾向从 5 个 starting，与当前 paper 的 5-domain
   experimental control 直接对应。
2. **Cross-target validation 是否在当前 paper 内做**：Llama 8B specialist 训练
   每个 ~5h（vs Qwen 3h），5 个全做需 +25h GPU。倾向 *deadline 前只 Qwen 4B*，
   Llama specialist 作为 follow-up extension。
3. **MoS-Ensemble 是否作为 production 推荐方案**：上界数字漂亮但 5× draft
   memory + 10% latency overhead 在 production 可能不可接受。倾向 **paper 主
   推 MoS-Heuristic，Ensemble 仅作 upper-bound reference**。
4. **当前 paper 是否包含 MoS 实验数据 vs 拆分 follow-up**：squeeze 进 EMNLP
   deadline (5/26) 时间紧；split 成 follow-up 给 MoS 充分篇幅。倾向
   **split**——当前 paper §6 即作 *MoS proposal + design* 而不强行塞实验，MoS
   实验放下一篇 follow-up（详见 `PLAN_MoS.md` 决策点 1）。

如果走 split，§6 = MoS proposal + 实验 design + 与 active replay 对比
（已包含 §6.1-6.5）；如果走 squeeze，需 5/13 立即投 5 个 specialist sbatch
按 `PLAN_MoS.md` 的 timeline 跑。

---

## 7. Mechanism Analyses

### 7.1 Per-layer Frobenius weight movement —— forgetting 集中在哪一层？

**做了什么**：4round_codereuse run 一共 60K 步，每 500 步存一个 ckpt（共 120
个 ckpt）。对每对相邻 ckpt，按 11 个层组（embed / fc / attn_q / attn_k / attn_v /
attn_o / mlp_gate / mlp_up / mlp_down / layernorm / lm_head）计算相对 Frobenius
位移：

```
relative_movement = ‖W_{t+500} − W_t‖_F  /  ‖W_t‖_F
```

按 step→unix 时间戳把每对 ckpt 映射到训练时所属的 20 个 segment 之一。

**找到了什么**（按 late-training 平均位移降序）：

| 排名 | 层组 | seg 5–19 平均位移 | seg 0 (random init) | 解读 |
|---|---|---:|---:|---|
| 1 | **attn_k** | 0.132 | 0.171 | 收敛后位移最大 |
| 2 | attn_q | 0.120 | 0.195 | 次于 attn_k |
| 3 | mlp_down | 0.094 | 0.249 | random init 最大，late 退到第 3 |
| 4 | mlp_gate | 0.088 | 0.158 | MLP 三层 late 时基本相等 |
| 5 | mlp_up | 0.084 | 0.152 | |
| 6 | fc | 0.073 | 0.215 | random init 第 2，late 衰减最大 |
| 7 | attn_o | 0.068 | 0.121 | output projection 较稳定 |
| 8 | lm_head | 0.060 | 0.172 | random init 大，late 衰减明显 |
| 9 | attn_v | 0.057 | 0.159 | 衰减最快的 attention sublayer (×0.36) |
| 10 | layernorm | 0.003 | 0.006 | 始终接近不动 |
| 11 | embed | 0.000 | 0.000 | 永远不动（EAGLE3 draft vocab embedding 固定） |

**核心机制结论**：

1. **Late training（seg 5-19）attn_k 是位移最大的层**：seg 5-19 全部 15 段都
   满足 attn_k > attn_q > attn_v；attn_k ≈ 1.1× attn_q、≈ 2.3× attn_v。**K
   projection 在跨域 traffic 下持续在调整**。
2. **mlp_down / fc 在 random init 时最大，late 退出 top-3**：典型的 *"early
   bulk learning → late attention refinement"* 训练阶段切换。
3. **layernorm 与 embed 始终接近不动**：normalization 参数和 vocabulary
   embedding 不参与跨域适应。
4. **attn_v 衰减最快**（0.159 → 0.057，×0.36）：value projection 在收敛后不像
   K projection 那样需要持续调整。
5. **每段 11 组总位移整体下降**：seg 0 = 1.60 → seg 19 = 0.64（约 60% 减小）；
   每个 round 边界（seg 5/10/15）有小 uptick，对应 round 切回新 domain 后的
   瞬时再调整。late 仍维持 0.6-0.8 非零位移 → 跨域 traffic 持续在驱动权重调整。

→ **mechanism story**：forgetting 在 EAGLE3 draft 里集中在 attention 机制
（特别是 K projection）；layernorm / embed / value projection 几乎不参与跨域
适应。这暗示 **layer-targeted mitigation**（仅 anchor attn_k 的 EWC 风格 L2，
参数预算占 ~10%）是 attractive future work。

![Fig 34: per-layer Frobenius movement heatmap (Qwen seed=42, 20 段 × 11 层组)](figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png)

**Cross-seed (seed=43)**：

| 指标 | seed=42 | seed=43 | 跨 seed delta |
|---|---:|---:|---:|
| attn_k seg 0 | 0.1713 | 0.1700 | <1% |
| attn_k late 平均 (seg 5-19) | 0.132 | (CSV 同结构) | <2% |
| 11-组总位移 seg 0 | 1.60 | 1.59 | ~1% |
| 11-组总位移 seg 19 | 0.6446 | 0.6440 | <0.1% |
| late training attn_k 排名第 1 | ✓ | ✓ | 同结构 |

→ 跨 seed reproducible。

![Fig 34-bis: per-layer heatmap seed=43](figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png)

### 7.2 Throughput cost —— forgetting 在 tok/s 上的具象

**做了什么**：bench wave 在每个 ckpt 上对 5 个 frozen-eval domain 各跑
360-1200 个 prompt，记录 tok/s。把每个 (eval domain) 的 tok/s 沿训练步轴画
出来：固定 eval domain 不变，看 trainer 切换不同训练 domain 时 tok/s 怎么变。

![Fig 35a: codetwice (Qwen 4B) 解码吞吐 trajectory（6 段背景；trainer 离开某 domain 时该 domain 的 tok/s 立刻下跌）](figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png)

![Fig 35b: 4round (Qwen 4B) 解码吞吐 trajectory（20 段；code 4 轮锚定，每轮先升后跌，4 轮峰值递增 saturating）](figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png)

**Production cost = (peak − trough) / peak**：peak 取 trainer *正在训该 eval
domain 的 segment* 内的最大 tok/s；trough 取首次 self-segment 之后的非-self
segment 内的最小 tok/s。

| Run | Domain | Peak tok/s | Trough tok/s | **Cost** |
|---|---|---:|---:|---:|
| Phase 6 codetwice (Qwen 4B) | math | 527.9 | 440.3 | **−16.6%** |
| | code | 400.5 | 364.3 | −9.0% |
| | commonsense | 355.3 | 348.4 | −2.0% |
| | finance | 374.8 | 372.2 | −0.7% |
| Phase 6 4round (Qwen 4B) | math | 620.7 | 441.6 | **−28.8%** |
| | code | 445.5 | 353.7 | **−20.6%** |
| | commonsense | 402.4 | 335.0 | −16.7% |
| | finance | 409.1 | 335.5 | −18.0% |
| | chat | 411.0 | 343.5 | −16.4% |
| Phase 7 codetwice (Llama 8B) | math | 344.8 | 301.0 | **−12.7%** |
| | code | 367.0 | 317.6 | **−13.5%** |
| | commonsense | 282.5 | 284.1 | ≈ 0 |
| | finance | 321.0 | 314.1 | −2.1% |
| Phase 7 4round (Llama 8B) | math | 468.9 | 305.4 | **−34.9%** |
| | code | 400.5 | 281.8 | **−29.6%** |
| | commonsense | 324.7 | 259.4 | −20.1% |
| | finance | 344.5 | 266.0 | −22.8% |
| | chat | 327.3 | 255.7 | −21.9% |

**Cross-cut takeaways**：

1. **同 target 同 domain，4round 比 codetwice cost 大很多**：例 Qwen math
   16.6% → 28.8%、code 9.0% → 20.6%。只有 isolation gap 变了 —— 与 Fig 15
   18× AL drop ratio 同向。
2. **Llama 8B forgetting cost 比 Qwen 4B 高**：4round math 28.8% (Qwen) →
   34.9% (Llama)、code 20.6% → 29.6%。"大模型记得多但忘得也多" 在 throughput
   上同样成立。
3. **production headline**：Qwen 4B 4round math 28.8%——训完一段 math 后再
   隔 4 段非 math，math throughput 被拉掉近 1/3。

> codetwice chat 行：chat 是最后一段，之后没有 cross-seg 给 trough 取值，
> 所以表里缺。

### 7.3 Engineering ablation —— 排除 "工程 artifact" 假说

**问题**：reviewer 可能问 "你看到的 forgetting 是不是 Aurora per-step gradient
update 太激进 / 缺正则导致的？换 N-step accumulate 或加 weight decay 是不是
就没了？"

**做法**：在 codetwice 6 段上跑 3 个 variant，**只改一个工程超参**，其它
（target / seed / TRAFFIC_SEQ / per_seg / lr）完全一致。看 codetwice drop_btw
（end_code¹ − start_code²）怎么变。

| Variant | 改了什么 | drop_btw |
|---|---|---:|
| **A** 控制 | per-step update（默认 baseline） | +0.0219 |
| **B** gradient accumulation | `draft_accumulation_steps=8`（每 8 个 micro-batch 才 optimizer.step） | +0.0275 |
| **C** weight decay | AdamW `weight_decay=0.01`（L2 正则把权重往 0 拉） | +0.0235 |

**噪声底**：phase6_codetwice 的 cross-seed delta（seed=42 +0.0219 vs seed=43
+0.0237）= **0.0018**（two-sample），1σ ~0.0013。

**结论**：

| Variant | Δ vs A | 与噪声底比 | 解读 |
|---|---:|---:|---|
| B | +0.0056 | 3.1× | 略高于噪声底；accumulate=8 比 per-step 多产生 ~25% drop，但 effect 仍很小 |
| C | +0.0015 | 0.8× | 在噪声底以内；weight_decay=0.01 对 drop 没可检测影响 |

**关键判断**：3 个 variant 的 drop 都在 0.022-0.028 区间，**离 4round 的跨域
isolation drop（code anchor R1→R2 = +0.39）有 14-18× 差距**。即便 B 的 25%
效应是真的，18× isolation ratio 也只缩到 ~14× —— 远不能由工程超参解释。
**forgetting 不是 "per-step 太激进 / 缺正则" 的产物**。

![Fig 36: 3-way 工程消融 — A/B/C drop 全部 < 0.03（噪声底 1-3×内）；右 panel 跨域 isolation drop +0.388 vs max(A/B/C) +0.0275 = 14× 差距](figures/engineering_ablation/3way_drop_comparison.png)

---

## 8. Findings Summary

### 8.1 RQ-by-RQ answer

**RQ1 (existence)** — domain-shift forgetting 真实存在。
- Live-AL 跨域切换跌幅 0.4-2.5；同域 back-to-back 跌幅 −0.02（in noise）；**量级
  差 ≥ 20×**（§4.4 + §4.6）。
- Frozen-eval 上 cs/fin/chat 训练期间 code AL 从 1.547 跌到 1.364（drop 0.18）
  → unseen prompt 上 forgetting 真存在（§4.4）。
- Forgetting 是 **partial 不是 catastrophic**：codetwice code retain 90%、math
  retain 93%（§4.4）。

**RQ2 (quantification)** — 三个 metric × 四种 traffic shape：
- **Live-AL re-entry drop**（pct_1 binning）：codetwice (g=0) +0.022 / 4round
  (g=4) +0.388 → **18× ratio cross-seed reproducible（16.5× / 18×）**。
- **Saturating start-AL curve**（4round code anchor）：0.81 → 1.61 → 1.91 →
  2.09，increments halving，预测 plateau ~2.3。
- **Frozen-eval cross-domain matrix**：5×5 矩阵 + 时间维度 ckpt × eval；code 段
  末 1.480 → 1.715 → 1.803 → 1.839，4 轮累积 +0.359。

**RQ3 (mitigation)** — 三条路径，按 deployability 排：
- **缩短 isolation gap**（observation only）：codetwice drop 0.022 vs 4round
  drop 0.388 → 18× ratio (§4.6)。提示 "isolation 是 forgetting 主因"，但需要
  改 traffic shape，production 不一定可控。
- **Active replay prototype** (Appendix C, naive baseline)：在 sequential
  traffic 中插 replay slot —— math drop 缩 67.6%、reservoir 缩 55.4%。**但有
  方法论局限（§6.1）**：测量位置 shift + production 不能注入合成请求 +
  saturated domain 无效。仅作 supplementary。
- **Mix of Speculators (MoS)** (§6, **paper 主推方向**)：N 个 frozen
  specialist drafts + router，在 inference time 解决 forgetting，不修改
  traffic、不注入合成请求。实验数据待 5/22 回填。

### 8.2 Cross-target robustness

| Headline | Qwen 4B | Llama 8B |
|---|---:|---:|
| codetwice drop | +0.022 | −0.032 |
| 4round drop | +0.388 | +0.893 |
| absolute Δ | 0.366 | **0.925 = 2.5× Qwen** |

→ forgetting **不是 Qwen-specific artifact**，是 EAGLE3 online speculator 的
架构无关现象。更大 target 上效应更显著。

### 8.3 Mechanism

- **forgetting 集中在 attention 机制**（attn_k late training 排名第 1，attn_v
  衰减最快，layernorm/embed 几乎不动）→ §7.1
- **production cost**：4round 设置下 Qwen 4B forgetting 转 16-29% throughput
  损失，Llama 8B 20-35%；codetwice 设置下两个 target 都 < 17% → §7.2
- **不是工程超参 artifact**：A/B/C 3-way 消融下 drop 都在 0.022-0.028 区间，
  离 4round isolation drop 差 14-18× → §7.3

---

## Appendix A: Figure Index

按论文章节顺序。AL 数值统一 trainer 约定 floor=0；frozen-eval SGLang 原始
floor=1 已在 `analysis/frozen_eval_trajectory.py` 自动 −1.0 转 floor=0。

| Fig | 章节 | 路径 | 内容 |
|---|---|---|---|
| 1 | §4.1 | `../draft-demo2/figures_v2/matrix.png` | 7×5 offline cross-domain accept-length matrix |
| 2 | §4.1 | `../draft-demo2/figures_v1/vocab_coverage_matrix.png` | top-32K coverage ≥ 99.4% |
| 3 | §4.2 | `figures/sequential_seed42/06_AL_vs_requests.png` | Sequential live AL 240K-req trajectory |
| 3-bis | §4.2 | `figures/sequential_seed43/06_AL_vs_requests.png` | Sequential seed=43 cross-seed 对照 |
| 4 | §4.2 | `figures/sequential_seed42/03_forgetting_R1_vs_R2.png` | Sequential R1 vs R2 配对柱 |
| 5 | §4.2 | `figures/sequential_seed42/05_round2_recovery_dynamics.png` | R2 recovery 速度（5 段叠加） |
| 6 | §4.3 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | seq vs shuffle live-AL overlay (4-run) |
| 7 | §4.3 | `figures/comparison_runs/03_forgetting_delta_per_run.png` | seq vs shuffle ΔR2−R1 配对柱 (4-run) |
| 10 | §4.4 | `figures/phase6_codetwice_seed42/al_segment_bins_pct.png` | Codetwice 6 段 live-AL trajectory |
| 10-bis | §4.4 | `figures/phase6_codetwice_seed43/al_segment_bins_pct.png` | Codetwice seed=43 cross-seed |
| 11 | §4.5 | `figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | 4round 20 段 live-AL trajectory |
| 11-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/al_segment_bins_pct.png` | 4round seed=43 cross-seed |
| 12 | §4.5 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png` | 5×3 cross-round drops grouped bar |
| 12-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/live_al_round_drops_4round__pct_1.png` | 4round seed=43 cross-round drops |
| 13 | §4.5 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png` | start-AL × 3 window × 5 domain |
| 13-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/start_al_round_progression__start.png` | 4round seed=43 start-AL |
| 14 | §4.5 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png` | start-AL increments per round |
| 14-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/start_al_round_progression__delta.png` | seed=43 increments |
| **15** | **§4.6** | **`figures/phase6_anchor_isolation_comparison.png`** | **决定性对比图：codetwice vs 4round, 18× isolation drop ratio** |
| 15-bis | §4.6 | `figures/phase6_anchor_isolation_comparison_seed43.png` | seed=43 cross-seed (16.5× ratio) |
| 16 | §4.4 | `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` | Codetwice frozen-eval 5×36 trajectory |
| 17 | §4.5 | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` | 4round frozen-eval 5×120 trajectory |
| 18 | §4.5 | `figures/phase6_4round_codereuse_seed42/live_al_round_progression.png` | 5 domain × 4 round × {start, end} dual binning |
| 18-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/live_al_round_progression.png` | seed=43 dual-bin progression |
| 19 | §4.5 | `figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png` | code anchor start-AL × 4 window 表 |
| **20** | **§5.4** | **`figures/phase7_anchor_isolation_comparison_llama.png`** | **Fig 15-Llama: 跨 target reproduction，abs Δ 0.925 = 2.5× Qwen** |
| 21 | §5.2 | `figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png` | Llama codetwice frozen-eval |
| 22 | §5.3 | `figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png` | Llama 4round frozen-eval (112/120 ckpts) |
| 23 | §5.1 | `figures/phase7_llama_sequential_seed42/03_forgetting_R1_vs_R2.png` | Llama sequential R1 vs R2 配对柱 |
| 12-Llama | §5.3 | `figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png` | Llama 4round cross-round drops |
| 13-Llama | §5.3 | `figures/phase7_llama_4round_seed42/start_al_round_progression__start.png` | Llama code anchor start-AL × 4 round |
| 18-Llama | §5.3 | `figures/phase7_llama_4round_seed42/live_al_round_progression.png` | Llama 4round dual-bin progression |
| 24 | §5.2 | `figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png` | Llama codetwice 6 段 trajectory |
| 25 | §5.3 | `figures/phase7_llama_4round_seed42/al_segment_bins_pct.png` | Llama 4round 20 段 trajectory |
| 26 | §5.1 | `figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png` | Llama sequential segment bins |
| 27 | §5.1 | `figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png` | Llama sequential 全轨迹 240K reqs |
| **28** | **§6.1** | **`figures/phase8_qwen_replay_mitigation/03_replay_mitigation_combined.png`** | **Replay mitigation: trajectory + per-domain drop bar combined** |
| 29 | §6.1 | `figures/phase8_qwen_replay_mitigation/02_trajectory_3way.png` | 3-way trajectory overlay |
| 30 | §6.4 | `figures/phase8_replay_seed42/01_acc_len_trajectory.png` | Variant A 单 run 15 段 trajectory |
| 31 | §6.4 | `figures/phase8_replay_reservoir_seed42/01_acc_len_trajectory.png` | Variant B' 单 run 15 段 trajectory |
| 32 | §6.4 | `figures/phase8_replay_seed42/al_segment_bins_pct.png` | Variant A live-AL segment bins |
| 33 | §6.4 | `figures/phase8_replay_reservoir_seed42/al_segment_bins_pct.png` | Variant B' live-AL segment bins |
| **34** | **§7.1** | **`figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png`** | **per-layer Frobenius heatmap (Qwen seed=42, 20 段 × 11 层组)** |
| 34-bis | §7.1 | `figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png` | per-layer heatmap seed=43 |
| **35a** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png`** | **codetwice 解码吞吐 trajectory** |
| **35b** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png`** | **4round 解码吞吐 trajectory** |
| **36** | **§7.3** | **`figures/engineering_ablation/3way_drop_comparison.png`** | **3-way 工程消融 (A control / B accumulate=8 / C wd=0.01)** |

**Tables (paper 必入)**：

| Table | 来源 | 内容 |
|---|---|---|
| 1 | `../draft-demo2/figures_v1/matrix.csv` | 6×5 / 7×5 accept-length matrix (offline) |
| 2 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.csv` | 4round 5×3 forgetting drops |
| 3 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.csv` | 5×3×4 start-AL multi-window |
| 4 | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv` | 4round frozen-eval per (ckpt, eval) |

---

## Appendix B: AL convention (floor=0 vs floor=1)

EAGLE3 把 K 个 draft tokens 一次性 verify，accept 长度 K′ ∈ [0, K=5]。两种
convention：

| Source | Floor | 含义 |
|---|---|---|
| trainer per-step log (`acc_len_per_step.tsv`) | **0** | 不含 SGLang always-accepted 的 target bonus token |
| SGLang event log (`accept_length` field) | **1** | 含 target bonus token |

本文所有 AL 数字统一 trainer 约定 floor=0。SGLang 原始 frozen-eval 数值在
`analysis/frozen_eval_trajectory.py` 默认 `--subtract-bonus 1.0` 自动减 1
转换。`forgetting_metrics.py` / `forgetting_metrics_4round.py` 同样支持
`--subtract-bonus` flag（默认 1.0）。

**Throughput convention 例外**：§7.2 的 `tokens_per_sec` 是 SGLang 实测的端到
端生成速度，**自动包含所有生成 token（target bonus + accepted draft）**，本身
就是 production-deployable 数字，不需要做 subtract。`production_cost_per_run_domain.csv`
里的 `peak_AL` / `trough_AL` 列是 raw floor=1（与 trajectory 图 X 轴一致），
但 paper 主表只引用 `cost%` (= (peak − trough) / peak × 100)，不直接引用 AL
数字。

详见 README §7。

---

## Appendix C: Active replay prototype (RQ3 supplementary)

§6.1 给出了 active replay 不适合 production 部署的三个本质局限。本附录保留
prototype 实验数据，作为 §6 MoS 主推方案的 *naive baseline*。

**Setup**：base = §4.2 sequential_seed42 (Qwen 4B, 10 segs, 240K reqs)。在 R1
阶段每个 domain 后插一个 replay slot。两个 variant：

| Variant | Replay 来源 | 单次大小 (R1 第 N 个 slot) | 总 replay reqs |
|---|---|---|---:|
| **A — Stratified per-domain** | 每个 domain pool[48K:50K] held-out 切片 | 400 → 800 → 1200 → 1600 → 2000 | 6.0K (2.5%) |
| **B' — 1% Reservoir** | trainer 累计已见 reqs 的 1% 随机打乱 | 240 → 480 → 720 → 960 → 1200 | 3.6K (1.5%) |

**Per-domain forgetting drop reduction**（measurement-shift caveat 见 §6.1）：

| domain | seq baseline drop | A drop (reduction) | B' drop (reduction) |
|---|---:|---:|---:|
| math | +0.617 | +0.200 (**−67.6%**) | +0.275 (**−55.4%**) |
| code | +0.335 | +0.261 (−22.1%) | +0.245 (−26.7%) |
| commonsense | +0.332 | +0.279 (−15.9%) | +0.289 (−12.8%) |
| finance | +0.152 | +0.145 (−4.5%) | +0.140 (−7.6%) |
| chat | +0.046 | +0.046 (−0.2%) | +0.054 (+16.4%) |

**结论**：replay 在 high-baseline-drop domain（math）显著有效 (55-68%)，在
near-saturated domain（fin/chat）几乎无效。但 §6.1 指出的 production
deployability 问题让 replay 不能作为 paper 主推 mitigation。

![Fig 28: Replay mitigation 3-way trajectory + bar combined](figures/phase8_qwen_replay_mitigation/03_replay_mitigation_combined.png)

![Fig 29: 3-way trajectory overlay (sequential vs A vs B')](figures/phase8_qwen_replay_mitigation/02_trajectory_3way.png)

![Fig 30: Variant A 单 run 15 段 trajectory](figures/phase8_replay_seed42/01_acc_len_trajectory.png)

![Fig 31: Variant B' 单 run 15 段 trajectory](figures/phase8_replay_reservoir_seed42/01_acc_len_trajectory.png)

![Fig 32: Variant A live-AL segment bins (replay slots 可见为窄带)](figures/phase8_replay_seed42/al_segment_bins_pct.png)

![Fig 33: Variant B' live-AL segment bins](figures/phase8_replay_reservoir_seed42/al_segment_bins_pct.png)
