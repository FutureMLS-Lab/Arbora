# Domain-Shift Forgetting in Online Speculative Decoding

> **状态（2026-05-09）** —— Phase 6（Qwen 4B 全套 + cross-seed） / Phase 7
> （Llama 8B cross-target）实验完成，正在写作；Phase 8 MoS（§6）的 specialist
> 训练 + router + bench 在 5/13-5/22 schedule 上（详见 `PLAN_MoS.md`）。
>
> **三个 paper headline 数字**：
> 1. **Fig 15**：Qwen 4B 上 codetwice (+0.022) vs 4round (+0.388) = **18× isolation drop ratio**（cross-seed seed=43 复测 16.5×）
> 2. **Fig 15-Llama**：Llama 8B 上 codetwice (-0.032) vs 4round (+0.893) = abs Δ 0.925 = **2.5× Qwen 0.366**
> 3. **§6 MoS (Mix of Speculators)**：将 forgetting 从训练-时问题转成 inference-time routing 问题（specialist 训练 + router + bench 详见 §6；实验数据 5/22 回填）
>
> AL 数值统一 trainer 约定 floor=0；SGLang frozen-eval 原始 floor=1 在
> `analysis/frozen_eval_trajectory.py` 自动 −1.0 转 floor=0。
>
> 实验运行细节、SLURM job log、bug catalog 在 `README.md`，本文件只放 paper 内容。

**核心论点**：把 EAGLE3 draft 训练从 *offline shuffle* 改为 *online sequential*，
让 draft 跟随真实 traffic 持续更新，会暴露一个新的问题：**domain-shift
forgetting**——draft 在新 domain 上训练时丢失旧 domain 的接受率能力。本工作
(1) 证明这一现象存在并量化幅度，(2) 通过 codetwice vs 4round 的
byte-identical 控制实验做 causal isolation，(3) 提出 **Mix of Speculators
(MoS)** 作为 inference-time mitigation。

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
| 3 | **Mitigation —— Mix of Speculators (MoS)**：N 个 frozen specialist drafts + router，把 forgetting 从训练问题转成 inference-time routing 问题，对 traffic 非侵入式 | (实验数据 5/22 回填) |
| 4 | **机制分析**：per-layer Frobenius 显示 attn_k 是 late-training 位移最大层；engineering ablation 排除工程超参 artifact | attn_k 0.132 > attn_q 0.120 > attn_v 0.057 |

### 1.3 Research questions

- **RQ1 — 存在性**：online sequential 下 draft 在跨域切换时是否真的有
  forgetting？
- **RQ2 — 量化**：丢多少？re-exposure 能恢复多少？多轮重曝时 dynamics 怎么演化？
- **RQ3 — 缓解**：什么样的 mitigation 既有效又 production deployable？我们
  提出 **Mix of Speculators (MoS)**：用多个 frozen specialist drafts + 一个
  轻量 router 取代单个 online-trained draft，把 forgetting 从训练问题转成
  inference-time routing 问题。

### 1.4 论文定位与 production 相关性

Aurora 的 HTTP-callback per-step gradient update 是 *worst-case stress test*：
去掉了 production 中常见的 forgetting 缓解机制（offline batching / multi-domain
mini-batch shuffling / 周期性 retraining）。这种严苛 setup 让我们能在严格
controlled 环境下量化 forgetting 现象。

production 流量的 domain-shift 特性是常态：

- **Together.ai Aurora 公告 (2025)** 把 online speculator training 的动机定为
  *traffic 分布在 product feature / customer cohort 间漂移的速度比 offline
  retrain cycle 还快*。
- **OpenAI dev usage report 2024 / Anthropic Claude usage stats** 显示 ~70%
  请求集中在 3-5 domain（code/chat/analysis），但 domain boundary intra-day
  漂移。
- **vLLM benchmarking dashboards / 公开 Kubernetes LLM workload traces** 展示
  weekly seasonality + sudden intra-hour shift。

§6 提出的 MoS（Mix of Speculators）方案利用 production traffic 的这一 domain
集中性：把 forgetting 的难题从 *训练时 weight drift* 转成 *inference-time
routing*，对 production pipeline 是非侵入式部署。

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
spec dec 上量化清楚 + 给出 4 种 traffic shape 测度协议 + 提出 MoS inference-time
mitigation。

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
- 所有 code/data 在 GitHub branch（详见 `README.md`）。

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

**度量**：每个 domain 的 forgetting drop = *R1/X 段最后 1000 reqs 的平均 AL*
减 *R2/X 段最前 1000 reqs 的平均 AL*。drop > 0 表示 trainer 在 4 段非-X
domain 训练后回到 X 时 acceptance 减少了——即真 forgetting。

**Per-domain forgetting drops (Qwen 4B seed=42)**：

| Domain | R1/X 末 (last 1k reqs) | R2/X 头 (first 1k reqs) | drop = forgetting |
|---|---:|---:|---:|
| math | 3.140 | 2.523 | **+0.617** |
| code | 1.983 | 1.649 | +0.335 |
| commonsense | 2.189 | 1.857 | +0.332 |
| finance | 1.803 | 1.651 | +0.152 |
| chat | 1.758 | 1.712 | +0.046 |
| **mean** |  |  | **+0.296** |

5/5 domain drop 全部 > 0：每个 domain 在 *离开后再回来* 都损失了一截
acceptance。drop 大小随 domain ceiling 排序（math > code/cs > fin/chat）。

**Cross-seed 复测 (seed=43)**：5 个 domain drop 是 +0.618 / +0.349 / +0.330 /
+0.158 / +0.057，mean +0.302（与 seed=42 mean +0.296 差 +0.006）。**主结论
跨 seed 完全 reproducible**。

![Fig 3: sequential live-AL 240K-req trajectory，10 段 domain 色背景，每个段交界都有可见 drop](figures/sequential_seed42/06_AL_vs_requests.png)

![Fig 4: per-domain forgetting drop（Qwen 4B sequential, seed=42 + seed=43），5/5 domain 全部 >0；drop 大小随 domain AL ceiling 排序](figures/sequential_forgetting/seq_vs_shuf_4run.png)

### 4.3 Sequential vs Shuffled —— 控制：forgetting 来自 isolation，不是数据顺序

**问题**：如果把同样 240K reqs 在每段内 5-domain 均匀混合（shuffled，无
isolation），forgetting 应该消失。

**度量**（同 §4.2）：每个 "positional" segment 的 R1/X end (last 1k) − R2/X start
(first 1k)。shuffled 的 segment 名是位置标签，每段都是 5-domain 均匀混合，所以
R1/X 与 R2/X 两段的内容几乎一样（都是 mixed）；如果训练只是单调 learning，drop
应该 ≤ 0（R2 起点 ≥ R1 终点）。

**结果（4 run × 5 domain）**：

| | math | code | cs | fin | chat | mean |
|---|---:|---:|---:|---:|---:|---:|
| sequential seed=42 | +0.617 | +0.335 | +0.332 | +0.152 | +0.046 | **+0.296** |
| sequential seed=43 | +0.618 | +0.349 | +0.330 | +0.158 | +0.057 | +0.302 |
| shuffled seed=42 | −0.493 | −0.185 | −0.223 | −0.235 | −0.322 | **−0.291** |
| shuffled seed=43 | −0.500 | −0.177 | −0.225 | −0.256 | −0.334 | −0.298 |

→ **sequential 的 5/5 domain drop 都 > 0（forgetting）；shuffled 的 5/5 domain
drop 都 < 0（持续 learning，没有 forgetting 可言）**。两个 run set 跨 seed 都
高度 reproducible。这是 forgetting 由 *isolation* 引起的清晰 control 证据。

![Fig 6: sequential vs shuffled live-AL trajectory overlay（4-run）](figures/comparison_runs/04_trajectories_with_seq_shading.png)

![Fig 7: per-domain forgetting drop —— sequential 4 run 全 >0、shuffled 4 run 全 <0](figures/sequential_forgetting/seq_vs_shuf_4run.png)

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
相同 TRAFFIC_SEQ。跑了 sequential / codetwice / 4round 三个 shape。

### 5.1 Sequential —— per-domain forgetting drop, Qwen vs Llama

度量与 §4.2 完全一致：drop = R1/X 末段 (last 1k reqs) − R2/X 头段 (first 1k reqs)。

| Domain | Qwen 4B drop | Llama 8B drop |
|---|---:|---:|
| math | +0.617 | **+0.698** |
| code | +0.335 | **+0.823** |
| commonsense | +0.332 | +0.055 |
| finance | +0.152 | +0.244 |
| chat | +0.046 | +0.073 |
| **mean** | **+0.296** | **+0.379** |

- Llama mean drop 比 Qwen 高 +0.083（**8B target 整体 forgetting 更严重**）。
- code 列上差距最大：Llama +0.823 vs Qwen +0.335（2.5×）—— 跟 §5.4 跨域
  isolation effect Llama 比 Qwen 高 2.5× 同向。
- commonsense 在 Llama 上反而很小 (+0.055)，单 seed 噪声范围；用 cross-seed
  收紧需要 Llama seed=43（未做）。

![Fig 23-Llama: per-domain forgetting drop 对比 Qwen 4B vs Llama 8B](figures/sequential_forgetting/qwen_vs_llama_sequential.png)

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

§4-§5 量化清楚：单个 draft 在 5-domain sequential traffic 上训完 R1，每个
domain 在 R2 重新出现时都要丢一截 acceptance（Qwen 平均 +0.30，Llama 平均
+0.38）。**根本原因**是 draft 一直在动——它在新 domain 上拟合的同时丢掉了
旧 domain 的能力。

**MoS 思路**：训 5 个独立的 draft（每个只在一个 domain 上训），训完就 *冻结*
不再更新。inference 时来一个 request，由一个 router 决定调用哪个 draft。
draft 既然不更新，就不会被新 domain 训坏——forgetting 从训练问题变成
inference-time routing 问题。

### 6.1 实验设计（直说要做什么）

**(1) 训 5 个 specialist draft**

每个 specialist 对应一个 domain，从 random init 开始用 *只属于自己 domain
的数据* 训到收敛：

| Specialist | 训练数据 | 训练量 | 期望 self-domain AL |
|---|---|---|---:|
| math 专家 | `round1/math.jsonl` | 24K reqs（与 §4.2 sequential 第一段完全一样） | ≥ 3.11（§4.2 sequential R1/math 末段水平） |
| code 专家 | `round1/code.jsonl` | 24K reqs | ≥ 2.01 |
| commonsense 专家 | `round1/commonsense.jsonl` | 24K reqs | ≥ 2.17 |
| finance 专家 | `round1/finance.jsonl` | 24K reqs | ≥ 1.78 |
| chat 专家 | `round1/chat.jsonl` | 24K reqs | ≥ 1.77 |

**关键控制变量**：用与 §4.2 sequential R1 *完全一样的 24K reqs 数据 + 一样的
random init + 一样的 lr / batch_size / seed*。**唯一改的是 traffic shape**——
sequential 是 5 domain 串起来 120K 然后再 round 2 重复，MoS 是 5 个独立单
domain 24K。这样 specialist 的 self-domain AL 应该至少等于 sequential 在该
domain R1 段末的水平（specialist 没有跨域干扰），如果反而更低就说明 24K reqs
不够单独训出一个能用的 specialist，需要重新评估方案。

**保持同样数据量、不刻意训到 overfit**：sequential R1 的每段是 24K reqs，
specialist 也是 24K reqs。不延长训练量。这样跟 §4.2 是 1-to-1 控制变量
ablation。

**(2) Router —— 来一个 request 怎么选 draft**

测 3 种 router，从简到繁：

- **Oracle router**：每个 request 我们知道它属于哪个 domain（test set 自带
  label），直接选对应 specialist。**实际部署用不了**，只用作 *上限*——告诉
  我们 "如果 routing 100% 准确，MoS 能做到多好"。
- **Heuristic router**：基于 prompt 的零样本分类（看 prompt 前几个 token /
  instruction 模板格式 → 推断 domain）。**production 可部署**——0 训练成本，
  几行 if-else 实现。
- **Ensemble (no router)**：5 个 specialist 同时 forward，取最长 accept。
  **严格上界**——给出 "如果允许多花 5× memory + 10% latency，MoS 上限多高"。
  production 不一定接受 5× memory，所以仅作参考数字，不主推。

**Router 的训练**：Heuristic 是规则匹配，不需要训练。Oracle 直接读 ground-truth
label。Ensemble 不需要 router。**所以 §6 实验里没有 "训一个 router 模型" 的
环节**——三种 variant 都是 "用现成的 / 规则的 / 暴力的" 路由方式。在本次实验
范围内不做学习型 router（学习型 router 留作 follow-up）。

**(3) 怎么 bench**

两个 bench：

| Bench | 做什么 | 看什么 |
|---|---|---|
| **5×5 cross-domain matrix** | 每个 specialist × 每个 frozen eval domain pool 跑 200-400 unseen prompts | 验证 specialist 在自己 domain 上 AL 高、在别 domain 上 AL 低（specialization 起作用） |
| **Production-realistic mixed traffic** | 用 §4.2 sequential 完整 240K traffic 跑：单 online draft (B1) / frozen pretrained-on-all draft (B2) / MoS-Oracle / MoS-Heuristic / MoS-Ensemble，测端到端 mean AL + tokens/sec | paper headline 数字：MoS-Heuristic 应该高于 B1 + B2 |

### 6.2 期望结果

| 系统 | mean AL on 240K mixed traffic | 备注 |
|---|---:|---|
| B1 single online-trained draft | 2.40（§4.2 R2 mean） | forgetting cap 住 |
| B2 frozen pretrained-on-all draft | ~2.30（§3 baseline_round1） | 没有 per-domain 特化 |
| **MoS-Oracle** | ≥ 2.55 | router 完美时的 MoS 上限 |
| **MoS-Heuristic** | ≥ 2.50 | production-deployable，paper 主推 |
| MoS-Ensemble | 严格上界 | 5× memory，仅作参考 |

数据 5/22 回填。如果 MoS-Heuristic ≥ B1 + 0.10 AL，就能在 paper 里 claim
"换一种部署方式比 online finetune 更稳定"。

### 6.3 当前面临的 open questions

下面 3 个问题需要在动手训 specialist 之前定下来：

1. **specialist 数据量该不该等于 sequential 单段（24K）？**
   - 倾向：是。这样跟 §4.2 baseline 是 1-to-1 控制，结果干净。
   - 反方：specialist 单 domain 24K 可能不够 saturate，导致 self-domain AL
     低于 sequential R1-end。如果 sanity check 出现这种情况就改成 *训到
     val-AL plateau*（可能 48K-72K reqs），这时与 sequential 不再 1-to-1 但
     更能 surface MoS 的真实潜力。
2. **router 用 Heuristic 还是顺手训一个轻量 classifier？**
   - 倾向：Heuristic 优先，足够支撑 paper 主推。学习型 classifier 留 follow-up
     （多一个训练 + 调参环节，scope 会爆）。
3. **要不要做 Llama 8B specialist？**
   - 倾向：当前 paper 只做 Qwen 4B。Llama 8B specialist 每个 ~5h × 5 = 25h
     额外 GPU；deadline 前若 Qwen 主结果出来再决定要不要补。

如果 3 个问题都按倾向方案走，§6 实验是：5 specialist (Qwen) + 3 router
variant + 2 bench → 总 GPU ~12-15h，能在 5/22 前完成。

---

## 7. Mechanism Analyses

### 7.1 Per-layer Frobenius weight movement —— forgetting 集中在哪一层？

**用的什么数据**：`phase6_4round_codereuse_seed42` 这个 run（**Qwen 4B target，
seed 42**，不是 Llama）。Aurora trainer 一共跑 60K step、20 个 segment，每 500
step 落盘一个 EAGLE3 draft ckpt → 共 120 个 ckpt。每个 ckpt 落在
`ckpts/phase6_4round_codereuse_seed42/iter_<step>/hf/model.safetensors`，**保存
的就是整个 EAGLE3 draft 的 state_dict**（DCP→HF convert 后），不是某种中间
activation 或 gradient——就是模型权重本身。

**11 个层组从哪来**：直接对 safetensors 文件 list keys，得到 EAGLE3 draft
有以下 named parameters（架构由 `configs/qwen3-4B-eagle3.json` 定义，**1 个
midlayer transformer block + 输入 fc + 输出 lm_head + 4 个 layernorm**）：

```
embed_tokens.weight                      → embed
fc.weight                                → fc            (输入 fusion 投影)
midlayer.self_attn.q_proj.weight         → attn_q
midlayer.self_attn.k_proj.weight         → attn_k
midlayer.self_attn.v_proj.weight         → attn_v
midlayer.self_attn.o_proj.weight         → attn_o
midlayer.mlp.gate_proj.weight            → mlp_gate
midlayer.mlp.up_proj.weight              → mlp_up
midlayer.mlp.down_proj.weight            → mlp_down
midlayer.input_layernorm.weight          ┐
midlayer.post_attention_layernorm.weight ├─ → layernorm  (4 个 norm 合并)
midlayer.hidden_norm.weight              │
norm.weight                              ┘
lm_head.weight                           → lm_head
```

**11 组就是 EAGLE3 draft architecture 的所有可学习参数**（embedding 1 + 输入 fc
1 + attn 4 + mlp 3 + layernorm 1 合并组 + lm_head 1 = 11）。不是人为分组、不是
"按某个理由挑出来的子集"——是把 state_dict 全部 named params 按结构归类，11 组
覆盖 100% 参数。代码在 `analysis/per_layer_forgetting.py` line 52-70 的
`LAYER_GROUPS` dict。

**怎么算**：对每对相邻 ckpt（120 个 ckpt → 119 个相邻 pair），每组按 Frobenius
范数算相对位移：

```
relative_movement = ‖W_{t+500} − W_t‖_F  /  ‖W_t‖_F
```

按 step→unix 时间戳把每个 pair 映射到训练时所属的 20 个 segment 之一，得到
20 segment × 11 层组 = 220 个数据点的 heatmap。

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

**用的什么数据**：bench wave 在每个 EAGLE3 draft ckpt 上对 5 个 frozen-eval
domain 各跑 360-1200 个 prompt，跑 SGLang HTTP server + spec-decoding，记录
**tok/s**（output throughput，含 bonus token，这是 production 真实速率）。一共
4 个 run × 5 eval domain = 20 cell（codetwice chat 列没有 cross-seg trough，
列入 cell 但 cost 无意义，列在表里 = 18 行有效数据）。

**先画 trajectory**——固定 eval domain 不变（例如 frozen-eval 始终是 math），
看 trainer 切换不同训练 domain 时 math 的 tok/s 怎么变；x 轴是 ckpt step，
背景颜色是当时 trainer 所处的 segment：

![Fig 35a: codetwice (Qwen 4B) 解码吞吐 trajectory（6 段背景；trainer 离开某 domain 时该 domain 的 tok/s 立刻下跌）](figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png)

![Fig 35b: 4round (Qwen 4B) 解码吞吐 trajectory（20 段；code 4 轮锚定，每轮先升后跌，4 轮峰值递增 saturating）](figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png)

**再聚合成单一 cost 数字**——`cost = (peak − trough) / peak × 100%`，peak
取 trainer *正在训该 eval domain 的 segment* 内的 tok/s 最大值，trough 取
首次 self-segment 之后的非-self segment 内的 tok/s 最小值。同样 4 run × 5
domain = 18 个有效 cell：

![Fig 35c: per-domain throughput cost 4 run (Qwen/Llama × codetwice/4round) × 5 domain](figures/throughput_analysis/cost_bars_4target_2shape.png)

**3 个一眼能看出来的事**：

1. **4round 比 codetwice 蓝/红同色 bar 全部更高**：例 Qwen math 16.6% →
   28.8%、code 9.0% → 20.6%；Llama math 12.7% → 34.9%。只有 isolation gap
   变了（codetwice g=0，4round g=4）—— **isolation gap 变长，throughput cost
   就变大**，与 §4.5 18× AL drop ratio 同向。
2. **左 panel codetwice 只有 math/code 两列高，右两列接近 0**——前面 §4.4
   也是 math/code 自跌幅最大、cs/fin/chat drop 在 noise floor 内，**throughput
   测出来的 forgetting 跟 AL 测出来的同 domain pattern 一致**（forgetting 不
   是某个 metric 特有的 artifact）。
3. **每对相同 domain 红 bar ≥ 蓝 bar**：4round 上 math 28.8% (Qwen) → 34.9%
   (Llama)、code 20.6% → 29.6%；codetwice 上 code 9.0% → 13.5%。**Llama 8B
   forgetting cost 在所有 cell 上都 ≥ Qwen 4B**，"大模型记得多但忘得也多" 在
   throughput 上同向（与 §5.3 cross-target AL 同向）。

**production headline**：Qwen 4B 4round math 28.8%——训完一段 math 后再隔
4 段非 math，math throughput 被拉掉近 1/3。

完整数据表（18 个 cell × 4 列）落在
`figures/throughput_analysis/production_cost_per_run_domain.csv`。

### 7.3 Engineering ablation —— 排除 "工程 artifact" 假说

**reviewer 会问什么**：你看到的 forgetting 会不会其实是 Aurora 的工程实现
artifact？per-step gradient update 太激进、缺 weight decay，导致权重被新 batch
持续覆盖；换成 N-step accumulate 或加 L2 正则可能就没了。

**这个 ablation 在测什么、用什么数据**：在 **codetwice 6 段** 上跑 3 个
variant，**每个 variant 跟 baseline 比只改一个工程超参**，其它（target=Qwen 4B、
seed=42、TRAFFIC_SEQ、per_seg=24K、lr）完全一致。指标用 codetwice 的
**drop_btw = AL_end(code¹) − AL_start(code²)**——end_code¹ 取 round1 code 段
末尾 1k 请求平均，start_code² 取 round2 code 段开头 1k 请求平均，**正值表示
"练完 code 之后中间隔了 cs/fin 后再回来 code 时 AL 跌了多少"**，跟 §4.2 同
metric。

| Variant | 改了什么（只改一项） | 用的数据 / 来源 run | drop_btw |
|---|---|---|---:|
| **A** baseline | per-step update（Aurora 默认） | `phase6_codetwice_seed42`（seed=42） | +0.0219 |
| **B** grad-accum | `draft_accumulation_steps=8`（每 8 个 micro-batch 才 step） | `phase4_codetwice_grad_accum_8` | +0.0275 |
| **C** weight-decay | AdamW `weight_decay=0.01`（L2 正则） | `phase4_codetwice_wd_0p01` | +0.0235 |

**噪声底怎么定**：拿 codetwice 跨 seed delta 当 noise floor——seed=42 +0.0219
vs seed=43 +0.0237 (`phase6_codetwice_seed43`)，**delta = 0.0018，1σ ~0.0013**
（two-sample）。任何 variant 与 A 的 |Δ| < 0.0018 都视作不可区分。

**对照表 + 解读**：

| Variant | drop_btw | Δ vs A (=+0.0219) | 与噪声底 0.0018 比 | 解读 |
|---|---:|---:|---:|---|
| B grad-accum | +0.0275 | **+0.0056** | 3.1× | accumulate=8 让 drop 比 per-step 多 ~25%；高于噪声但仍很小 |
| C weight-decay | +0.0235 | +0.0015 | 0.8× | 在噪声底以内；weight_decay=0.01 对 drop 没可检测影响 |

**关键判断（用 4round 数据校准 magnitude）**：3 个 variant 的 drop 都落在
0.022-0.028 区间，而 §4.5 的 4round code anchor R1→R2 cross-round drop =
**+0.39**（同样 metric，同样 Qwen 4B seed=42，唯一差别就是 isolation gap
g=0→g=4）。**0.39 / 0.0275 = 14×**——

> 即便把工程超参 effect 算到最大 (B variant)，也只能 explain 4round 跨域
> isolation drop 的 1/14。剩下的 13/14 是 isolation gap 本身造成的，**不
> 是工程 artifact**。

更直接的对照：把 A/B/C 三个 codetwice drop（最大 0.0275）跟 4round 跨域 drop
0.39 放同一根 y 轴 → Fig 36 右 panel 三个矮 bar（< 0.03）vs 一根高 bar（0.39），
肉眼即可判定 isolation drop 完全不在工程超参可解释的范围内。

![Fig 36: 3-way 工程消融 — left panel A/B/C drop 全部 < 0.03（噪声底 0.0018 的 1-3×内）；right panel 同 y 轴叠加 4round code anchor cross-round drop +0.39，14× 差距，工程超参不能解释 isolation forgetting](figures/engineering_ablation/3way_drop_comparison.png)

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

**RQ3 (mitigation)** — **Mix of Speculators (MoS)**：N 个 frozen specialist
drafts + 一个轻量 router，在 inference time 解决 forgetting，不修改 traffic
shape、不注入合成请求、对 production pipeline 是非侵入式部署。Specialist
self-domain AL 应 ≥ §4.2 sequential R1-end-AL（无跨域 forgetting cap）；
production-realistic mixed-traffic bench 上 MoS-Heuristic 应显著高于
single-online sequential baseline。详见 §6（实验数据 5/22 回填）。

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
| 6 | §4.3 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | seq vs shuffle live-AL overlay (4-run) |
| 7 | §4.3 | `figures/sequential_forgetting/seq_vs_shuf_4run.png` | per-domain drop = R1/X end − R2/X start (4-run); seq 5/5 +, shuf 5/5 − |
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
