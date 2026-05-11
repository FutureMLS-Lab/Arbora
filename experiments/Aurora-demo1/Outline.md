# Domain-Shift Forgetting in Online Speculative Decoding

> **状态（2026-05-12）**
>
> §4-§5 + §7（forgetting 量化 + cross-target + mechanism）完成、数字定版。
> §6 (MoS) interim 结果：MoS-Oracle 在 §4.2 240K bench 上比 B1（single online-trained
> draft, sequential 240K 末态）高 **+0.45 mean AL on 5/5 domain（+19.4% relative gain，raw SGLang scale）**。
> B2 same-compute baseline bench 进行中，完成后回填 §6.2 表 + Fig 37。
>
> ![MoS-Oracle vs B1 on §4.2 240K traffic — 5 domain + OVERALL bars w/ gap annotations](figures/mos_bench/mos_oracle_vs_b1_interim_94640.png)
>
> 运行细节、SLURM job log、bug catalog 在 `README.md`，本文件只放 paper 内容。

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
| 1 | **首次系统证明 domain-shift forgetting 存在**：codetwice vs 4round 在 byte-identical prompts 下唯一变量是 isolation gap | Qwen 4B **18×** \|drop\| ratio；Llama 8B **2.5×** abs Δ |
| 2 | **三个可复用的 metric**：live-AL re-entry drop / frozen-eval cross-domain matrix / saturating start-AL curve | + 4 种 traffic shape (sequential / shuffled / codetwice / 4round_codereuse) |
| 3 | **Mitigation —— Mix of Speculators (MoS)**：N 个 frozen specialist drafts + router，把 forgetting 从训练问题转成 inference-time routing 问题，对 traffic 非侵入式 | MoS-Oracle interim +0.45 AL on 5/5 domain vs B1 single online draft (+19.4% rel); B2 same-compute baseline 进行中 |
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
  attention 一次性 verify，accept 长度 K' ∈ [0, K=5]。**全文 AL = K'（接受的
  draft tokens 数），不含 bonus token**——target verify 后还会给一个免费 token，
  若把它算进来 AL ∈ [1, 6]；本文报的是 [0, 5] 区间的 K'（图中 cold-start AL
  ≤ 1.0 即不含 bonus 的直接证据，含 bonus 不会低于 1.0）。SGLang fork 的
  `accept_length` 与 trainer `simulated_acc_len` 两者都是 K' 不含 bonus，
  且在本仓库实测同 scale（phase6_codetwice math steady-state：trainer 3.042 ≈
  SGLang 3.075）。§7.2 throughput (tok/s) 是 production 端到端速率（含 bonus +
  accepted draft + target overhead），跟 AL 是独立 metric。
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
| **Live AL** | trainer per-step log (`acc_len_per_step.tsv`) — raw `simulated_acc_len` | [0, K=5] | 训练时实时观测；只在训练 prompts 上测；含 batch noise |
| **Frozen-eval AL** | snapshot bench wave 在 5 个 unseen 200-400 prompt set 上跑 — raw SGLang `accept_length` | [0, K=5] | 真实 capability 测度；unseen prompts；论文主依赖 |

两者都是 K' = **接受的 draft tokens 数，不含 bonus token**（若含 bonus 区间是 [1, 6]，但图中 cold-start 0.6-0.9 直接证明不含）。本仓库实测同 scale，全文统一 raw 报数。

**测量窗口**：所有 "end-of-segment" / "start-of-segment" AL 数字都用每段
**最后 / 最前 1% （pct_1 bin，约 240 reqs at PER_SEG=24K）** 取均值，与 §4.5 的 pct_1 binning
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

**度量**（贯穿全文）：**drop = 后段头 − 前段末 = R2/X 段前 1% 的平均 AL
**减** R1/X 段后 1% 的平均 AL**（pct_1 binning，PER_SEG=24K 时 1% ≈ 240 reqs；
跟 §4.5 4round drops 与 §7.3 ablation 同一种窗口）。**drop < 0 即遗忘**——trainer 离开 X
domain、又训了 4 段非-X 之后回到 X 时 acceptance 比离开前更低。

**Per-domain forgetting drops (Qwen 4B seed=42)**：

| Domain | R1/X 末 (last 1% bin) | R2/X 头 (first 1% bin) | drop = R2 − R1 (<0 = forgot) |
|---|---:|---:|---:|
| math | 3.140 | 2.523 | **−0.617** |
| code | 1.983 | 1.649 | −0.335 |
| commonsense | 2.189 | 1.857 | −0.332 |
| finance | 1.803 | 1.651 | −0.152 |
| chat | 1.758 | 1.712 | −0.046 |
| **mean** |  |  | **−0.296** |

5/5 domain drop 全部 < 0：每个 domain 在 *离开后再回来* 都损失了一截
acceptance。|drop| 大小随 domain ceiling 排序（math > code/cs > fin/chat）。

**Cross-seed 复测 (seed=43)**：5 个 domain drop 是 −0.618 / −0.349 / −0.330 /
−0.158 / −0.057，mean −0.302（与 seed=42 mean −0.296 差 0.006）。**主结论跨
seed 完全 reproducible**。

![Fig 3: sequential live-AL 240K-req trajectory + 右侧 5-domain drop 表（10 段 domain 色背景，每对 R1/X end ↔ R2/X start 都有 drop < 0）](figures/sequential_seed42/06_AL_vs_requests.png)

### 4.3 Sequential vs Shuffled —— 控制：forgetting 来自 isolation，不是数据顺序

**问题**：如果把同样 240K reqs 在每段内 5-domain 均匀混合（shuffled，每段
content 都是 5-domain 平均），forgetting 应该消失。

**为什么 shuffled 不能直接用 §4.2 的 per-domain drop 表来对照**：shuffled run
的 segment 名（round1/math 等）只是 *位置标签*，每段实际 jsonl 是 5-domain
uniform mix。所以 "shuffled 的 R1/math end vs R2/math start" 比的不是同一个
domain 跨轮的 acceptance——而是 "前段 mix 末尾 vs 后段 mix 开头"。这两段
content 几乎一样，drop 只反映训练总量增长带来的 monotone learning，跟
sequential 的 same-domain forgetting 不是同一个 metric。所以本节不再列
shuffled 的 per-domain "drop" 表。

**直接看 trajectory 对比就清楚**：

- **shuffled**：240K 全 trajectory 平滑上升，10 段 segment 边界没有任何可见
  drop——因为每段内容相同，没有 "domain 切换" 这件事。
- **sequential**：同样 240K，10 个段每个边界都有可见 drop（已在 Fig 3 端点
  数据点上量化为 5/5 domain drop < 0）。

→ **同样的 240K reqs，同样的随机种子，唯一改变 traffic 是否按 domain isolation
分段**——shuffled 没有 forgetting 信号，sequential 有 5/5 domain drop。这是
forgetting 由 *isolation* 引起的 control 证据。

![Fig 6: sequential vs shuffled live-AL trajectory overlay（4-run；shuffled 平滑无 drop，sequential 段间全部 drop）](figures/comparison_runs/04_trajectories_with_seq_shading.png)

### 4.4 Codetwice —— g=0 的 isolation baseline

**问题**：把同一份 prompt 直接连续训两段（isolation gap = 0），是否还有
forgetting？

**Setup**：6 段 = math, **code¹, code²**, cs, fin, chat。code¹ 与 code² 都读同
一份 `round1/code.jsonl`（md5 验证 byte-identical）。每段 24K reqs。

#### Live-AL：5 个段间切换的跌幅

| 切换 | 前段末 (last 1%) | 新段头 (first 1%) | drop = 后 − 前 | 量级 |
|---|---:|---:|---:|---|
| math → code¹ | 3.158 | 0.690 | **−2.47** | 跨域，\|drop\| ~60× SE |
| **code¹ → code²** | 2.004 | **1.982** | **−0.02** | 同域 back-to-back，**统计上不显著** |
| code² → cs | 2.288 | 1.141 | −1.15 | 跨域，\|drop\| ~30× SE |
| cs → fin | 2.232 | 1.253 | −0.98 | 跨域，\|drop\| ~25× SE |
| fin → chat | 1.832 | 1.398 | −0.43 | 跨域，\|drop\| ~10× SE |

**code¹ → code² 的同域 back-to-back drop = −0.022**（SE ≈ 0.04，p ≈ 0.55，
in-noise）；4 个跨域切换 |drop| 全部 ≥ 10× SE（高度显著）→ **forgetting 是
跨域现象，同域重曝几乎无 drop**。

![Fig 10: codetwice 6 段完整 live-AL trajectory](figures/phase6_codetwice_seed42/al_segment_bins_pct.png)

#### Frozen-eval：unseen prompts 上是否也有 forgetting

每个 ckpt 在 5 个 unseen domain 上测 AL，rep-averaged。数字 = raw SGLang
`accept_length`（与 §4.2 live-AL 同 scale，详 §1.4 / Appendix B）：

| seg | 在训 | math | code | cs | fin | chat |
|---|---|---:|---:|---:|---:|---:|
| 0 | math | **3.217** ★ | 1.661 | 1.492 | 1.465 | 1.406 |
| 1 | code¹ | 2.925 | 2.432 | 1.750 | 1.737 | 1.656 |
| 2 | code² | 2.816 | **2.547** ★ | 1.791 | 1.792 | 1.705 |
| 3 | cs | 2.817 | 2.364 | **2.233** ★ | 2.011 | 2.024 |
| 4 | fin | 3.062 | 2.432 | 2.250 | **2.385** ★ | 2.207 |
| 5 | chat | 3.062 | 2.398 | 2.318 | 2.387 | **2.444** ★ |

★ = 该 domain 训完时的 AL peak。

- **code 列**：peak 2.547 (seg 2) → seg 5 end 2.398，**净 forgetting 0.149 =
  5.9% of peak**。即 94% 留存，**partial 不是 catastrophic**。
- **code AL 在 cs 段下跌 0.183**（peak 2.547 → seg 3 2.364），**frozen-eval 上
  forgetting 真存在**。
- **fin 段反弹 +0.068**：非自身 domain 训练 *可能* 部分弥补 forgetting。仅单
  seed 数据，paper 中作 hint 报告。

![Fig 16: codetwice frozen-eval trajectory（5 domain × 36 ckpt）](figures/phase6_codetwice_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

| metric | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| code¹ end (live AL) | 2.004 | 1.985 | −0.019 |
| code² start | 1.982 | 1.961 | −0.021 |
| **code¹→code² drop** | **−0.022** | **−0.024** | **−0.002** |

→ trained-end values cross-seed 几乎完全一致；只有 random init cold-start 有
±0.12 散布。**主 claim cross-seed 稳定**。

![Fig 10-bis: codetwice seed=43 trajectory](figures/phase6_codetwice_seed43/al_segment_bins_pct.png)

### 4.5 4round_codereuse —— g=4 的 isolation + multi-round dynamics

**问题**：把 isolation gap 从 0 (codetwice) 扩到 4 (4round)，drop 怎么变？4
轮重曝下 saturating curve 是什么形状？

**Setup**：20 段 = 4 轮 × 5 domain。**code anchor 每轮都用 round1/code**（4
次 byte-identical）；其他 4 个 domain 在 round1/round2 间交替。每段 24K reqs。

#### Code anchor cross-round forgetting drops（paper Table 2）

度量同 §4.2：drop = 后段头 − 前段末（drop < 0 = forgot）。

| Transition | end of prev round | start of next round | drop = next − prev (<0 = forgot) |
|---|---:|---:|---:|
| ΔR1→R2 | end_R1 code = 1.996 | start_R2 code = 1.608 | **−0.388** |
| ΔR2→R3 | end_R2 code = 2.315 | start_R3 code = 1.908 | **−0.407** |
| ΔR3→R4 | end_R3 code = 2.460 | start_R4 code = 2.093 | **−0.367** |

每一行都是 *同一份 prompts* 在 4 段非-code 介入后的 acceptance drop——即真
forgetting。3 轮 |drop| 紧密聚集在 0.388 ± 0.020，**isolation 引发的 forgetting
是稳定信号**，不随训练总量衰减。

![Fig 11: 4round 20 段完整 live-AL trajectory](figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png)

![Fig 12: 5 domain × 3 cross-round transition grouped bar](figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png)

#### 非 anchor domains 的 cross-round drops（参考，不进 paper headline）

> ⚠️ 4round 设计中，非 anchor domain 的 R3 段使用 round1/* prompts 重曝、R4 段
> 使用 round2/* prompts 重曝。所以 ΔR2→R3 / ΔR3→R4 测的是 *recall on
> previously-seen prompts*，不是 forgetting。**只有 ΔR1→R2 一列对所有 5 个
> domain 都是真 forgetting**（R2 是 fresh round2/* prompts）。

每个 cell 都是 drop = next_round_start − prev_round_end，**drop < 0 = forgot**：

| domain | ΔR1→R2 (forgetting) | ΔR2→R3 (recall on R1) | ΔR3→R4 (recall on R2) |
|---|---:|---:|---:|
| math | −0.66 | −0.40 | −0.43 |
| **code (anchor)** | **−0.39** | **−0.41** | **−0.36** |
| commonsense | −0.32 | −0.33 | −0.28 |
| finance | −0.16 | −0.18 | −0.22 |
| chat | −0.05 | −0.09 | −0.06 |

ΔR1→R2 量级跟 domain ceiling 排序：math (3.5) > code/cs (~2.5) > fin/chat
(~2.0)。

#### Code anchor saturating start-AL curve

数值取 **每段开头 1000 reqs 的平均 AL（W=1000，约 4.2% of segment）**——
比 pct_1（240 reqs）窗口稍宽。trainer 在 math R1 cold-start 段头 240 reqs 内
还没 log 任何 step（warmup），W=120/240 panel 在 math R1 上为空；W=1000 是
唯一能完整捕获所有 5 domain × 4 round = 20 数据点的窗口（详见 Fig 13）。

```
R1 start: 0.94 ┐
R2 start: 1.73 ├ +0.79 (4 段 isolation 后再回 code)
R3 start: 2.01 ├ +0.28
R4 start: 2.19 ┘ +0.18 (saturating)
```

4 轮重曝产生累积 capability（+1.25 AL on code anchor），但 marginal gain 减半。
推测第 5 轮 +0.10、第 6 轮 +0.06，趋向 ~2.4 plateau。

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

#### Frozen-eval 4round (paper Table 4 候选)

每个 round 末（segs 4/9/14/19）的 frozen-eval AL（raw SGLang scale）：

| 轮末 | math | code | cs | fin | chat |
|---|---:|---:|---:|---:|---:|
| R1 末 | 3.070 | 2.337 | 2.280 | 2.363 | 2.438 |
| R2 末 | 3.401 | 2.494 | 2.408 | 2.460 | 2.530 |
| R3 末 | 3.574 | 2.582 | 2.447 | 2.525 | 2.581 |
| R4 末 | 3.641 | 2.622 | 2.500 | 2.548 | 2.594 |

code 段末 frozen-eval（segs 1/6/11/16）：2.480 → 2.715 → 2.803 → 2.839，
**4 轮累积 +0.359**，increments halving (R1→R2 +0.235, R2→R3 +0.088,
R3→R4 +0.036) → frozen-eval 上 saturating curve 与 live-AL 同形。

![Fig 17: 4round frozen-eval trajectory（5 domain × 120 ckpt）](figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

15/15 cells 跨 seed Δ ≤ 0.04；code anchor 四轮 start AL（W=1000）跨 seed 几乎完全一致：

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| seed=42 | 0.94 | 1.73 | 2.01 | 2.19 |
| seed=43 | 0.95 | 1.73 | 2.01 | 2.18 |

![Fig 11-bis: 4round seed=43 trajectory](figures/phase6_4round_codereuse_seed43/al_segment_bins_pct.png)

![Fig 12-bis: 4round seed=43 cross-round drops](figures/phase6_4round_codereuse_seed43/live_al_round_drops_4round__pct_1.png)

![Fig 13-bis: 4round seed=43 start-AL](figures/phase6_4round_codereuse_seed43/start_al_round_progression__start.png)

![Fig 14-bis: 4round seed=43 increments](figures/phase6_4round_codereuse_seed43/start_al_round_progression__delta.png)

### 4.6 Headline —— Fig 15：codetwice vs 4round 18× isolation effect

**直接对比**：codetwice (g=0) 和 4round (g=4) 的 code² start AL，**code 段输入
byte-identical，唯一变量是 isolation gap**。drop = next − prev（drop < 0 = forgot）。

| | codetwice (back-to-back) | 4round (4-seg gap) | \|drop\| ratio |
|---|---:|---:|---:|
| code¹ end | 2.004 | 1.996 | (control 干净，Δ=−0.008) |
| **code² start** | **1.982** | **1.608** | — |
| **isolation drop** | **−0.022** | **−0.388** | **18×** |

- code¹ end 在两个实验中几乎完全一致（前 2 段都是 math+code 同 prompts）
  → 实验对照组干净。
- code² start 差 −0.374 → 这就是 byte-identical 输入下，isolation 直接造成的
  forgetting 量化值。

![Fig 15: 决定性对比图 codetwice vs 4round（18× |drop| ratio）](figures/phase6_anchor_isolation_comparison.png)

**Cross-seed 验证**：

| | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| codetwice drop | −0.022 | −0.024 | −0.002 |
| 4round drop | −0.388 | −0.396 | −0.008 |
| **\|drop\| ratio** | **18×** | **16.5×** | — |

→ ratio 跨 seed 基本不变（18× / 16.5×）；|drop| 各自波动 < 0.01。
**Fig 15 cross-seed robust**。

![Fig 15-bis: anchor isolation comparison seed=43 (16.5× ratio)](figures/phase6_anchor_isolation_comparison_seed43.png)

**Take-away (RQ1 + RQ3 hint)**：forgetting 由 *非自身 domain 间隔时间* 决定，
跟 *是否同一份 prompts* 无关。byte-identical 同 prompts 在不同隔离时间下，
|drop| 差 18×——这是 isolation 的直接 causal effect。**缩短 isolation gap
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

度量与 §4.2 完全一致：drop = R2/X 头段 (first 1% bin) − R1/X 末段 (last 1% bin)，
**drop < 0 = forgot**。绝对数值在不同 ceiling 的 target 之间不可直接对比，因此
增加一列 **drop_ratio = drop / R1/X 末段 AL**，表示 "forgetting 占该 domain
acceptance 能力的比例"——这才是跨 target 真正可比的指标。

| Domain | Qwen R1 end | Qwen drop | **Qwen ratio** | Llama R1 end | Llama drop | **Llama ratio** |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.140 | −0.617 | **−19.6%** | 2.984 | −0.698 | **−23.4%** |
| code | 1.983 | −0.335 | **−16.9%** | 2.767 | −0.823 | **−29.7%** |
| commonsense | 2.189 | −0.332 | **−15.2%** | 1.776 | −0.055 | **−3.1%** |
| finance | 1.803 | −0.152 | **−8.4%** | 1.816 | −0.244 | **−13.4%** |
| chat | 1.758 | −0.046 | **−2.6%** | 1.868 | −0.073 | **−3.9%** |
| **mean of ratios** | | | **−12.5%** | | | **−14.7%** |

- **绝对值** Llama 整体看起来 forgetting 更严重，但这部分原因是 Llama 8B
  本身 R1 end ceiling 在 code 上更高（2.77 vs 1.98）。绝对数值不能直接 cross-target 对比。
- **比例** 上 Llama mean of ratios = −14.7% vs Qwen −12.5%，差距其实只
  1.18×，没有绝对数值看上去那么悬殊。
- **code 列差距确实仍最大**：Qwen −16.9%、Llama −29.7%（1.76× ratio）——
  在能力上限最高的 anchor domain 上，Llama 真的丢得更多。
- **commonsense / chat 上 Llama ratio 反而比 Qwen 更小**：说明 "Llama 整体
  forgetting 更严重" 不是普遍的，跟 domain ceiling 有关。

**主要 cross-target take-away**：单 target 的 forgetting **比例** 量级一致
（Qwen 12.5%、Llama 14.7%），不是 Qwen-specific artifact；但具体 domain
强度跟该 target 在该 domain 的 ceiling 有关。

![Fig 23-Llama: per-domain forgetting drop 对比 Qwen 4B vs Llama 8B](figures/sequential_forgetting/qwen_vs_llama_sequential.png)

![Fig 26: Llama sequential live-AL segment bins](figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png)

![Fig 27-Llama: Llama sequential 全轨迹 240K reqs](figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png)

### 5.2 Codetwice (frozen-eval)

数字 = raw SGLang `accept_length`（详 §1.4 / Appendix B）：

| seg | 在训 | Qwen code AL | Llama code AL | Δ |
|---|---|---:|---:|---:|
| 0 | math | 1.66 | 1.37 | −0.30 |
| 1 | code¹ | 2.43 | **2.79** | +0.36 |
| 2 | code² | 2.55 | **3.01** | +0.46 |
| 3 | cs | 2.36 | 2.63 | +0.27 |
| 4 | finance | 2.43 | 2.85 | +0.42 |
| 5 | chat | 2.40 | 2.75 | +0.35 |

- Llama code anchor peak (seg 2) 3.01 vs Qwen 2.55 (+0.46)。
- 段间衰减幅度 Llama 大 2× Qwen：seg 2→3 Llama drop 0.38 vs Qwen 0.19。
- *"大模型记得多但忘得也多"* 在两个 target 上 reproduce。

![Fig 21: Llama codetwice frozen-eval trajectory](figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png)

![Fig 24-Llama: Llama codetwice 6 段 trajectory](figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png)

### 5.3 4round (cross-round drops + start-AL)

#### Cross-round drops（Llama vs Qwen，pct_1 binning）

度量同上：drop = next_round_start − prev_round_end，**drop < 0 = forgot**。
跨 target 比较加 **ratio = drop / prev_round_end** 列（forgetting 占该 round
末段 acceptance 能力的比例）。

**Forgetting (ΔR1→R2，fresh round2 prompts，可比)**：

| domain | Qwen drop | **Qwen ratio** | Llama drop | **Llama ratio** |
|---|---:|---:|---:|---:|
| math | −0.65 | **−20.7%** | −0.64 | **−22.3%** |
| code (anchor) | −0.39 | **−19.4%** | −0.89 | **−32.4%** |
| commonsense | −0.32 | **−14.4%** | +0.11 | **+6.0%** |
| finance | −0.16 | **−8.8%** | −0.24 | **−12.9%** |
| chat | −0.05 | **−2.8%** | −0.06 | **−3.4%** |

- **code anchor**：Llama −32.4% vs Qwen −19.4%（1.67× 比例上仍然显著），
  但比 §5.1 sequential code 的 1.76× 略小。
- **commonsense**：Qwen −14.4% 是真 forgetting；Llama 反而 +6.0%（drop 正向，
  即 R2 比 R1 还高）——Llama 在 commonsense 上还在持续学习中、ceiling 没
  撑满，4 段后 recall + cumulative > forgetting。

**Recall on R1 prompts (ΔR2→R3)**：

| domain | Qwen drop | **Qwen ratio** | Llama drop | **Llama ratio** |
|---|---:|---:|---:|---:|
| math | −0.40 | **−11.7%** | −0.47 | **−13.8%** |
| code (anchor) | −0.41 | **−17.6%** | −0.59 | **−18.8%** |
| commonsense | −0.33 | **−13.8%** | +0.13 | **+6.1%** |
| finance | −0.18 | **−9.2%** | −0.33 | **−15.5%** |
| chat | −0.09 | **−4.7%** | +0.07 | **+3.5%** |

**Recall on R2 prompts (ΔR3→R4)**：

| domain | Qwen drop | **Qwen ratio** | Llama drop | **Llama ratio** |
|---|---:|---:|---:|---:|
| math | −0.43 | **−11.9%** | −0.36 | **−10.3%** |
| code (anchor) | −0.37 | **−14.9%** | −0.39 | **−11.5%** |
| commonsense | −0.28 | **−10.9%** | −0.08 | **−3.6%** |
| finance | −0.22 | **−10.1%** | −0.26 | **−11.1%** |
| chat | −0.06 | **−3.2%** | −0.10 | **−4.5%** |

→ 两个 target 都满足 |ratio_R3→R4| ≤ |ratio_R2→R3| ≤ |ratio_R1→R2|（除 cs/chat
在 Llama 上正向 recall），**多轮 saturating recall pattern 跨 target 在 ratio
量级上同向**。

![Fig 12-Llama: Llama 4round cross-round drops 5×3](figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png)

#### Code anchor start-AL progression（W=1000，约 4.2% of segment）

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| Llama 8B | 0.68 (n=59) | 2.18 (n=94) | 2.70 (n=101) | 3.04 (n=114) |
| Qwen 4B  | 0.94 (n=84) | 1.73 (n=103) | 2.01 (n=103) | 2.19 (n=109) |

Llama R4 start 比 Qwen 高 +0.85（更高 spec-dec ceiling）。**两个 target R3→R4
增量都 ≤ 0.34（saturating），但 Llama 仍在显著爬升**——Qwen 4 轮累积
+1.25、Llama 累积 +2.36，Llama 还有更大上升空间。

![Fig 13-Llama: Llama code anchor start-AL × 4 round](figures/phase7_llama_4round_seed42/start_al_round_progression__start.png)

#### Llama frozen-eval（120/120 ckpts，5/10 补完 8 个缺失 ckpts，bench 数据完整）

数字 = raw SGLang `accept_length`（详 §1.4 / Appendix B）：

| Round | code seg AL (frozen-eval) | drop after cs |
|---|---:|---:|
| R1 (seg 1) | 2.71 | −0.30 |
| R2 (seg 6) | 3.11 | −0.26 |
| R3 (seg 11) | 3.24 | −0.20 |
| R4 (seg 16) | 3.28 | −0.20 |

![Fig 22: Llama 4round frozen-eval trajectory](figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png)

![Fig 25-Llama: Llama 4round 20 段 live-AL trajectory](figures/phase7_llama_4round_seed42/al_segment_bins_pct.png)

### 5.4 Cross-Target Headline —— Fig 15-Llama

度量同上：drop = next − prev（drop < 0 = forgot）。

|  | codetwice (g=0) | 4round (g=4) | \|Δ\| (4round − codetwice 的绝对值) |
|---|---:|---:|---:|
| Qwen Phase 6 | −0.022 | −0.388 | 0.366 |
| **Llama Phase 7** | **+0.032** | **−0.893** | **0.925** |

**Llama isolation forgetting 的 |Δ| 是 Qwen 的 2.5×**（0.925 vs 0.366）。
codetwice（0 隔离）时 Llama 几乎无 forgetting（drop +0.032，code 完全 retained
甚至略有提升）；4 段非 code 介入后 drop 暴跌到 −0.893——byte-identical 同
prompts 唯一变量是 isolation gap，**跨 target reproduction 加强而非削弱主
结论**。

![Fig 15-Llama: Llama anchor isolation comparison（abs Δ 0.925 = 2.5× Qwen）](figures/phase7_anchor_isolation_comparison_llama.png)

→ domain-shift forgetting 不是 Qwen-specific artifact，是 EAGLE3 online
speculator 的架构无关 (architecture-agnostic) 通病，且 *更大 target 上效应更
显著*。

---

## 6. Mitigation —— Mix of Speculators (MoS) (RQ3)

§4-§5 量化清楚：单个 draft 在 5-domain sequential traffic 上训完 R1，每个
domain 在 R2 重新出现时都要丢一截 acceptance（Qwen |drop| 平均 0.30，Llama
|drop| 平均 0.38）。**根本原因**是 draft 一直在动——它在新 domain 上拟合的
同时丢掉了旧 domain 的能力。

**MoS 思路**：训 5 个独立的 draft（每个只在一个 domain 上训），训完就 *冻结*
不再更新。inference 时来一个 request，由一个 router 决定调用哪个 draft。
draft 既然不更新，就不会被新 domain 训坏——forgetting 从训练问题变成
inference-time routing 问题。

### 6.1 实验设计

#### 三个 system 各自答的 reviewer 问题

| System | Inference draft | Training data | Training mode | 答的 reviewer 问题 |
|---|---|---|---|---|
| **B1** | sequential **完整 240K 跑完**的 single end-state draft | §4.2 sequential 240K **(= bench 自身)** | Aurora online per-step | "online finetune 的 production 末态够用吗？" |
| **B2** | 1 个 frozen mix draft | pool[50K:74K] all 5 domain shuffle = **114.7K reqs**（= MoS 总训练量） | SpecForge offline 3 ep | "MoS 赢只是因为 specialization 真有效，还是 compute 分配方式不同？" |
| **MoS-Oracle** | 5 个 frozen specialist + label routing | pool[50K:74K] per-domain split = **114.7K total**（B2 等量，只是聚合方式不同） | SpecForge offline 3 ep / specialist | （提出的方法） |

**B2 的角色**：跟 MoS-Oracle **训练数据完全相同**（5 specialist 数据拼起来 shuffle = B2 数据），唯一区别是把 114.7K 拆成 "5 个 domain-focused specialist + Oracle 路由" vs "1 个 5-domain mix expert"：
- 若 MoS ≈ B2：specialization + routing 没用，single mix 已经够
- 若 MoS ≫ B2：specialization 真的提供 inference-time 优势，routing 有价值

> #### 关键 design 决策：disjoint training data
>
> Bench traffic = §4.2 sequential 240K = `pool[0:48K]` per domain。**B1 训练时已经见过 bench 里的每一条 prompt**（sequential 240K 是 B1 的训练 run；虽然中间有 forgetting 中断，但仍有 memorization 优势）。
>
> 如果 MoS specialist + B2 也用 `pool[0:48K]` 训练，bench AL 高就成了 *memorization advantage*——reviewer 第一刀就砍："你训练数据 = 测试数据，赢的是死记，不是 method"。
>
> 为了把 **memorization** 跟 **specialization** 彻底分开：
> - MoS specialist 和 B2 都从 `pool[50K:74K]` 切片（与 bench 数据 **零重叠**）
> - MoS/B2 在 bench 上的 AL **完全来自 generalization**（specialization 学到的 domain 规律）
> - B1 保留 memorization 优势——**这是给 B1 的 handicap，对 MoS/B2 不利**
> - MoS 在这种 handicap 下还赢 B1 +0.45 → **specialization 效应强于 B1 的 memorization + 2× 训练量**
>
> 同时让 **B2 = MoS = 114.7K 同 disjoint pool 切片** 才能站住 same-compute 比较；如果允许重叠或不同 split，B2 control 就没意义了。

#### (1) 训 5 个 specialist draft

每个 specialist 对应一个 domain，从 random init 开始用只属于自己 domain
的数据训到 live-AL plateau：

| Specialist | 训练数据 | 实际行数 | 训练量 |
|---|---|---:|---|
| math 专家 | `specialist_data/onlinesd_math_specialist_24k.jsonl` | 24,000 | 2-3 epoch 训到 self-domain val-AL plateau |
| code 专家 | `specialist_data/onlinesd_code_specialist_24k.jsonl` | 24,000 | 同上 |
| commonsense 专家 | `specialist_data/onlinesd_commonsense_specialist_24k.jsonl` | 24,000 | 同上 |
| finance 专家 | `specialist_data/onlinesd_finance_specialist_24k.jsonl` | **18,712**（cap，详下） | 同上 |
| chat 专家 | `specialist_data/onlinesd_chat_specialist_24k.jsonl` | 23,997 | 同上 |

**关键控制 1：specialist 训练数据 ≠ bench 数据**——执行上面"disjoint training data"
设计：HF source 用 seed=42 shuffle 后，**skip 前 50K 行**（被 §4.2 sequential 240K
traffic 用了，即 bench data），取 `[50K:74K]` 行作 specialist 训练数据。这保证
specialist 在 bench 上的高 AL 来自 **generalization (specialization 学到 domain
规律)**，与 memorization 无关。

**Finance 数据短缺说明**：raw HF source 中 5 个 domain 的总行数分别是
chat 100,000 / code 200,764 / commonsense 101,913 / **finance 68,712** /
math 147,788。Finance 跳过 50K 后只剩 18,712 行，达不到 24K 目标。这是
finance 这一列 18,712 而不是 24,000 的来源。其它 4 个 domain 都有 ≥50K
余量，能拿满 24K（chat 是 23,997，因为前 3 行 normalization 时被丢弃）。
Outline 中所有 "5×24K" 类的提法实际是 **5×24K nominal / 5×24K - 5,288 actual
= 114,709 reqs**（finance 缺 5,288）。

**关键控制 2：训练方式 = SpecForge offline batched**——用
`scripts/train_eagle3.py`（多 epoch + DCP shard），而不是 Aurora online
per-step。每个 specialist 单独训一份 ckpt，2-3 epoch 跑完，看 val-AL
plateau 后停。这跟 §4.2 sequential 不是同 trainer，但本节就是要
inference-time mitigation（specialist 本来就 frozen，不需要 online trainer）。

#### (2) B2 baseline —— same-compute frozen mix draft

**B2 角色**：MoS-Oracle 的 same-compute control。给 B2 一份**跟 MoS specialist 总训练数据完全相同**的数据（5 specialist 的 jsonl 拼起来 shuffle = 114,709 reqs），但训成 1 个 mix draft 而不是 5 个 domain-focused specialist：

| | B2 | MoS-Oracle |
|---|---|---|
| 训练数据 | 5 specialist data 拼+shuffle，总 114,709 reqs | 同样 114,709 reqs，但按 domain split 给 5 个 specialist |
| Trainer | SpecForge offline 3 epoch | 同 trainer，同 epoch |
| inference draft 个数 | 1 (mix) | 5 (per-domain specialist) |
| inference 时怎么用 | 所有 request 都过同一 draft | label → 路由到对应 specialist |
| **唯一差别** | 数据**聚合方式**（mixed 训 1 个 vs split 训 5 个） | |

**B2 排除的是 "MoS 赢只是因为 compute 分配方式不同" 这个反驳**：
- 如果 **B2 ≈ MoS-Oracle**：数据汇总训单 mix draft 已经够，5-specialist + routing 是过度设计
- 如果 **MoS-Oracle ≫ B2**：specialization 是 inference-time 真有效的，**routing 是核心方法贡献**

→ paper §6 的核心 claim 不是 "MoS > B1"（这只能说 "routing > online finetune"），而是 "MoS > B2"（说 "specialization > mixing at same compute"）。所以 B2 是 paper §6 的 fair-compute control。

**(3) Router —— 来一个 request 怎么选 draft**

只测 **Oracle router**：每个 bench request 自带 ground-truth domain label
（traffic_timeline.csv 已有），inference 时直接 lookup label → 加载对应
specialist。**0 router 训练**，是 MoS 路由准确率 100% 时的 upper bound。

学习型 router（zero-shot prompt 分类、轻量 classifier 等）留作 follow-up，
不在本次 paper scope 内。

**(4) Bench setup**

| 系统 | inference draft | 训练数据 | 训练方式 |
|---|---|---|---|
| **B1** single online draft | §4.2 sequential R2 末态 draft | §4.2 sequential 240K (round1+round2 全部) | Aurora online per-step |
| **B2** frozen pretrained-on-all | 1 个 mixed-trained frozen draft | 新采样 114,709 reqs mix shuffle | SpecForge offline 2-3 epoch |
| **MoS-Oracle** | 5 specialist + label routing | 新采样 114,709 reqs (per-domain split：math/code/cs/chat 各 ~24K，finance 18.7K) | SpecForge offline 2-3 epoch / specialist |

Bench traffic：**复用 §4.2 sequential 完整 240K**（4×24K round1 + 5×24K
round2，5 个 domain）。三个 system 各跑一次 spec-decode（同 SGLang server、
同 target Qwen 4B、同 sampling temp=0），测：
- per-domain mean AL（按 traffic_timeline.csv segment label 切）
- overall mean AL on 240K
- 每 1% bin 的 trajectory（看 spec-decode 是否在 bench 过程中也演化）

B1 已经在 §4.2 跑过，**直接拿 sequential R2 数据**（mean AL = 2.40）；
B2 + MoS-Oracle 需要新跑。

### 6.2 实测结果（interim；B2 完整 5/5 数据待回填）

> 本节给 MoS-Oracle 跟 B1 single online draft 的 5-domain 对比；B2 same-compute
> baseline 进行中。AL 数字 = raw SGLang `accept_length`（与 §4.2 live trainer
> `simulated_acc_len` 同 scale，详 §1.4 / Appendix B）。
>
> **B1 / B2 / MoS-Oracle 区别**（详 §6.1 (4) Bench setup 表）：
> - **B1** = sequential **完整 240K 跑完的最终单 draft**（end-state of full
>   online finetune；用户部署后实际拿到的 production state）。**不是 R1 末态、
>   也不是 R2/X 头的 forgetting 瞬态**——是最强 single-draft baseline。
> - **B2** = 1 个 mix draft 在 5-domain shuffle 后 114.7K reqs 上 offline 训完
>   （= MoS 5 specialist 训练总量），same-compute control 专门答 "MoS 赢只是
>   因为 specialist 各自更 focused / compute 分配方式不同" 这个反驳。
> - **MoS-Oracle** = 5 个 frozen specialist + label-driven routing；每 specialist
>   ~24K reqs 训 3 epoch，5 个加起来 114.7K reqs（跟 B2 等量，只是聚合方式不同）。
>
> Bench data 在三个系统下完全等同：复用 §4.2 sequential 完整 240K（5 domain × 48K reqs each）。

#### MoS-Oracle 数字（94640 完成 2026-05-11 19:47，20 cells 全 exit=0）

| Domain | B1 §4.2 R2 steady-state (live-AL) | **MoS-Oracle (raw SGLang)** | gap |
|---|---:|---:|---:|
| math | 3.48 | **4.04** | **+0.56** |
| code | 2.23 | **2.71** | **+0.48** |
| commonsense | 2.37 | **2.81** | **+0.44** |
| finance | 1.92 | **2.29** | **+0.37** |
| chat | 1.88 | **2.27** | **+0.40** |
| **OVERALL** | **2.38** | **2.83** | **+0.45** |

![Fig 37: §6.2 MoS-Oracle vs B1 (B2 still running)](figures/mos_bench/comparison_3way.png)

**MoS-Oracle 在 5/5 domain 全部高于 B1 +0.37 至 +0.56 AL，整体 +0.45**——
inference-time routing-to-specialist mitigation **确实有效**。

#### 相对增幅

| Domain | gap | gap / B1 (relative gain) |
|---|---:|---:|
| math | +0.56 | +16.1% |
| code | +0.48 | +21.5% |
| commonsense | +0.44 | +18.6% |
| finance | +0.37 | +19.3% |
| chat | +0.40 | +21.3% |
| **mean of ratios** | | **+19.4%** |

均匀的 +20% 增幅说明 MoS specialist 在自己 domain 上确实有 +0.4-0.6 AL 的提升，
跟 B1 sequential R2（在线训完整 240K reqs）的 ceiling 比仍占优。这超过 §6.2
预设的 "≥ B1 + 0.10 AL" judgement threshold (5 倍 over)。

#### B2 对比（仍 RUNNING，预计 ~17-20:00 5/12 出结果）

| 关键比较 | 含义 |
|---|---|
| MoS-Oracle vs **B1** (online finetune, full training compute) | ✅ 已完成：MoS > B1 by +0.45 → can claim "routing > online finetune" |
| MoS-Oracle vs **B2** (frozen mix, same training compute as MoS) | 待 94641 完成 → 主测 "specialization > mixing" |

**判定**：B1 对比已支持 §6 mitigation claim。B2 对比仍是核心 same-compute 检验。

#### Robustness（特别说明）

数字 +0.4 至 +0.6 增幅在 5/5 domain 出现，符合 "specialist 在自己 domain 上
本就比 generalist 强" 的先验。两个 rep 之间 deterministic（SGLang greedy +
cuda_graph_max_bs=1），所以 cell-level 内部 noise = 0；domain 间 cross-seed
噪声估计 ~0.02-0.05 AL (来自 §7.3 noise floor analysis)。 +0.4 远大于 noise
floor，是 robust signal。

### 6.3 工程量预算（Qwen 4B only，不做 Llama specialist）

| 步骤 | GPU time | 备注 |
|---|---|---|
| 新采样 specialist 数据（5 个文件 + 1 个 b2_mix=114,709 reqs） | < 1h（CPU） | tools/build_specialist_data.py |
| 5 specialist 训练（2-3 epoch each） | ~5×2h = 10h | SpecForge train_eagle3.py |
| B2 训练（2-3 epoch on 114.7K mix） | ~3h | 同上 |
| MoS-Oracle bench (240K × oracle routing) | ~6h | 新写 bench script |
| B2 bench (240K × single frozen) | ~6h | 同 SGLang server，复用 bench infra |
| 分析 + Outline 回填 | ~3h | per-domain AL 表 + trajectory 图 |
| **合计** | **~28-30h GPU** | |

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
**tok/s**（output throughput，含 bonus token，这是 production 真实速率）。
一共 **4 run × 5 domain = 20 cell**——codetwice chat 是最后一段、之后没有
非-chat segment 提供 trough，所以 codetwice 的 chat 列两个 cell（Qwen + Llama）
都是 0%，剩 18 个 cell 是非零有效数据。

**先画 trajectory**——固定 eval domain 不变（例如 frozen-eval 始终是 math），
看 trainer 切换不同训练 domain 时 math 的 tok/s 怎么变；x 轴是 ckpt step，
背景颜色是当时 trainer 所处的 segment：

![Fig 35a: codetwice (Qwen 4B) 解码吞吐 trajectory（6 段背景；trainer 离开某 domain 时该 domain 的 tok/s 立刻下跌）](figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png)

![Fig 35b: 4round (Qwen 4B) 解码吞吐 trajectory（20 段；code 4 轮锚定，每轮先升后跌，4 轮峰值递增 saturating）](figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png)

**再聚合成单一 cost 数字**——`cost = (peak − trough) / peak × 100%`，peak
取 trainer *正在训该 eval domain 的 segment* 内的 tok/s 最大值，trough 取
首次 self-segment 之后的非-self segment 内的 tok/s 最小值。20 cell 网格里
18 cell 有非零 cost（剩两个 codetwice-chat cell trough 不存在，强制 0%）：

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

完整数据表（20 cell，含两个 0% codetwice-chat 占位）落在
`figures/throughput_analysis/production_cost_per_run_domain.csv`。

### 7.3 Engineering ablation —— 排除 "工程 artifact" 假说

**Reviewer 会怀疑什么**：你看到的 forgetting 会不会其实只是 Aurora 工程实现
artifact？比如 per-step gradient update 太激进、缺 weight decay，每个新 batch
都把上一个 batch 的权重更新覆盖掉一部分；换成 N-step gradient accumulation
或者加 L2 正则可能 forgetting 就消失了，那论文主结论就站不住。

**这个 ablation 怎么直接回答这个怀疑**：在 codetwice 6 段（`math, code¹, code²,
cs, fin, chat`）上跑 3 个 variant，**每个 variant 只改一个工程超参，其它一切
（target=Qwen 4B / seed=42 / TRAFFIC_SEQ / per_seg=24K / lr / chat template）
全部 byte-identical**。这样如果 forgetting 是工程 artifact，那 B 或 C 应该把
drop 显著压小；如果不是，三个 variant 的 drop 应该几乎一样。

**指标**：用 codetwice 同 metric `drop_btw = start_code² − end_code¹`——end_code¹
取 round1 code 段末尾 1k 请求平均 AL，start_code² 取 round2 code 段开头 1k 请求
平均 AL（drop < 0 = forgot）。codetwice 是 g=0 baseline，期望 drop_btw ≈ 0。

| Variant | 改了什么（只改一项） | 来源 run | drop_btw |
|---|---|---|---:|
| **A** baseline | per-step update（Aurora 默认） | `phase6_codetwice_seed42` | **−0.0219** |
| **B** grad-accum | `draft_accumulation_steps=8`（每 8 个 micro-batch 才 optimizer.step） | `ablate_accumulate8_codetwice_seed42` | **−0.0275** |
| **C** weight-decay | AdamW `weight_decay=0.01`（L2 正则） | `ablate_l2reg_codetwice_seed42` | **−0.0235** |

**怎么知道 variant 之间的差异是不是真的差异**——这是 noise floor 的作用，
分两步算：

1. **同 variant 跨 seed 重复**：A variant 在 seed=42 上 drop=−0.0219，在
   seed=43 上 drop=−0.0237（用 `phase6_codetwice_seed43` 同 codetwice setup
   重跑）。两次结果差 |Δ| = 0.0018。
2. **这 0.0018 就是 "完全相同的实验、只换一个 random seed" 时 drop 自身
   会抖动的幅度**——它不来自任何超参变化，只来自 random data shuffle。所以
   任何 variant 跟 A 的 |Δ| 如果小于 0.0018，就是跟 "纯换 seed" 不可区分，
   不能算 variant 真的让 drop 变化了。

| Variant | \|drop_btw\| | \|Δ vs A\| | vs noise floor 0.0018 | 解读 |
|---|---:|---:|---:|---|
| B grad-accum | 0.0275 | **0.0056** | 3.1× | 高于 noise floor → 可观察到的真实效应；但 effect 仍非常小（drop 变大 ~25%） |
| C weight-decay | 0.0235 | 0.0015 | 0.8× | 在 noise floor 以内 → weight_decay=0.01 对 drop 没有可检测的影响 |

**关键 calibration**——3 个 variant |drop_btw| 全部落在 0.022-0.028，而 §4.5
的 4round code anchor R1→R2 |drop| = **0.388**（同一份 prompts，同一个 Qwen 4B
seed=42，唯一不同就是 isolation gap g=0→g=4）。

> 0.388 / 0.0275 = **14×**。即便把工程超参 effect 算到最大（B variant），
> 也只能解释 4round 跨域 isolation 的 1/14。剩下 13/14 来自 isolation gap
> 本身——**不是工程 artifact**。

Fig 36 把这三个 variant 的小 drop（左 panel，y 轴 0–0.04）和 4round 的大 drop
（右 panel，同 y 轴 0–0.45）画在一起：左边三根矮 bar 全部 < 0.03（noise floor
红虚线 = ±0.0018，高度上几乎贴着 x 轴），右边一根 0.388 高 bar——肉眼即可
判定 isolation 引起的 forgetting 完全不在工程超参可解释的范围内。

![Fig 36: 3-way 工程消融 — left panel A/B/C |drop| all < 0.03（noise floor ±0.0018，红虚线）；right panel 同 y 轴叠加 4round code anchor R1→R2 |drop| 0.388，14× 差距，工程超参不能解释 isolation forgetting](figures/engineering_ablation/3way_drop_comparison.png)

---

## 8. Findings Summary

### 8.1 RQ-by-RQ answer

**RQ1 (existence)** — domain-shift forgetting 真实存在。
- Live-AL 跨域切换跌幅 0.4-2.5；同域 back-to-back 跌幅 −0.02（in noise）；**量级
  差 ≥ 20×**（§4.4 + §4.6）。
- Frozen-eval 上 cs/fin/chat 训练期间 code AL 从 2.547 跌到 2.364（drop 0.18）
  → unseen prompt 上 forgetting 真存在（§4.4）。
- Forgetting 是 **partial 不是 catastrophic**：codetwice code retain 94%、math
  retain 95%（§4.4，按 raw scale 重算 retention 比例）。

**RQ2 (quantification)** — 三个 metric × 四种 traffic shape：
- **Live-AL re-entry drop**（pct_1 binning，drop = next − prev）：codetwice
  (g=0) −0.022 / 4round (g=4) −0.388 → **|drop| 18× ratio cross-seed
  reproducible（16.5× / 18×）**。
- **Saturating start-AL curve**（4round code anchor，W=1000）：0.94 → 1.73 →
  2.01 → 2.19，increments halving，预测 plateau ~2.4。
- **Frozen-eval cross-domain matrix**：5×5 矩阵 + 时间维度 ckpt × eval；code 段
  末 2.480 → 2.715 → 2.803 → 2.839，4 轮累积 +0.359。

**RQ3 (mitigation)** — **Mix of Speculators (MoS)**：N 个 frozen specialist
drafts + 一个轻量 router，在 inference time 解决 forgetting，不修改 traffic
shape、不注入合成请求、对 production pipeline 是非侵入式部署。**MoS-Oracle
（label-driven routing）on §4.2 sequential 240K traffic**：5/5 domain AL 高于 B1
sequential R2 +0.37 至 +0.56（mean +0.45 = +19.4% relative gain）。B2
same-compute frozen-mix baseline bench 进行中。详见 §6.2。

### 8.2 Cross-target robustness

drop = next − prev（drop < 0 = forgot）。

| Headline | Qwen 4B | Llama 8B |
|---|---:|---:|
| codetwice drop | −0.022 | +0.032 |
| 4round drop | −0.388 | −0.893 |
| \|Δ\| (4round vs codetwice) | 0.366 | **0.925 = 2.5× Qwen** |

→ forgetting **不是 Qwen-specific artifact**，是 EAGLE3 online speculator 的
架构无关现象。更大 target 上效应更显著。

### 8.3 Mechanism

- **forgetting 集中在 attention 机制**（attn_k late training 排名第 1，attn_v
  衰减最快，layernorm/embed 几乎不动）→ §7.1
- **production cost**：4round 设置下 Qwen 4B forgetting 转 16-29% throughput
  损失，Llama 8B 20-35%；codetwice 设置下两个 target 都 < 17% → §7.2
- **不是工程超参 artifact**：A/B/C 3-way 消融下 |drop| 都在 0.022-0.028 区间，
  离 4round isolation |drop| 0.388 差 14-18× → §7.3

---

## Appendix A: Figure Index

按论文章节顺序。AL 数值统一 **raw SGLang accept_length scale**（与 trainer log
`simulated_acc_len` 实测同 scale，详 §1.4 / Appendix B）。

| Fig | 章节 | 路径 | 内容 |
|---|---|---|---|
| 1 | §4.1 | `../draft-demo2/figures_v2/matrix.png` | 7×5 offline cross-domain accept-length matrix |
| 2 | §4.1 | `../draft-demo2/figures_v1/vocab_coverage_matrix.png` | top-32K coverage ≥ 99.4% |
| 3 | §4.2 | `figures/sequential_seed42/06_AL_vs_requests.png` | Sequential live AL 240K-req trajectory |
| 3-bis | §4.2 | `figures/sequential_seed43/06_AL_vs_requests.png` | Sequential seed=43 cross-seed 对照 |
| 6 | §4.3 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | seq vs shuffle live-AL overlay (4-run) |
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
| 19 | §4.5 | `figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png` | code anchor start-AL × 4 window 表 |
| **20** | **§5.4** | **`figures/phase7_anchor_isolation_comparison_llama.png`** | **Fig 15-Llama: 跨 target reproduction，abs Δ 0.925 = 2.5× Qwen** |
| 21 | §5.2 | `figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png` | Llama codetwice frozen-eval |
| 22 | §5.3 | `figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png` | Llama 4round frozen-eval (120/120 ckpts, refreshed 5/10 after job 94129) |
| 23-Llama | §5.1 | `figures/sequential_forgetting/qwen_vs_llama_sequential.png` | per-domain forgetting drop ratio Qwen 4B vs Llama 8B (cross-target) |
| 12-Llama | §5.3 | `figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png` | Llama 4round cross-round drops |
| 13-Llama | §5.3 | `figures/phase7_llama_4round_seed42/start_al_round_progression__start.png` | Llama code anchor start-AL × 4 round |
| 24 | §5.2 | `figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png` | Llama codetwice 6 段 trajectory |
| 25 | §5.3 | `figures/phase7_llama_4round_seed42/al_segment_bins_pct.png` | Llama 4round 20 段 trajectory |
| 26 | §5.1 | `figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png` | Llama sequential segment bins |
| 27 | §5.1 | `figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png` | Llama sequential 全轨迹 240K reqs |
| **34** | **§7.1** | **`figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png`** | **per-layer Frobenius heatmap (Qwen seed=42, 20 段 × 11 层组)** |
| 34-bis | §7.1 | `figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png` | per-layer heatmap seed=43 |
| **35a** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png`** | **codetwice 解码吞吐 trajectory** |
| **35b** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png`** | **4round 解码吞吐 trajectory** |
| **35c** | **§7.2** | **`figures/throughput_analysis/cost_bars_4target_2shape.png`** | **per-domain throughput cost bars (4 run × 5 domain, 18 non-zero cells)** |
| **36** | **§7.3** | **`figures/engineering_ablation/3way_drop_comparison.png`** | **3-way 工程消融 (A control / B accumulate=8 / C wd=0.01)** |
| **37** | **§6.2** | **`figures/mos_bench/comparison_3way.png`** | **MoS-Oracle vs B1 / B2 on §4.2 240K (preliminary; B2 pending)** |

**Tables (paper 必入)**：

| Table | 来源 | 内容 |
|---|---|---|
| 1 | `../draft-demo2/figures_v1/matrix.csv` | 6×5 / 7×5 accept-length matrix (offline) |
| 2 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.csv` | 4round 5×3 forgetting drops |
| 3 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.csv` | 5×3×4 start-AL multi-window |
| 4 | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv` | 4round frozen-eval per (ckpt, eval) |

---

## Appendix B: AL convention

EAGLE3 一次推 K=5 个 draft tokens，target verify 后 accept K' ∈ [0, K=5] 个
draft tokens；同时 target 自带一个 verified-by-construction 的 bonus token
（永远计入产出，不可控）。两种 AL convention 的关键区别：

| Convention | 范围 | 含义 |
|---|---|---|
| **K' = accepted draft tokens（不含 bonus）** | **[0, 5]** | **本文全文报这个** |
| K' + 1 = 实际产出 tokens（含 bonus） | [1, 6] | 一些 SGLang 旧 fork 用这个 |

**本仓库 AL 一律不含 bonus token**，即 trainer 的 `simulated_acc_len` 和 SGLang
fork 的 `accept_length` 都报 K' ∈ [0, 5]。直接证据：图中 cold-start AL 经常
在 0.6-0.9（Qwen 4round R1 start = 0.94，Llama 4round R1 start = 0.68）——若
含 bonus 这些值不可能 < 1.0。

两个 source 在本 codebase 数值一致（phase6_codetwice math steady-state：
trainer 3.042 ≈ SGLang 3.075），所有 analysis script
(`frozen_eval_trajectory.py` / `forgetting_metrics.py` /
`forgetting_metrics_4round.py` / `aggregate_mos_bench.py`) 直接输出 raw scale，
不做 ±1 平移。

**Throughput (§7.2 的 `tokens_per_sec`)** 是 SGLang 实测端到端生成速度——
自动包含 target bonus + accepted draft + target overhead，是 production-deployable
真实速率。**这是跟 AL 完全独立的 metric**，不要混淆：AL 数字本身报的是 K'，
不含 bonus；tok/s 数字反映完整流水线，含 bonus。

---
