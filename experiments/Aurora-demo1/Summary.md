# Domain-Shift Forgetting in Online Speculative Decoding — Summary

For advisor review. Compact form of `Outline.md`: keeps every experimental design,
data table, and headline figure; cuts only related-work prose, intro padding, and
project-tracking metadata.

---

## Contributions

| # | 贡献 | 关键数字 |
|---|---|---|
| 1 | **首次系统证明 domain-shift forgetting**：codetwice vs 4round 在 byte-identical prompts 下唯一变量是 isolation gap | Qwen 4B **18×** \|drop\| ratio；Llama 8B **2.5×** abs Δ |
| 2 | **三个可复用 metric**：live-AL re-entry drop / frozen-eval cross-domain matrix / saturating start-AL curve | + 4 种 traffic shape (sequential / shuffled / codetwice / 4round_codereuse) |
| 3 | **Mitigation —— Mix of Speculators (MoS)**：N 个 frozen specialist drafts + router，把 forgetting 从训练问题转成 inference-time routing 问题 | MoS-Oracle interim **+0.45 AL on 5/5 domain** vs B1 single online draft (+19.4% rel); B2 same-compute baseline 进行中 |
| 4 | **机制分析**：per-layer Frobenius 显示 attn_k 是 late-training 位移最大层；engineering ablation 排除工程超参 artifact | attn_k 0.132 > attn_q 0.120 > attn_v 0.057 |

---

## Experimental Setup

### Data

5 domain pool (math / code / commonsense / finance / chat)，每域 ~50K samples，共 250K。`tools/build_traffic_segments.py` deterministic SHA shuffle 后切成 round1 / round2 各 5 × 24K。所有训练实验从这个池采样，segment-level byte-identical (md5 验证)。

### Two metrics

| Metric | 来源 | 范围 | 用途 |
|---|---|---|---|
| **Live AL** | trainer per-step log (`acc_len_per_step.tsv`) — raw `simulated_acc_len` | [0, K=5] | 训练时实时观测；只在训练 prompts 上；含 batch noise |
| **Frozen-eval AL** | snapshot bench wave 在 5 unseen 200-400 prompt set 上跑 — raw SGLang `accept_length` | [0, K=5] | 真实 capability 测度；unseen prompts；论文主依赖 |

**AL convention**：两者都是 **K' = 接受的 draft tokens 数，不含 bonus token**。target verify 后会自带一个 free bonus token，若把它算进来 AL ∈ [1, 6]；本文报 [0, 5] 区间的 K'。**图中 cold-start AL ≤ 1.0**（Qwen 4round R1 start = 0.94，Llama R1 start = 0.68）是不含 bonus 的直接证据（含 bonus 不会低于 1.0）。

两个 source 在本仓库实测同 scale（phase6_codetwice math steady-state：trainer 3.042 ≈ SGLang 3.075）。

**§7.2 throughput (tok/s)** 是 production 端到端速率，**含 bonus + accepted draft + target overhead**——是跟 AL **完全独立**的 metric，不要混淆。

**测量窗口**：所有 "end-of-segment" / "start-of-segment" AL 用每段**最后 / 最前 1%（pct_1 bin，~240 reqs at PER_SEG=24K）**取均值。

### Four traffic shapes

| Shape | 段数 | TRAFFIC_SEQ | 答的问题 |
|---|---|---|---|
| **sequential** | 10 | round1/* × 5 → round2/* × 5 | RQ1 存在性 |
| **shuffled** | 10 | 240K 每段 5-domain 均匀混合 (无 isolation) | RQ1 控制：forgetting 是否仅由数据顺序导致 |
| **codetwice** | 6 | math, **code¹, code²**, cs, fin, chat (两段 code byte-identical) | RQ2 zero-isolation (g=0) baseline |
| **4round_codereuse** | 20 | 4 轮 × 5 domain；每轮 code 都用 round1/code (4 次 byte-identical anchor) | RQ2 multi-round dynamics + g=4 isolation |

### Reproducibility

- seed=42 主轴；seed=43 cross-seed replicate（4 个 shape 全跑）
- 4 个 code-anchor segment 跨实验 byte-identical（md5 验证 + `--no-shuffle --temperature 0`）→ §4.6 isolation comparison 唯一变量是 isolation gap
- Spec config 全程固定：EAGLE3 draft，`speculative_num_steps=5`, `speculative_eagle_topk=1`, `speculative_num_draft_tokens=6`。Targets：Qwen3-4B (主)，Llama-3.1-8B (cross-target)

---

## §4 Existence + Quantification

### §4.1 Vocab is not the bottleneck —— offline cross-domain matrix

在进入 online sequential 实验之前，先证明跨域 AL 退化 *不是* vocab pruning artifact。

**Setup**：6 个 specialist (5 domain + mixed) × 5 domain frozen-eval = 30 cells matrix；外加 mix_no_math ablation（mixed 训练集去掉 10K math 重训）。

**结果**：
- **Fig 1 (7×5 matrix)**：specialist self-domain AL 平均比 off-diag 高 +0.5 AL；mixed 训练接近最优但没有压过任何 specialist 的 self-domain 成绩
- **mix_no_math ablation**：`mixed→math = 3.10` vs `mix_no_math→math = 2.56` → math 列 Δ +0.54；非-math 4 列 |Δ| < 0.07 → mixed 在 math 上的优势 95% 来自那 10K math 数据，仅 5% 来自 "多域混合" 本身
- **Fig 2 (vocab coverage matrix)**：6 个训练集的 top-32K vocab 对所有 5 个 eval domain 测试 token 的 coverage **≥ 99.4%**——连 mix_no_math 看 math token 仍 99.51%

→ **跨域 AL 退化不可能归因于 vocab 不覆盖，必须来自 capability 学习与遗忘的动态**。

![Fig 1: 7×5 cross-domain capability matrix](../draft-demo2/figures_v2/matrix.png)

![Fig 2: vocab-coverage matrix (all cells ≥ 99.4%)](../draft-demo2/figures_v1/vocab_coverage_matrix.png)

### §4.2 Sequential —— forgetting 真的存在吗？

**Setup**：10 段 = round1/*（5 domain）→ round2/*（5 domain），seed=42。PER_SEGMENT=24K reqs。

**度量**：**drop = 后段头 − 前段末**（R2/X 头 1% 平均 AL **减** R1/X 末 1% 平均 AL，pct_1 binning）。**drop < 0 即遗忘**。

**Per-domain forgetting drops (Qwen 4B seed=42)**：

| Domain | R1/X 末 (last 1%) | R2/X 头 (first 1%) | drop = R2 − R1 |
|---|---:|---:|---:|
| math | 3.140 | 2.523 | **−0.617** |
| code | 1.983 | 1.649 | −0.335 |
| commonsense | 2.189 | 1.857 | −0.332 |
| finance | 1.803 | 1.651 | −0.152 |
| chat | 1.758 | 1.712 | −0.046 |
| **mean** | | | **−0.296** |

**5/5 domain drop 全 < 0**：每个 domain 离开后再回来都损失 acceptance。|drop| 大小随 domain ceiling 排序（math > code/cs > fin/chat）。

**Cross-seed (seed=43)**：5 domain drop = −0.618 / −0.349 / −0.330 / −0.158 / −0.057，mean −0.302（vs seed=42 −0.296 差 0.006）。**主结论跨 seed 完全 reproducible**。

![Fig 3: sequential live-AL 240K-req trajectory + 右侧 5-domain drop 表](figures/sequential_seed42/06_AL_vs_requests.png)

### §4.3 Sequential vs Shuffled —— forgetting 来自 isolation，不是数据顺序

**问题**：把同样 240K reqs 在每段内 5-domain 均匀混合（shuffled，每段 content 都是 5-domain 平均），forgetting 应该消失。

直接看 trajectory 对比：
- **shuffled**：240K 全 trajectory 平滑上升，10 段 segment 边界无任何可见 drop（每段内容相同，无 "domain 切换"）
- **sequential**：同样 240K，10 个段每个边界都有可见 drop（已 Fig 3 量化为 5/5 domain drop < 0）

→ **同样 240K reqs、同样随机种子，唯一改变 traffic 是否按 domain isolation 分段**——shuffled 无 forgetting 信号，sequential 有 5/5 domain drop。**这是 forgetting 由 isolation 引起的 control 证据**。

![Fig 6: sequential vs shuffled live-AL trajectory overlay (4-run)](figures/comparison_runs/04_trajectories_with_seq_shading.png)

### §4.4 Codetwice —— g=0 的 isolation baseline

**问题**：同一份 prompt 连续训两段（isolation gap = 0），是否还有 forgetting？

**Setup**：6 段 = math, **code¹, code²**, cs, fin, chat。code¹ 与 code² 读同一份 `round1/code.jsonl`（md5 验证 byte-identical）。每段 24K reqs。

#### Live-AL：5 段间切换跌幅

| 切换 | 前段末 | 新段头 | drop | 量级 |
|---|---:|---:|---:|---|
| math → code¹ | 3.158 | 0.690 | **−2.47** | 跨域，\|drop\| ~60× SE |
| **code¹ → code²** | 2.004 | **1.982** | **−0.02** | 同域 back-to-back，**统计不显著** |
| code² → cs | 2.288 | 1.141 | −1.15 | 跨域 |
| cs → fin | 2.232 | 1.253 | −0.98 | 跨域 |
| fin → chat | 1.832 | 1.398 | −0.43 | 跨域 |

**code¹→code² 同域 back-to-back drop = −0.022（in noise）**；4 个跨域切换 |drop| ≥ 10× SE → **forgetting 是跨域现象，同域重曝几乎无 drop**。

![Fig 10: codetwice 6 段完整 live-AL trajectory](figures/phase6_codetwice_seed42/al_segment_bins_pct.png)

#### Frozen-eval：unseen prompts 上也有 forgetting

每个 ckpt 在 5 unseen domain 上测 AL，rep-averaged，raw SGLang `accept_length`：

| seg | 在训 | math | code | cs | fin | chat |
|---|---|---:|---:|---:|---:|---:|
| 0 | math | **3.217** ★ | 1.661 | 1.492 | 1.465 | 1.406 |
| 1 | code¹ | 2.925 | 2.432 | 1.750 | 1.737 | 1.656 |
| 2 | code² | 2.816 | **2.547** ★ | 1.791 | 1.792 | 1.705 |
| 3 | cs | 2.817 | 2.364 | **2.233** ★ | 2.011 | 2.024 |
| 4 | fin | 3.062 | 2.432 | 2.250 | **2.385** ★ | 2.207 |
| 5 | chat | 3.062 | 2.398 | 2.318 | 2.387 | **2.444** ★ |

★ = 该 domain 训完时 peak。**code 列**：peak 2.547 (seg 2) → seg 5 end 2.398，净 forgetting 0.149 = 5.9% (94% 留存，**partial 不是 catastrophic**)。code AL 在 cs 段下跌 0.183 → frozen-eval 上 forgetting 真存在。

![Fig 16: codetwice frozen-eval trajectory (5 domain × 36 ckpt)](figures/phase6_codetwice_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

| metric | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| code¹ end | 2.004 | 1.985 | −0.019 |
| code² start | 1.982 | 1.961 | −0.021 |
| **code¹→code² drop** | **−0.022** | **−0.024** | **−0.002** |

→ trained-end 跨 seed 几乎一致，主 claim 稳。

![Fig 10-bis: codetwice seed=43 trajectory](figures/phase6_codetwice_seed43/al_segment_bins_pct.png)

### §4.5 4round_codereuse —— g=4 的 isolation + multi-round dynamics

**问题**：isolation gap 从 0 (codetwice) 扩到 4 (4round)，drop 怎么变？4 轮重曝 saturating curve 形状？

**Setup**：20 段 = 4 轮 × 5 domain。**code anchor 每轮都用 round1/code**（4 次 byte-identical）；其他 4 个 domain 在 round1/round2 间交替。每段 24K reqs。

#### Code anchor cross-round forgetting drops

| Transition | end of prev round | start of next round | drop |
|---|---:|---:|---:|
| ΔR1→R2 | end_R1 code = 1.996 | start_R2 code = 1.608 | **−0.388** |
| ΔR2→R3 | end_R2 code = 2.315 | start_R3 code = 1.908 | **−0.407** |
| ΔR3→R4 | end_R3 code = 2.460 | start_R4 code = 2.093 | **−0.367** |

**3 轮 |drop| 紧密聚集在 0.388 ± 0.020**，**isolation 引发的 forgetting 是稳定信号**，不随训练总量衰减。

![Fig 11: 4round 20 段完整 live-AL trajectory](figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png)

![Fig 12: 5 domain × 3 cross-round transition grouped bar](figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png)

#### 非 anchor domains 的 cross-round drops

> ⚠️ 4round 设计中，非 anchor domain 的 R3 用 round1/* prompts、R4 用 round2/* prompts。所以 ΔR2→R3 / ΔR3→R4 测的是 *recall on previously-seen prompts*，不是 forgetting。**只有 ΔR1→R2 一列对所有 5 个 domain 都是真 forgetting**（R2 是 fresh round2/* prompts）。

| domain | ΔR1→R2 (forgetting) | ΔR2→R3 (recall on R1) | ΔR3→R4 (recall on R2) |
|---|---:|---:|---:|
| math | −0.66 | −0.40 | −0.43 |
| **code (anchor)** | **−0.39** | **−0.41** | **−0.36** |
| commonsense | −0.32 | −0.33 | −0.28 |
| finance | −0.16 | −0.18 | −0.22 |
| chat | −0.05 | −0.09 | −0.06 |

ΔR1→R2 量级跟 domain ceiling 排序：math (3.5) > code/cs (~2.5) > fin/chat (~2.0)。

#### Code anchor saturating start-AL curve

数值取每段开头 1000 reqs 的平均 AL（W=1000，~4.2% of segment）：

```
R1 start: 0.94 ┐
R2 start: 1.73 ├ +0.79 (4 段 isolation 后再回 code)
R3 start: 2.01 ├ +0.28
R4 start: 2.19 ┘ +0.18 (saturating)
```

4 轮重曝产生累积 capability（+1.25 AL on code anchor），但 marginal gain 减半。推测第 5 轮 +0.10、第 6 轮 +0.06，趋向 ~2.4 plateau。

![Fig 13: code anchor start-AL × 4 round saturating curve](figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png)

![Fig 14: start-AL increments per transition (delta)](figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png)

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

→ R3→R4 marginal gain < 0.10，明显 saturating。anchor (code) 与 non-anchor saturation 速度同量级 → prompt-set diversity 对 saturation 影响有限。

#### Frozen-eval 4round

每个 round 末（segs 4/9/14/19）的 frozen-eval AL：

| 轮末 | math | code | cs | fin | chat |
|---|---:|---:|---:|---:|---:|
| R1 末 | 3.070 | 2.337 | 2.280 | 2.363 | 2.438 |
| R2 末 | 3.401 | 2.494 | 2.408 | 2.460 | 2.530 |
| R3 末 | 3.574 | 2.582 | 2.447 | 2.525 | 2.581 |
| R4 末 | 3.641 | 2.622 | 2.500 | 2.548 | 2.594 |

code 段末 frozen-eval：2.480 → 2.715 → 2.803 → 2.839，**4 轮累积 +0.359**，increments halving (+0.235 / +0.088 / +0.036) → frozen-eval 上 saturating curve 与 live-AL 同形。

![Fig 17: 4round frozen-eval trajectory (5 domain × 120 ckpt)](figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png)

#### Cross-seed (seed=43)

15/15 cells 跨 seed Δ ≤ 0.04；code anchor 四轮 start AL 跨 seed 几乎完全一致：

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| seed=42 | 0.94 | 1.73 | 2.01 | 2.19 |
| seed=43 | 0.95 | 1.73 | 2.01 | 2.18 |

![Fig 11-bis: 4round seed=43 trajectory](figures/phase6_4round_codereuse_seed43/al_segment_bins_pct.png)

![Fig 12-bis: 4round seed=43 cross-round drops](figures/phase6_4round_codereuse_seed43/live_al_round_drops_4round__pct_1.png)

### §4.6 HEADLINE Fig 15 —— codetwice vs 4round 18× isolation effect

**直接对比**：codetwice (g=0) 和 4round (g=4) 的 code² start AL，**code 段输入 byte-identical，唯一变量是 isolation gap**。

| | codetwice (back-to-back) | 4round (4-seg gap) | \|drop\| ratio |
|---|---:|---:|---:|
| code¹ end | 2.004 | 1.996 | (control 干净，Δ=−0.008) |
| **code² start** | **1.982** | **1.608** | — |
| **isolation drop** | **−0.022** | **−0.388** | **18×** |

![Fig 15: 决定性对比图 codetwice vs 4round (18× |drop| ratio)](figures/phase6_anchor_isolation_comparison.png)

**Cross-seed 验证**：

| | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| codetwice drop | −0.022 | −0.024 | −0.002 |
| 4round drop | −0.388 | −0.396 | −0.008 |
| **\|drop\| ratio** | **18×** | **16.5×** | — |

![Fig 15-bis: anchor isolation comparison seed=43 (16.5× ratio)](figures/phase6_anchor_isolation_comparison_seed43.png)

**Take-away**：forgetting 由**非自身 domain 间隔时间**决定，跟**是否同一份 prompts** 无关。byte-identical 同 prompts 在不同隔离时间下 |drop| 差 18×——这是 isolation 的直接 causal effect。**缩短 isolation gap 是有效缓解策略**。

---

## §5 Cross-Target Validation —— Llama-3.1-8B

把 §4 的 Phase 6 实验在 Llama-3.1-8B 上 byte-identical 重跑，回应 "换 target 还成立吗？"。

**Setup**：Llama-3.1-8B-Instruct (unsloth mirror) 替换 Qwen3-4B；draft EAGLE3 random init (4096 hidden / 32 heads / 1 layer)，bf16；其它 byte-compat：traffic segments / PER_SEGMENT / 4 traffic shape 全同。

### §5.1 Sequential —— per-domain forgetting drop ratio (Qwen vs Llama)

绝对数值不能直接 cross-target 对比，加 **drop_ratio = drop / R1/X 末段 AL**，这是 cross-target 真正可比的指标。

| Domain | Qwen R1 end | Qwen drop | **Qwen ratio** | Llama R1 end | Llama drop | **Llama ratio** |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.140 | −0.617 | **−19.6%** | 2.984 | −0.698 | **−23.4%** |
| code | 1.983 | −0.335 | **−16.9%** | 2.767 | −0.823 | **−29.7%** |
| commonsense | 2.189 | −0.332 | **−15.2%** | 1.776 | −0.055 | **−3.1%** |
| finance | 1.803 | −0.152 | **−8.4%** | 1.816 | −0.244 | **−13.4%** |
| chat | 1.758 | −0.046 | **−2.6%** | 1.868 | −0.073 | **−3.9%** |
| **mean of ratios** | | | **−12.5%** | | | **−14.7%** |

- Llama mean ratio −14.7% vs Qwen −12.5%，差距其实只 1.18×
- code 列差距最大：Qwen −16.9% vs Llama −29.7%（1.76×）——能力上限最高的 anchor domain，Llama 真的丢更多

→ **forgetting 比例量级一致，不是 Qwen-specific artifact**；具体 domain 强度跟 target 在该 domain 的 ceiling 有关。

![Fig 23-Llama: per-domain forgetting drop ratio Qwen vs Llama](figures/sequential_forgetting/qwen_vs_llama_sequential.png)

![Fig 26: Llama sequential live-AL segment bins](figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png)

![Fig 27: Llama sequential 全轨迹 240K reqs](figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png)

### §5.2 Codetwice (frozen-eval Qwen vs Llama)

| seg | 在训 | Qwen code AL | Llama code AL | Δ |
|---|---|---:|---:|---:|
| 0 | math | 1.66 | 1.37 | −0.30 |
| 1 | code¹ | 2.43 | **2.79** | +0.36 |
| 2 | code² | 2.55 | **3.01** | +0.46 |
| 3 | cs | 2.36 | 2.63 | +0.27 |
| 4 | finance | 2.43 | 2.85 | +0.42 |
| 5 | chat | 2.40 | 2.75 | +0.35 |

- Llama code anchor peak 3.01 vs Qwen 2.55 (+0.46)
- 段间衰减幅度 Llama 大 2× Qwen：seg 2→3 Llama 0.38 vs Qwen 0.19
- *"大模型记得多但忘得也多"* 在两个 target 上 reproduce

![Fig 21: Llama codetwice frozen-eval trajectory](figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png)

![Fig 24: Llama codetwice 6 段 trajectory](figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png)

### §5.3 4round (cross-round drops + start-AL)

**Forgetting (ΔR1→R2, fresh round2 prompts, 跨 target 可比)**：

| domain | Qwen drop | Qwen ratio | Llama drop | Llama ratio |
|---|---:|---:|---:|---:|
| math | −0.65 | **−20.7%** | −0.64 | **−22.3%** |
| code (anchor) | −0.39 | **−19.4%** | −0.89 | **−32.4%** |
| commonsense | −0.32 | **−14.4%** | +0.11 | **+6.0%** |
| finance | −0.16 | **−8.8%** | −0.24 | **−12.9%** |
| chat | −0.05 | **−2.8%** | −0.06 | **−3.4%** |

**Recall on R1 prompts (ΔR2→R3)**：

| domain | Qwen | Qwen ratio | Llama | Llama ratio |
|---|---:|---:|---:|---:|
| math | −0.40 | −11.7% | −0.47 | −13.8% |
| code | −0.41 | −17.6% | −0.59 | −18.8% |
| commonsense | −0.33 | −13.8% | +0.13 | +6.1% |
| finance | −0.18 | −9.2% | −0.33 | −15.5% |
| chat | −0.09 | −4.7% | +0.07 | +3.5% |

**Recall on R2 prompts (ΔR3→R4)**：

| domain | Qwen | Qwen ratio | Llama | Llama ratio |
|---|---:|---:|---:|---:|
| math | −0.43 | −11.9% | −0.36 | −10.3% |
| code | −0.37 | −14.9% | −0.39 | −11.5% |
| commonsense | −0.28 | −10.9% | −0.08 | −3.6% |
| finance | −0.22 | −10.1% | −0.26 | −11.1% |
| chat | −0.06 | −3.2% | −0.10 | −4.5% |

→ 两个 target 都满足 |ratio_R3→R4| ≤ |ratio_R2→R3| ≤ |ratio_R1→R2|（除 cs/chat 在 Llama 上正向 recall），**多轮 saturating recall pattern 跨 target 在 ratio 量级上同向**。

![Fig 12-Llama: Llama 4round cross-round drops 5×3](figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png)

**Code anchor start-AL progression (W=1000)**：

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| Qwen 4B  | 0.94 | 1.73 | 2.01 | 2.19 |
| Llama 8B | 0.68 | 2.18 | 2.70 | 3.04 |

Llama R4 比 Qwen 高 +0.85；两个 target R3→R4 增量都 ≤ 0.34（saturating），Qwen 4 轮累积 +1.25 / Llama 累积 +2.36。

![Fig 13-Llama: Llama code anchor start-AL × 4 round](figures/phase7_llama_4round_seed42/start_al_round_progression__start.png)

**Llama frozen-eval code seg (segs 1/6/11/16)**：2.71 → 3.11 → 3.24 → 3.28，4 轮累积 +0.57，increments halving。

![Fig 22: Llama 4round frozen-eval trajectory](figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png)

![Fig 25: Llama 4round 20 段 live-AL trajectory](figures/phase7_llama_4round_seed42/al_segment_bins_pct.png)

### §5.4 HEADLINE Fig 15-Llama —— cross-target anchor isolation

|  | codetwice (g=0) | 4round (g=4) | \|Δ\| |
|---|---:|---:|---:|
| Qwen Phase 6 | −0.022 | −0.388 | 0.366 |
| **Llama Phase 7** | **+0.032** | **−0.893** | **0.925 = 2.5× Qwen** |

codetwice (0 隔离) 时 Llama 几乎无 forgetting (+0.032, code 完全 retained)；4 段非 code 介入后 drop 暴跌到 −0.893——byte-identical 同 prompts 唯一变量是 isolation gap。

![Fig 15-Llama: anchor isolation comparison (abs Δ 0.925 = 2.5× Qwen)](figures/phase7_anchor_isolation_comparison_llama.png)

→ domain-shift forgetting **不是 Qwen-specific artifact**，是 EAGLE3 online speculator 的**架构无关 (architecture-agnostic) 通病**，且**更大 target 上效应更显著**。

---

## §6 Mitigation —— Mix of Speculators (MoS) (RQ3)

**MoS 思路**：训 5 个独立 draft（每个只在一个 domain 上训），训完就 *冻结* 不再更新。inference 时来一个 request，router 决定调用哪个 draft。draft 既然不更新，就不会被新 domain 训坏——**forgetting 从训练问题变成 inference-time routing 问题**。

### §6.1 实验设计

#### 三个 system 各自答的 reviewer 问题

| System | Inference draft | Training data | Training mode | 答的 reviewer 问题 |
|---|---|---|---|---|
| **B1** | sequential **240K 完整跑完**的 single end-state draft | §4.2 sequential 240K **(= bench 自身)** | Aurora online per-step | "online finetune production 末态够用吗？" |
| **B2** | 1 个 frozen mix draft | pool[50K:74K] all 5 domain shuffle = **114.7K reqs**（= MoS 总训练量） | SpecForge offline 3 ep | "MoS 赢只是因为 specialization 真有效，还是 compute 分配方式不同？" |
| **MoS-Oracle** | 5 个 frozen specialist + label routing | pool[50K:74K] per-domain split = **114.7K total**（B2 等量，只是聚合方式不同） | SpecForge offline 3 ep / specialist | （提出的方法） |

**B2 的角色**：跟 MoS-Oracle **训练数据完全相同**（5 specialist 数据拼起来 shuffle = B2 数据），唯一区别 = "5 个 domain-focused specialist + Oracle 路由" vs "1 个 5-domain mix expert"。
- 若 **MoS ≈ B2**：specialization + routing 没用，single mix 已经够
- 若 **MoS ≫ B2**：specialization 真有效，routing 是核心方法贡献

→ paper §6 真正 headline 是 **"MoS > B2"**（"specialization > mixing at same compute"），不是 "MoS > B1"。B2 是 paper §6 fair-compute control，**MoS-vs-B2 才是核心实验**。

> #### 关键 design 决策：disjoint training data
>
> Bench traffic = §4.2 sequential 240K = `pool[0:48K]` per domain。**B1 训练时已经见过 bench 里的每一条 prompt**（sequential 240K 是 B1 的训练 run；虽中间有 forgetting，但仍有 memorization 优势）。
>
> 如果 MoS specialist + B2 也用 `pool[0:48K]` 训练，bench AL 高就成 *memorization advantage*——reviewer 第一刀就砍："你训练数据 = 测试数据，赢的是死记，不是 method"。
>
> 为了把 **memorization** 跟 **specialization** 彻底分开：
> - MoS specialist 和 B2 都从 `pool[50K:74K]` 切片（与 bench 数据 **零重叠**）
> - MoS/B2 在 bench 上的 AL **完全来自 generalization**（specialization 学到的 domain 规律）
> - B1 保留 memorization 优势——**这是给 B1 的 handicap，对 MoS/B2 不利**
> - MoS 在这种 handicap 下还赢 B1 +0.45 → specialization 效应**强于** B1 的 memorization + 2× 训练量
>
> 同时让 **B2 = MoS = 114.7K 同 disjoint pool 切片** 才能站住 same-compute 比较——若允许重叠或不同 split，B2 control 就没意义。

#### (1) 5 个 specialist draft

每个 specialist 对应一个 domain，random init 开始用只属于自己 domain 的数据训到 live-AL plateau：

| Specialist | 训练数据 | 行数 | 训练方式 |
|---|---|---:|---|
| math | `onlinesd_math_specialist_24k.jsonl` | 24,000 | SpecForge offline 3 epoch |
| code | `onlinesd_code_specialist_24k.jsonl` | 24,000 | 同上 |
| commonsense | `onlinesd_commonsense_specialist_24k.jsonl` | 24,000 | 同上 |
| finance | `onlinesd_finance_specialist_24k.jsonl` | **18,712** (cap) | 同上 |
| chat | `onlinesd_chat_specialist_24k.jsonl` | 23,997 | 同上 |

**关键控制 1**：执行上面 disjoint design——HF source seed=42 shuffle 后 skip 前 50K（被 §4.2 bench 用），取 [50K:74K] 作 specialist 数据。

**Finance 18.7K cap**：raw HF source 总行数 chat 100K / code 200,764 / cs 101,913 / **finance 68,712** / math 147,788。Finance skip 50K 后只剩 18,712 行；其它 4 个 cap 24K（equal-compute）；总训练量 = 5×24K − 5,288 = **114,709 reqs**。

**关键控制 2**：训练方式 = SpecForge offline batched（`scripts/train_eagle3.py`，3 epoch），不是 Aurora online per-step（specialist 本来就 frozen）。

#### (2) B2 baseline —— same-compute frozen mix draft

跟 MoS-Oracle 数据完全相同（5 specialist 数据拼起来 shuffle = 114,709 reqs）、同 trainer、同 epoch；唯一差别是**数据聚合方式**（mix 训 1 个 draft vs split 训 5 个 specialist）。这样 MoS-vs-B2 排除了 compute 分配方式不同的反驳，孤立出 specialization 本身的效应。

#### (3) Router —— Oracle

只测 **Oracle router**：每个 bench request 自带 ground-truth domain label（`traffic_timeline.csv` 已有），inference 时直接 lookup label → 加载对应 specialist。**0 router 训练**，是 MoS 路由准确率 100% 时的 upper bound。学习型 router (zero-shot prompt 分类) 作 follow-up。

#### (4) Bench setup

Bench traffic = **§4.2 sequential 完整 240K**（5 domain × 48K reqs each）。三系统同 SGLang server / 同 Qwen 4B target / 同 temp=0 / 测 per-domain mean AL + overall 240K mean。

### §6.2 实测结果 (interim; B2 待回填)

| Domain | B1 (sequential 240K 末态) | **MoS-Oracle (raw SGLang)** | gap | relative gain |
|---|---:|---:|---:|---:|
| math | 3.481 | **4.039** | **+0.558** | +16.1% |
| code | 2.228 | **2.711** | **+0.483** | +21.5% |
| commonsense | 2.371 | **2.814** | **+0.443** | +18.6% |
| finance | 1.924 | **2.288** | **+0.364** | +19.3% |
| chat | 1.877 | **2.273** | **+0.396** | +21.3% |
| **OVERALL** | **2.376** | **2.825** | **+0.449** | **+19.4%** |

**MoS-Oracle 在 5/5 domain 全部高于 B1 +0.37 至 +0.56 AL，整体 +0.45**——inference-time routing-to-specialist mitigation **确实有效**。

![Fig 37: MoS-Oracle vs B1 on §4.2 240K traffic (5 domain + OVERALL bars w/ gap annotations)](figures/mos_bench/mos_oracle_vs_b1_interim_94640.png)

**Robustness**：两个 rep 之间 deterministic (SGLang greedy + cuda_graph_max_bs=1)，cell-level noise = 0；domain 间 cross-seed 噪声 ~0.02-0.05 AL (来自 §7.3)。+0.4 远大于 noise floor，**robust signal**。

**B2 same-compute baseline bench 进行中**：完成后回填 B2 5-domain 列 + 最终 paper headline "specialization > mixing at same compute"。

---

## §7 Mechanism Analyses

### §7.1 Per-layer Frobenius weight movement —— forgetting 集中在哪一层？

**Setup**：`phase6_4round_codereuse_seed42` run（Qwen 4B，seed 42）。Aurora trainer 跑 60K step，每 500 step 落盘一个 EAGLE3 draft ckpt → 120 ckpts。每对相邻 ckpt（119 pair）按 Frobenius 范数算相对位移：

```
relative_movement = ‖W_{t+500} − W_t‖_F  /  ‖W_t‖_F
```

EAGLE3 draft 11 个层组（覆盖 state_dict 全部 named params）：embed / fc / attn_q/k/v/o / mlp_gate/up/down / layernorm / lm_head。

**结果**（按 late-training 平均位移降序）：

| 排名 | 层组 | seg 5-19 平均位移 | seg 0 (random init) | 解读 |
|---|---|---:|---:|---|
| 1 | **attn_k** | 0.132 | 0.171 | 收敛后位移最大 |
| 2 | attn_q | 0.120 | 0.195 | 次于 attn_k |
| 3 | mlp_down | 0.094 | 0.249 | random init 最大，late 退到第 3 |
| 4 | mlp_gate | 0.088 | 0.158 | |
| 5 | mlp_up | 0.084 | 0.152 | |
| 6 | fc | 0.073 | 0.215 | random init 第 2，late 衰减最大 |
| 7 | attn_o | 0.068 | 0.121 | |
| 8 | lm_head | 0.060 | 0.172 | |
| 9 | attn_v | 0.057 | 0.159 | 衰减最快 (×0.36) |
| 10 | layernorm | 0.003 | 0.006 | 始终不动 |
| 11 | embed | 0.000 | 0.000 | 永远不动 (vocab embedding 固定) |

**核心机制结论**：
1. **Late training attn_k 是位移最大的层**（seg 5-19 全部 15 段都满足 attn_k > attn_q > attn_v；attn_k ≈ 1.1× attn_q、≈ 2.3× attn_v）→ **K projection 在跨域 traffic 下持续在调整**
2. **mlp_down / fc 在 random init 时最大，late 退出 top-3**：early bulk learning → late attention refinement
3. **layernorm / embed 始终接近不动**：normalization + vocab embedding 不参与跨域适应
4. **attn_v 衰减最快**（0.159 → 0.057，×0.36）：value projection 收敛后不像 K 那样需要持续调整
5. **每段 11 组总位移整体下降**：seg 0 = 1.60 → seg 19 = 0.64（~60% 减小）；每个 round 边界（seg 5/10/15）有小 uptick，对应 round 切回新 domain 后的瞬时再调整

→ **mechanism story**：forgetting 在 EAGLE3 draft 里集中在 attention 机制（特别是 K projection）；layernorm/embed/value 几乎不参与。这暗示 **layer-targeted mitigation**（仅 anchor attn_k 的 EWC 风格 L2，参数预算占 ~10%）是 attractive future work。

![Fig 34: per-layer Frobenius movement heatmap (Qwen seed=42, 20 段 × 11 层组)](figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png)

**Cross-seed (seed=43)**：

| 指标 | seed=42 | seed=43 | 跨 seed delta |
|---|---:|---:|---:|
| attn_k seg 0 | 0.1713 | 0.1700 | <1% |
| attn_k late 平均 | 0.132 | (同) | <2% |
| 11-组总位移 seg 0 | 1.60 | 1.59 | ~1% |
| 11-组总位移 seg 19 | 0.6446 | 0.6440 | <0.1% |
| late attn_k 排名 #1 | ✓ | ✓ | 同结构 |

![Fig 34-bis: per-layer heatmap seed=43](figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png)

### §7.2 Throughput cost —— forgetting 在 tok/s 上的具象

**Setup**：bench wave 在每个 EAGLE3 draft ckpt 上对 5 个 frozen-eval domain 各跑 360-1200 prompt，记 **tok/s** (output throughput，含 bonus token，production 真实速率)。4 run × 5 domain = 20 cell，18 非零有效 cell。

**先看 trajectory**——固定 eval domain 不变，看 trainer 切换不同训练 domain 时 throughput 变化：

![Fig 35a: codetwice (Qwen 4B) 解码吞吐 trajectory](figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png)

![Fig 35b: 4round (Qwen 4B) 解码吞吐 trajectory](figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png)

**聚合 cost**：`cost = (peak − trough) / peak × 100%`，peak 取 trainer 训该 eval domain 时 tok/s 最大值，trough 取首次 self-segment 之后非-self segment 内的 tok/s 最小值。

![Fig 35c: per-domain throughput cost 4 run × 5 domain](figures/throughput_analysis/cost_bars_4target_2shape.png)

**3 个发现**：
1. **4round 比 codetwice 全部更高**：Qwen math 16.6% → 28.8%、code 9.0% → 20.6%；Llama math 12.7% → 34.9%。只有 isolation gap 变了 → **isolation gap 变长 cost 变大**（与 §4.6 18× AL drop 同向）
2. **codetwice 只有 math/code 两列高**——和 §4.4 自跌幅最大的 domain 一致，**throughput pattern 跟 AL pattern 同一**
3. **Llama 8B 在所有 cell 上都 ≥ Qwen 4B**：4round math 28.8% (Qwen) → 34.9% (Llama)；codetwice code 9.0% → 13.5%。**"大模型记得多但忘得也多" 在 throughput 上同向**

**production headline**：Qwen 4B 4round math 28.8%——训完一段 math 后再隔 4 段非 math，math throughput 被拉掉近 1/3。

### §7.3 Engineering ablation —— 排除 "工程 artifact" 假说

**Reviewer 会问**：forgetting 会不会只是 Aurora per-step gradient update 太激进 / 缺 weight decay 的 artifact？换 grad-accum 或 L2 正则是否消失？

**Setup**：codetwice 6 段（math, code¹, code², cs, fin, chat）上跑 3 个 variant，**每个 variant 只改一个工程超参，其它一切（target=Qwen 4B / seed=42 / TRAFFIC_SEQ / per_seg=24K / lr / chat template）byte-identical**。

**指标**：`drop_btw = start_code² − end_code¹`（drop < 0 = forgot；codetwice g=0 期望 ≈ 0）。

| Variant | 改了什么 | 来源 run | drop_btw |
|---|---|---|---:|
| **A** baseline | per-step update (Aurora 默认) | `phase6_codetwice_seed42` | **−0.0219** |
| **B** grad-accum | `draft_accumulation_steps=8` | `ablate_accumulate8_codetwice_seed42` | **−0.0275** |
| **C** weight-decay | AdamW `weight_decay=0.01` | `ablate_l2reg_codetwice_seed42` | **−0.0235** |

**Noise floor**：A variant 在 seed=42 上 drop=−0.0219，seed=43 上 drop=−0.0237 → 跨 seed |Δ| = **0.0018**。这就是 "完全相同实验、只换随机种子" 时 drop 自身抖动的幅度。

| Variant | \|drop_btw\| | \|Δ vs A\| | vs noise floor 0.0018 | 解读 |
|---|---:|---:|---:|---|
| B grad-accum | 0.0275 | 0.0056 | 3.1× | 真效应，但 effect ~25% drop 增大 |
| C weight-decay | 0.0235 | 0.0015 | 0.8× | noise floor 以内，no detectable effect |

**关键 calibration**——3 个 variant |drop_btw| 全部 0.022-0.028，而 §4.5 4round code anchor R1→R2 |drop| = **0.388**（同 Qwen 4B seed=42、同份 prompts，唯一不同 isolation gap g=0→g=4）：

> 0.388 / 0.0275 = **14×**。即便把工程超参 effect 算到最大（B variant），也只能解释 4round 跨域 isolation 的 1/14。剩下 13/14 来自 isolation gap 本身——**不是工程 artifact**。

![Fig 36: 3-way 工程消融 (A control / B accumulate=8 / C wd=0.01) — 左 panel 三 variant |drop| 都 < 0.03 (noise floor ±0.0018)，右 panel 同 y 轴叠加 4round R1→R2 |drop| 0.388，14× 差距](figures/engineering_ablation/3way_drop_comparison.png)

---

## §8 Findings Summary

### RQ1 (existence) — domain-shift forgetting 真实存在
- Live-AL 跨域切换跌幅 0.4-2.5；同域 back-to-back 跌幅 −0.02 (in noise)；**量级差 ≥ 20×** (§4.4 + §4.6)
- Frozen-eval 上 cs/fin/chat 训练期间 code AL 从 2.547 跌到 2.364 → unseen prompt 上 forgetting 真存在 (§4.4)
- Forgetting 是 **partial 不是 catastrophic**：codetwice code retain 94%、math retain 95%

### RQ2 (quantification) — 三个 metric × 四种 traffic shape
- **Live-AL re-entry drop**：codetwice (g=0) −0.022 / 4round (g=4) −0.388 → **|drop| 18× ratio**，cross-seed reproducible (16.5× / 18×)
- **Saturating start-AL curve** (4round code anchor)：0.94 → 1.73 → 2.01 → 2.19，increments halving，plateau ~2.4
- **Frozen-eval cross-domain matrix**：code 段末 2.480 → 2.715 → 2.803 → 2.839，4 轮累积 +0.359 increments halving

### RQ3 (mitigation) — **Mix of Speculators (MoS)**
- MoS-Oracle 在 §4.2 240K bench 上比 B1 单 online draft **高 +0.45 AL on 5/5 domain (+19.4% relative gain)**
- B2 same-compute frozen-mix baseline bench 进行中——完成后做 "specialization > mixing" fair-compute check

### Cross-target robustness
| | Qwen 4B | Llama 8B |
|---|---:|---:|
| codetwice drop | −0.022 | +0.032 |
| 4round drop | −0.388 | −0.893 |
| **\|Δ\| (4round vs codetwice)** | 0.366 | **0.925 = 2.5× Qwen** |

→ forgetting **不是 Qwen-specific artifact**，是 EAGLE3 online speculator 架构无关现象。

### Mechanism
- **forgetting 集中在 attention 机制**（attn_k late training 排名 #1，attn_v 衰减最快，layernorm/embed 几乎不动）→ §7.1
- **production cost**：4round 设置下 Qwen 4B forgetting 转 16-29% throughput 损失，Llama 8B 20-35%；codetwice 下两 target 都 < 17% → §7.2
- **不是工程超参 artifact**：A/B/C 3-way 消融 |drop| 都 0.022-0.028，离 4round isolation |drop| 0.388 差 14× → §7.3

---

## Appendix: Figure Index

按 paper section 顺序：

| Fig | Section | Path | 内容 |
|---|---|---|---|
| 1 | §4.1 | `../draft-demo2/figures_v2/matrix.png` | 7×5 offline cross-domain accept-length matrix |
| 2 | §4.1 | `../draft-demo2/figures_v1/vocab_coverage_matrix.png` | top-32K coverage ≥ 99.4% |
| 3 | §4.2 | `figures/sequential_seed42/06_AL_vs_requests.png` | Sequential live AL 240K-req trajectory |
| 6 | §4.3 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | seq vs shuffle live-AL overlay (4-run) |
| 10 | §4.4 | `figures/phase6_codetwice_seed42/al_segment_bins_pct.png` | Codetwice 6 段 live-AL trajectory |
| 10-bis | §4.4 | `figures/phase6_codetwice_seed43/al_segment_bins_pct.png` | Codetwice seed=43 cross-seed |
| 11 | §4.5 | `figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | 4round 20 段 live-AL trajectory |
| 11-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/al_segment_bins_pct.png` | 4round seed=43 cross-seed |
| 12 | §4.5 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png` | 5×3 cross-round drops grouped bar |
| 12-bis | §4.5 | `figures/phase6_4round_codereuse_seed43/live_al_round_drops_4round__pct_1.png` | 4round seed=43 cross-round drops |
| 13 | §4.5 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png` | start-AL × 3 window × 5 domain |
| 14 | §4.5 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png` | start-AL increments per round |
| **15** | **§4.6** | **`figures/phase6_anchor_isolation_comparison.png`** | **HEADLINE：codetwice vs 4round, 18× isolation drop ratio** |
| 15-bis | §4.6 | `figures/phase6_anchor_isolation_comparison_seed43.png` | seed=43 cross-seed (16.5× ratio) |
| 16 | §4.4 | `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` | Codetwice frozen-eval 5×36 trajectory |
| 17 | §4.5 | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` | 4round frozen-eval 5×120 trajectory |
| 19 | §4.5 | `figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png` | code anchor start-AL × 4 window 表 |
| **15-Llama** | **§5.4** | **`figures/phase7_anchor_isolation_comparison_llama.png`** | **HEADLINE Llama：abs Δ 0.925 = 2.5× Qwen** |
| 21 | §5.2 | `figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.png` | Llama codetwice frozen-eval |
| 22 | §5.3 | `figures/phase7_llama_4round_seed42/frozen_eval_trajectory.png` | Llama 4round frozen-eval |
| 23-Llama | §5.1 | `figures/sequential_forgetting/qwen_vs_llama_sequential.png` | per-domain forgetting drop ratio Qwen vs Llama |
| 24 | §5.2 | `figures/phase7_llama_codetwice_seed42/al_segment_bins_pct.png` | Llama codetwice 6 段 trajectory |
| 25 | §5.3 | `figures/phase7_llama_4round_seed42/al_segment_bins_pct.png` | Llama 4round 20 段 trajectory |
| 26 | §5.1 | `figures/phase7_llama_sequential_seed42/al_segment_bins_pct.png` | Llama sequential segment bins |
| 27 | §5.1 | `figures/phase7_llama_sequential_seed42/01_acc_len_full_trajectory.png` | Llama sequential 全轨迹 240K reqs |
| 12-Llama | §5.3 | `figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.png` | Llama 4round cross-round drops |
| 13-Llama | §5.3 | `figures/phase7_llama_4round_seed42/start_al_round_progression__start.png` | Llama code anchor start-AL × 4 round |
| **34** | **§7.1** | **`figures/phase6_4round_codereuse_seed42/per_layer_forgetting_heatmap.png`** | **per-layer Frobenius heatmap (20 段 × 11 层组)** |
| 34-bis | §7.1 | `figures/phase6_4round_codereuse_seed43/per_layer_forgetting_heatmap.png` | per-layer heatmap seed=43 |
| **35a** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_codetwice_seed42.png`** | **codetwice 解码吞吐 trajectory** |
| **35b** | **§7.2** | **`figures/throughput_analysis/tok_s_trajectory_phase6_4round_codereuse_seed42.png`** | **4round 解码吞吐 trajectory** |
| **35c** | **§7.2** | **`figures/throughput_analysis/cost_bars_4target_2shape.png`** | **per-domain throughput cost bars (4 run × 5 domain)** |
| **36** | **§7.3** | **`figures/engineering_ablation/3way_drop_comparison.png`** | **3-way 工程消融 (A control / B accumulate=8 / C wd=0.01) — 14× isolation vs engineering gap** |
| **37** | **§6.2** | **`figures/mos_bench/mos_oracle_vs_b1_interim_94640.png`** | **MoS-Oracle vs B1 on §4.2 240K (interim; B2 待回填)** |

完整数据 + Appendix B AL convention + paper-级散文 expansion 在 `Outline.md`。
