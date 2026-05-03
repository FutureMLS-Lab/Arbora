# Paper Outline: Domain-shift Forgetting in Online Speculative Decoding

> **Status (2026-05-03 晚)**：所有主轴 finding 已落定，cross-seed 验证 in progress。
>
> **完成**：
> - **Training**：codetwice full (83542, 6.0h, 36 ckpts) + 4round_codereuse full (83541, 18h22min, 120 ckpts) — seed=42
> - **Live-AL 分析**：§5.4.1 codetwice + §5.4.3.a-f 4round 全部填完具体数字
> - **Frozen-eval bench wave**：codetwice (83828, 9h09min, 360 cells) + 4round (83989) 都完成；§5.4.2 + §5.4.3.g 用真实数据填好
> - **Fig 15 决定性对比图**：codetwice vs 4round_codereuse anchor isolation drop 0.022 vs 0.388 = 18× ratio。师兄 2026-05-02 confirm "可以直接用 / EMNLP-grade"
> - **codetwice seed=43 (84541, 6h22min) ✅ cross-seed 验证**：isolation drop = +0.024（vs seed=42 +0.022），**Δ 0.002 — paper 主 claim cross-seed 稳定**
>
> **进行中**（cross-seed for EMNLP-grade evidence）：
> - 84542 4round_codereuse seed=43 R, ~3h 剩
> - 84543 sequential seed=43 R, ~1h 剩
> - 84544 shuffled seed=43 PD（等 84542 释放 h2002）
>
> **决策记录**：师兄 2026-05-01 confirm Phase 5 Scylla scaling 属于另一篇 paper，本 paper 不进；
> §A.3 已删除相关 figures。
> 设计目标"越概括越好"——motivation / idea / 实验结果三件事讲清楚就够，技术细节让 README 兜底。
>
**核心论点（thesis）**：把 EAGLE3 draft 训练从 offline shuffle 推到 online sequential
（让 draft 跟 inference traffic 实时 finetune），会暴露**domain-shift forgetting**
这一新问题。本工作 (1) 系统量化了 cross-domain forgetting / recovery 的强度，
(2) 设计两种 traffic shape 变体（code 双暴露 / code 锚定）测能否通过暴露策略
缓解 forgetting，并给出"vocab 不是瓶颈，capability 才是"的统一解释。

---

## 1. Motivation

**从 offline pretrain 到 online finetune**。EAGLE3 / Medusa / SpecDec 这类
speculative decoding 方法的标准训练 pipeline 是 *offline*：拿一份固定的
pretrain corpus 把 draft model 训到收敛，部署后 freeze 不再更新。Aurora
(Together AI) 把这条 pipeline 推到 *online*：让 draft 跟着 SGLang serving
的 accept/reject 反馈做**实时 finetune**，理论上能让 draft 持续追上真实
traffic 的分布。

**新问题**：真实 inference traffic 不是 i.i.d.，而是
**domain-mixed 且 non-stationary**——某个时段全是 code completion，下一时段
切到 math reasoning，再切到 chat。在这种 sequential domain shift 下，draft
在新 domain 学的时候会丢失旧 domain 的能力（**domain-shift forgetting**），
也可能在 revisit 时部分**恢复**（recovery）。这两个量与暴露顺序、单段数据量、
domain 重叠度都有关系，但目前 spec dec 文献里**没有系统的量化**。

**本工作的两个 research question**：

1. **量化**：online sequential 下 cross-domain forgetting 和 re-exposure recovery
   到底多严重？trainer 在 domain D 学到的 acceptance rate，切走再切回时丢多少、
   再次暴露能恢复多少（甚至超过第一次的 peak 吗），第 N 次暴露的 dynamics
   如何？建立可复用的测度。
2. **如何缓解**：通过 traffic shape 设计（双暴露 / 锚定 domain）能不能减轻
   forgetting？什么样的暴露策略给出最佳的 acceptance rate trajectory？

---

## 2. Background

- **EAGLE3** (Li et al. 2024) speculative decoding：target 模型每步生成 K 个
  draft token，用 tree attention 一次性 verify，accept 长度 K' ≤ K（含 +1
  bonus，sglang 端 floor=1；trainer 端 floor=0，详见 Aurora-demo1 README §10.bis）。
- **Aurora online speculator training** (`togethercomputer/aurora`)：trainer 进程通过
  HTTP callback 与 SGLang server 解耦——SGLang 每次 accept/reject 把 logit
  + draft tokens 推回 trainer，trainer 用一阶梯度更新 draft，每 N 步 dump
  一个 ckpt。SGLang 不重启，draft 通过共享 weight 持续生效。
- **本工作的 forgetting 定义**：online speculator training 没有显式 task
  boundary 概念，traffic 的 domain 切换是连续的；我们把"forgetting"定义为
  draft 在某 domain D 训练完后，经过其它 domain 训练再回到 D 时的 acceptance
  rate (acc_len) 下降。这是 spec dec 自身的信号，不依赖 supervised classification
  的 accuracy 概念。

---

## 3. Idea / Design Approach

**核心设计选择**：用**严格受控**的 5-domain pool（math / code / commonsense /
finance / chat，每域 ~50K samples，来自 onlinesd registry）做 controlled study。
受控意味着 *vocab、模型、spec config、总数据量都对齐*，唯一变量是"训练
schedule"。

### 3.1 两类基线 baseline

| Baseline | 说明 | 用途 |
|---|---|---|
| **Offline shuffle** (`draft-demo2`) | 把 5 domain × 50K samples 打乱后 offline pretrain，按 domain 分别训 specialist 和 mixed | 跨 domain capability matrix；建立"vocab 不是瓶颈"的实证 |
| **Online sequential** (`Aurora-demo1`) | trainer follow SGLang traffic，按固定顺序 (math→code→cs→fin→chat) × 2 round 暴露每个 domain | 观测 cross-domain forgetting / recovery 动态；为 traffic-shape 缓解策略提供基线 |

两组实验用**同一份** 5-domain × 50K data pool（segments 切片由
`tools/build_traffic_segments.py` 一键生成 + 一份 baseline_round1 [120K] +
baseline_round1_2 [240K]）。

### 3.2 三类 metric

1. **Live AL trace**：trainer 自身看到的 per-step `acc_len`（aurora 源码叫
   `simulated_acc_len`，floor 0），SGLang 抽 per-request `accept_length`
   （floor 1，含 +1 bonus）；两者差一详见 README §10.bis。
2. **Frozen-eval AL matrix**：snapshot bench wave 把每个 ckpt 在 5 个
   eval domain（每域 200–400 prompt，2 reps）上重新跑 AL，得到 ckpt × eval
   × rep 三维 cube。
3. **Per-token α_k**（`per_token_accept_rate`）：cumulative accept_length 拆
   成每位 token 的命中概率，offline 修复了 demo1 老脚本里 `train/acc_k` 的
   口径错位（详见 draft-demo2 README §1.4）。

#### 3.2.bis 为什么 (1) 和 (2) 都需要——live AL 是混合信号，frozen-eval 才能隔离 forgetting

Live AL trace 来自训练中"当前 segment 在干什么"——比如 cs 段训练时，trainer 只看到
cs prompts，输出的 acc_len 反映的是**当前 model state 在 cs prompts 上的表现**，
完全没有 code prompt 经过模型，**不存在"model 还能不能做 code"的信号**。所以 live AL
对 forgetting 的回答力是部分的：能告诉你 cross-segment switch 时段间起点跌幅（模型
对新 domain 的冷启动），不能告诉你"训完 cs/fin/chat 之后 model 在 code 上掉了多少"。

Frozen-eval AL matrix 把这两件事分开：

| 信号 | 实验设置 | 能回答什么 |
|---|---|---|
| **Live AL trace** | trainer 训练中输出 acc_len，input 跟着 segment 切换 | 跨域切换时段间起点的"重新冷启动"幅度（对**新** domain 的初次 acc）；段内学习速率 |
| **Frozen-eval matrix** | trainer 每 N 步存 ckpt，bench wave 把每个 ckpt 在 5 个 domain 各 200-400 个**固定** prompt 上重跑（model 冻住，inputs 标准化）| 在训练时刻 T 时，model 在 domain D 上的**真实 capability**（不依赖此刻 trainer 在看什么）；forgetting/recovery 的核心证据 |

具体到 paper §5.4 的 hypothesis：

- **codetwice §5.4.2**：seg 1 末（一段 code 后）、seg 2 末（两段 code 后）、seg 5 末
  （cs/fin/chat 全训完后）这三个 ckpt 在 **code domain frozen eval** 上的 AL，决定：
  (a) 第二段 code 暴露在 generalization 上是否真有增益（vs 仅 saturate 训练 prompts），
  (b) cs/fin/chat 训完之后 code capability 掉了多少（real forgetting）。Live AL 这两件
  事都答不出。
- **4round §5.4.3**：4 轮中每个 non-anchor domain（math/cs/fin/chat）在 R1/R2/R3/R4 末
  尾的 frozen-eval AL，决定 cross-round forgetting/recovery dynamics 是否随轮数 saturate。

**bench wave 因此是 paper 的核心数据获取步骤**——单次 wave 等于一张 36 ckpt × 5 eval ×
2 rep = 360 cell 的矩阵，约 12.8h GPU walltime（codetwice），是论文 §5.4.2 / §5.4.3
所有定量结论的基础数据集。

### 3.3 四种 traffic shape（实验设计变量）

| Shape | 段数 | TRAFFIC_SEQ | 测什么 |
|---|---|---|---|
| **`sequential`** (canonical) | 10 | 2 round × 5 domain，path 全用 round1/round2 各自的 24K | domain-shift forgetting × recovery 基本量 |
| **`shuffled`** (control) | 10 | 跟 sequential 同样 240K samples，但分段全部 5-domain 混合 | sequential vs shuffled 受控对比 |
| **`phase6_codetwice`** | 6 | math, **code, code**, cs, fin, chat（双 code 来自同一 round1/code.jsonl） | back-to-back code re-exposure 给后续 non-code 段的 forgetting protection |
| **`phase6_4round_codereuse`** | 20 | 4 轮 × 5 domain，每轮 code 锚 round1/code，其它 domain 在 round1/round2 间交替（R3/R4 是 R1/R2 路径级重放） | 把 code 当不变锚点，4 轮 dynamics |

---

## 4. Experiments

### 4.1 Setup

- **Target / Draft 架构**：Qwen3-4B target + EAGLE3 draft（`speculative_num_steps=5`,
  `speculative_eagle_topk=1`, `speculative_num_draft_tokens=6`，所有 phase 一致）
- **数据**：5 domain × ~50K samples (onlinesd registry, jsonl)；切成
  segments 用 `tools/build_traffic_segments.py --segments 2 --per-segment 24000`
  得到 round1/round2 各 5×24K
- **基线 drafts**：`baseline_round1` (120K shuffled，5 epoch) +
  `baseline_round1_2` (240K shuffled，8 epoch) 作为静态参考
- **Infra**：SLURM h200 partition (gpuh2001 / gpuh2002)，每节点 8 × H200，
  每 run --gres=gpu:8 --cpus-per-task=72 --mem=1200G --time=72:00:00
- **Reproducibility**：seed=42 全局；`run_meta.json` 记录 git commit /
  sglang version / yaml dump / port allocation / TRAFFIC_SEQ；详见
  Aurora-demo1 README §4–§5

### 4.2 Offline Cross-domain Matrix（draft-demo2）

**实验设计**：训 6 specialist（5 domain + mixed）+ 1 ablation `mix_no_math`，
在 5 个 eval domain 上 bench accept_length，得到 **7 × 5 = 35 cells**。两个
版本 v1（per-run vocab）/ v2（shared vocab + mix_no_math）共享同一份
5-domain × 50K data pool。**v2 是主分析对象**——v1 仅作对照（math 行 v1 ≡ v2，
直接证 vocab axis 零贡献）。

#### 4.2.1 主图 1：v2 7×5 accept-length matrix

![v2 7x5 accept-length matrix](../draft-demo2/figures_v2/matrix.png)

7 行（chat / code / cs / finance / math / mixed / mix_no_math）× 5 eval column。
diag（specialist 自域）显著高于 off-diag（cross-domain），平均差 ~0.5 AL。
mix_no_math 行是 ablation：从 mixed 训练集去掉 10K math sample，重训。结果：

- `mixed → math = 3.10` vs `mix_no_math → math = 2.56` → **Δ_math = +0.54**
- 非-math 4 列 |Δ| < 0.07（控制干净）

→ **mixed 在 math 上的领先 95% 来自那 10K math 数据，5% 来自多域混合本身**
（详细数字见 [`matrix.csv`](../draft-demo2/figures_v2/matrix.csv)）。

#### 4.2.2 主图 2：vocab coverage matrix

![vocab coverage matrix](../draft-demo2/figures_v1/vocab_coverage_matrix.png)

把 6 个 train set 各自的 top-32K vocab 对其它 5 个 eval set token 频率做 coverage
matrix。**所有 train→eval 组合 top-32K coverage ≥ 99.4%**——即使 `mix_no_math`
（完全不含 math 数据）的 vocab 仍 cover 住 math 测试 token **99.51%**。

→ **cross-domain accept_length 退化不可能归因于 vocab 不覆盖**，必须来自 capability
学习失败。这是 §4.2.1 那张 matrix 解释链的源头。

CSV：[`vocab_coverage_matrix.csv`](../draft-demo2/figures_v1/vocab_coverage_matrix.csv)

#### 4.2.3 v1 vs v2 对照（不主图，直接陈述）

v1（per-run vocab）和 v2（shared vocab）配对实验测的就是"vocab 是不是 bottleneck"。
关键观察：math 行 v1 与 v2 **byte-identical**——shared vocab 没改变 acceptance length。
v1 主图 + 完整对照见 §A 附录。

#### 4.2.4 Key insights（draft-demo2 README §⭐ 总结）

1. **EAGLE3 32K vocab 不是 distribution shift 瓶颈**——top-32K 已 cover ≥ 99.4%（vocab fig 实证）
2. **真正瓶颈是 capability**——specialist 没见过其它 domain 的 token 序列模式
3. **多域混合 generalization 极弱**——mix_no_math ablation 显示 mixed→math 优势 95% 来自 math 数据本身
4. **后续 domain-aware data-mix 研究可直接变数据**，不用担心 vocab 混杂

→ **桥到 demo1 online 部分**：online sequential 下观测到的 domain-shift forgetting
**不归因于 vocab**，归因于 capability 学习/遗忘动态。这把 forgetting 现象在
spec dec 的 acceptance rate 信号上量化清楚。

### 4.3 Online Sequential vs Offline Shuffle（Aurora-demo1 Phase 3）

**配对设计**：两个 run 用**完全相同**的 240K samples 池，spec config 一致，
seed=42 一致；唯一区别——sequential 按
`round1/{math,code,cs,fin,chat} → round2/{math,code,cs,fin,chat}` 分段；
shuffled 把同样 240K samples 随机切成 10 个 cross-domain mixed segment。

| Run | Job | Wall | R1 mean | R2 mean | Δ |
|---|---|---|---|---|---|
| sequential_seed42 | 81622 / gpuh2001 | 9.58h | 2.13 | 2.40 | +0.26 |
| shuffled_seed42 | 82186 / gpuh2002 | 10.12h | 1.91 | 2.24 | +0.33 |

#### 4.3.1 sequential 主轨迹（核心 figure）

![sequential AL trajectory across 240K reqs](figures/sequential_seed42/06_AL_vs_requests.png)

X = 累计 reqs (0–240K)，Y = acc_len。10 段域背景色（R1 + R2）+ smoothed 红线。
**论文最重要的"forgetting + recovery 一目了然"图**——每段切换时红线突降（forgetting），
段内迅速回升（learning），R2 段比 R1 同 domain 的 peak 高（recovery beyond R1）。

#### 4.3.2 sequential R1 vs R2 配对柱（forgetting 量化）

![sequential R1 vs R2 paired bar](figures/sequential_seed42/03_forgetting_R1_vs_R2.png)

5 个 domain 的 R1 / R2 end_AL 配对柱。R2 普遍高于 R1（recovery 超越 R1 peak），
但 forgetting=peak_R1−return_R2 仍然是正值（第二次切回时丢了一截）。直接答师兄
"forgetting 有没有发生 + 多严重"。

#### 4.3.3 sequential R2 段 recovery dynamics

![sequential R2 recovery dynamics](figures/sequential_seed42/05_round2_recovery_dynamics.png)

5 个 R2 段 normalize 段内进度后叠加，看回到同 domain 的爬升速度。所有 5 个 domain
都在段开头 ~10–20% 进度时已经追上甚至超过 R1 peak——**recovery 比 forgetting 快**。
这是 paper 解释 forgetting 机制的"可观测可解释"证据。

#### 4.3.4 cross-run：sequential vs shuffled 同图叠加（核心对比）

![sequential vs shuffled trajectories with seq shading](figures/comparison_runs/04_trajectories_with_seq_shading.png)

红线 sequential 跟着 domain 段背景起伏（forgetting + recovery）；蓝线 shuffled
单调平滑爬升（无 domain switch 冲击）。**"online sequential 不输 offline shuffle"
的最直观 viz**——红线 R2 平均 (2.40) 高于蓝线 R2 平均 (2.24)，但形态完全不同。

#### 4.3.5 cross-run：forgetting Δ 配对柱

![sequential vs shuffled forgetting delta](figures/comparison_runs/03_forgetting_delta_per_run.png)

5 个 domain × 2 run 的 ΔR2−R1 配对柱。**直接答"哪个 schedule forgetting 更重？"**——
shuffled 的 ΔR2−R1 (+0.33) 略高于 sequential 的 (+0.26)，意味着 shuffled 在 R1
没充分学到，所以 R2 涨幅更大；sequential R1 已经接近 plateau，R2 涨幅就小。这同时
论证 sequential **不需要靠"留 capacity 给 R2"**就能做到 R2 mean 更高。

数字汇总（[comparison_summary.txt](figures/comparison_runs/comparison_summary.txt)
+ [sequential_seed42/summary.txt](figures/sequential_seed42/summary.txt)）：sequential
R1+R2 平均 vs shuffled R1+R2 平均 → sequential 整体领先 +0.16 AL。

### 4.4 Traffic-shape Variations（Aurora-demo1 Phase 6）

**两种新 shape，针对 forgetting 缓解 hypothesis**：

#### 4.4.1 `phase6_codetwice` (6 段)

`math, code, code, cs, fin, chat`，两个 code 段都读同一份 round1/code.jsonl。
**hypothesis**：连续两次 code 暴露能否降低后续 cs/fin/chat 段对 code 的
domain-shift forgetting？相对 sequential 基线（math→code→cs→...），双暴露
是否使 cs/fin/chat 段的 in-segment AL ramp 更陡或起点更高？

#### 4.4.2 `phase6_4round_codereuse` (20 段)

4 轮 × 5 segment，**每轮的 code 都用同一份 round1/code.jsonl 锚定**；其它
4 个 domain 在 round1/round2 jsonl 间交替（R3/R4 重放 R1/R2 prompt path）。
**hypothesis**：把 code 当作"不变锚点"让其它 domain 围着它转，能否让 4 轮跨
domain forgetting / recovery 显示出区别于标准 sequential 的特征？

**Caveat**：code 4 次都是同一份 prompts，所以 `peak_code_R{r}` for r > 1 是对
**同一组 prompt** 的 saturation / over-fit，不是对新 code 数据的 generalization。
analysis 脚本 `forgetting_metrics_4round.py` 把 code 单独拆成 anchor caveat
section，并默认从聚合 bootstrap CI 排除。

#### 4.4.3 fine-grained AL trajectory tooling

新写的 `analysis/al_segment_bins.py` 把 per-step `acc_len_per_step.tsv` 在每段
内做两种 binning（百分位 pct + 绝对 reqs），输出 CSV + 一对 PNG（pct / reqs
两套），全程同 cumulative-x 轴铺开 20 段（4round）/ 6 段（codetwice）。配套
新写 `forgetting_metrics_4round.py` 处理 occurrence-based round indexing
（4round 中每个 domain 出现 4 次而 round1/round2 prefix 只有 2 个 unique 值）。

#### 4.4.4 当前状态（2026-05-02 凌晨）

| Job | Mode | Shape | 节点 | 状态 | Wall（实测/预计） |
|---|---|---|---|---|---|
| 83487 | smoke | codetwice | h2002 | ✅ done | 28 min |
| 83488 | smoke | 4round_codereuse | h2002 | ✅ done | 67 min |
| **83542** | full training | codetwice | h2001 | ✅ **done** | **6.0h**（6 段全 exit 0, 36 ckpts）|
| **83541** | full training | 4round_codereuse | h2002 | ✅ **done** | **18h22min**（20 段全 exit 0, 120 ckpts）|
| 83793 | bench wave (broken) | codetwice | h2001 | ❌ scancel | 3.4h 跑了 19/45 waves 全 fail（vendor convert_to_hf.py 在 no-prune 模式下 drop t2d/d2t + 错写 draft_vocab_size）|
| 83824 | bench wave (8h --time) | codetwice | h2001 | ❌ scancel | 用 patched HF 跑通了 first wave，但 --time 不够（实测 17min/wave × 45 = 12.8h，需 ≥16h） |
| 83825 | bench wave (16h --time) | codetwice | h2001 | ❌ scancel | 16h 仅 25% headroom 偏紧，cleanup 脚本 + 改 20h 重提 |
| **83828** | bench wave (20h --time) | codetwice | h2001 | 🔄 **R** | ETA ~12.8h；当前活跃 |
| **83989** | bench wave (60h --time) | 4round_codereuse | (PD→R) | 🟡 **PD** | ETA ~42.5h（150 waves × ~17min）|

**详细失败原因 + patch 链** 详见 README §7.8.4 表 + "踩过的坑总览"段。

smoke 的 al_segment_bins 图（验证脚本 + design）：

![Codetwice smoke pct bins](figures/phase6_codetwice_smoke/al_segment_bins_pct.png)
![4round smoke pct bins](figures/phase6_4round_codereuse_smoke/al_segment_bins_pct.png)

完整路径：
- [figures/phase6_codetwice_smoke/al_segment_bins_pct.png](figures/phase6_codetwice_smoke/al_segment_bins_pct.png)
- [figures/phase6_codetwice_smoke/al_segment_bins_reqs.png](figures/phase6_codetwice_smoke/al_segment_bins_reqs.png)
- [figures/phase6_4round_codereuse_smoke/al_segment_bins_pct.png](figures/phase6_4round_codereuse_smoke/al_segment_bins_pct.png)
- [figures/phase6_4round_codereuse_smoke/al_segment_bins_reqs.png](figures/phase6_4round_codereuse_smoke/al_segment_bins_reqs.png)

---

## 5. Results & Interpretation

### 5.1 Offline Matrix：vocab 不是瓶颈，capability 是

- **6×5 specialist matrix** 显示 specialist 在 self-domain（diag）AL 显著高于
  cross-domain（off-diag），平均差 ~0.5 AL token；说明 specialist 的"领域专精"是
  实在的能力优势
- **mixed**（6 domain 均匀混合训）在 5 个 eval 上都接近最优，但**没有压过任何
  specialist 在 self-domain 的成绩**
- **`mix_no_math` ablation**：从 mixed 训练集移除 10K math sample，重新训练
  得到 mix_no_math。结果 `mixed → math = 3.10` vs `mix_no_math → math = 2.56`，
  **Δ_math = +0.54**；非-math 4 个 eval 上 |Δ| < 0.07（控制干净）
  - 翻译：mixed 在 math 上的优势 **95% 来自那 10K math 数据**，仅 **5%** 来自
    "多域混合" 本身
- **Vocab 实证**：v1（per-run vocab）vs v2（shared vocab）byte-identical
  on math row → vocab 不是 bottleneck（详见 draft-demo2 README §⭐ insight 1-2）

→ **结论**：domain shift 下 draft 跨域 AL 退化是**capability 问题**，不是
  vocab 问题。把训 schedule（offline shuffle vs online sequential）当 ablation
  变量是合法的，结果差异不会被 vocab confound。

### 5.2 Sequential vs Shuffled：online 不输 offline

10 段 × 24K 同样总数据下，online sequential 的 R2 mean (2.40) 比 offline
shuffle (2.24) 高 +0.16；R1 已经是 sequential 略高 (+0.22)。即使是
domain-mixed 的 shuffled 训练 schedule，也没有打过 sequential 这种"先专后
混"的训练顺序——说明 **online sequential 本身不是 bug，是 feature**：经过
domain-by-domain 暴露，draft 反而能学到更稳的通用表示。

但 sequential 内部存在 forgetting/recovery 模式（5.3），这是 shuffled 看不到的。

### 5.3 Forgetting 与 Recovery 的定量

`analysis/forgetting_metrics.py` 在 sequential_seed42 frozen-eval matrix 上
按每个 domain D 计算：

- `peak_R1[D]` = D 在 round1 D-segment 内的最大 frozen-eval AL（其它 4 域上）
- `end_R1[D]` = round1 D-segment 末段（最后 15% 步）的 AL
- `return_R2[D]` = round2 D-segment 第一个 ckpt 的 AL（"重访"起点）
- `peak_R2[D]` / `end_R2[D]` 同上

派生量：
- `forgetting[D]` = `peak_R1 − return_R2`（正值 = 切走时丢了多少）
- `recovery[D]` = `peak_R2 − return_R2`（正值 = 重访爬回多少）

Phase 6 (sequential bench wave) 跑完后这张 markdown 表会有具体数字，目前
output 路径：[figures/forgetting_summary.md](figures/forgetting_summary.md)
（待 snapshot bench wave 跑完）。

### 5.4 Traffic-shape Variations

两个 hypothesis：

1. **codetwice**：双 code 暴露给后续 cs/fin/chat 段提供"protective transfer"——
   in-segment AL ramp 起点更高 / 收敛更快 / cross-domain forgetting 更轻？
2. **4round_codereuse**：4 轮 anchor 让 R3/R4 的 forgetting/recovery 显著区别于
   2-round sequential？code 锚 saturation 还是有 marginal gain？

下面 §5.4.1 已用 codetwice full live-AL 数据填出第一个核心发现；§5.4.2 / §5.4.3
待 codetwice snapshot bench wave (job 83793) + 4round_codereuse training
(job 83541) + 4round_codereuse bench wave 全部完成后再补。

#### 5.4.1 Codetwice live-AL: forgetting 是跨域现象而非时间衰减

![codetwice full pct bins](figures/phase6_codetwice_seed42/al_segment_bins_pct.png)

**实验**：6 段顺序 = math, **code¹, code²**, commonsense, finance, chat，每段 24K
样本（~57 min/seg），总 144K 样本 / ~6h；两段 code 都读同一份 `round1/code.jsonl`
（即 epoch 2 of same data，详见下面 caveat）。

**核心信号——5 个段间切换的"切换跌幅"**：每段开头 1% (240 reqs) 的 mean live AL
对比上一段末尾 1% 的 mean live AL：

| 切换 | 上段末尾 (mean AL) | 新段开头 (mean AL) | Δ (跌幅) |
|---|---:|---:|---:|
| math → code¹ | 3.158 | 0.690 | **−2.47** |
| **code¹ → code²** | 2.004 | **1.982** | **−0.02** |
| code² → commonsense | 2.288 | 1.141 | −1.15 |
| commonsense → finance | 2.232 | 1.253 | −0.98 |
| finance → chat | 1.832 | 1.398 | −0.43 |

**统计显著性 sanity check**——code¹ → code² 的 −0.022 是不是 noise？

| | mean | std | n_steps | SE |
|---|---:|---:|---:|---:|
| seg 1 code bin 99（上段末尾）| 2.004 | 0.141 | 34 | 0.024 |
| seg 2 code bin 0（下段开头）| 1.982 | 0.139 | 25 | 0.028 |

差值 SE ≈ √(0.024² + 0.028²) = **0.037**；t ≈ −0.022 / 0.037 ≈ −0.6（双尾 p ≈ 0.55）。
**code¹ → code² 跌幅在统计噪声内**。其它 4 个跨域跌幅 0.43 - 2.47 全部是 10× ~ 60×
SE（高度显著）。**比值至少 20 倍。**

**严格表述（paper 落笔时不要 over-claim "no forget"）**：

> codetwice 实验下，连续两段同 domain (code) 的 in-segment AL 切换跌幅
> (−0.022 ± 0.037) 在 single-seed 噪声内，与"无 forget"一致；跨域切换
> (math→code, code→cs, cs→fin, fin→chat) 跌幅在 0.43 - 2.47 之间，量级远
> 高于噪声 (≥10× SE)。**当前观测窗下，forgetting 是跨域现象**——同 domain
> 重曝在统计上不可区分。增加 seed 或减小 noise floor 后是否仍然观察不到
> forget，是 future work（§6.3）。

**次要观察**：

1. **第二个 code 段仍有持续学习增益**：seg 2 末尾 mean AL = 2.288，比 seg 1 末尾
   2.004 高 +0.28（≈ 7.6× SE，显著）。即使是 epoch 2 of same prompts，模型还在
   涨——24K 样本不接近 saturation。
2. **末尾 AL 绝对值递减是 domain inherent difficulty，不是 forgetting**：math
   3.158 > code² 2.288 > cs 2.232 > fin 1.832 > chat 1.776。chat / fin 自然 AL
   上限低（生成更开放、模型更难精确预测下一 token），属于 baseline 差异，**不
   要误读为"训练越往后越遗忘"**。

**Caveat（重要，影响下文 §6.2 / §6.3）**：codetwice 的两段 code 读的是同一份
`round1/code.jsonl`，因此 code² 在数据上**严格等同于 epoch 2 of code¹**——如果
trainer batch 顺序也固定，那就是"再走一遍同样数据"，本来就不该 forget。所以
当前实验的"无 forget"信号**只能反映"同一份 prompts 走第二遍 (epoch 2) 不会
forget"**——是否"同 domain 不同 prompts"（e.g., `round1/code` 训完切到
`round2/code`）也无 forget，是另一回事，**不能从 codetwice 直接推过去**。严格
隔离应该用 `round1/code` + `round2/code` 做"双 code"实验，列入 §6.3 future
work。`phase6_4round_codereuse` 同样用 `round1/code` 做 4 次 anchor，也不在
严格意义上隔离这一点（详见 §6.2 第 4 条）。

##### 5.4.1.bis Cross-seed 验证（job 84541, codetwice seed=43）

| metric | seed=42 | seed=43 | Δ |
|---|---:|---:|---:|
| code¹ start (cold) | 0.690 | 0.813 | +0.123（random init 散布）|
| code¹ end | 2.004 | 1.985 | −0.019 |
| code² start | 1.982 | 1.961 | −0.021 |
| code² end | 2.288 | 2.286 | −0.002 |
| **isolation drop** | **+0.022** | **+0.024** | **+0.002** ✓ |

**结论**：codetwice "back-to-back 同 prompts → in-noise drop" 在 seed=43 重测下
isolation drop **+0.024 vs seed=42 +0.022**，**完美一致**。Paper 主 claim cross-seed
稳定。所有"训练完成后"的数（end values）seed-stable；只有 random init 起步点（code¹
start）有 ±0.1 散布——这是 EMNLP reviewer 会满意的 reproducibility 论据。

4round seed=43 (job 84542) 还在跑，~3h 后出 4round 端的 cross-seed isolation drop
（期望 ~0.4，跟 seed=42 +0.388 对照）。

#### 5.4.2 Codetwice frozen-eval ✅ done (job 83828)

snapshot bench wave (job 83828, --time=20h, 9h09min wall) on 36 ckpt × 5
eval domain × 2 rep = 360 cells. Aggregated CSV:
`results/frozen_eval_trajectory_phase6_codetwice.csv`. Trajectory figure:
`figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` (Fig 16，
推荐 paper 主图)。

##### 5.4.2.a End-of-segment frozen-eval AL（5 eval × 6 segment = 30 cells, rep-averaged）

| 段 | 当前在训 | math | code | cs | fin | chat |
|---|---|---:|---:|---:|---:|---:|
| 0 | math | **3.290** ★ | 1.682 | 1.504 | 1.477 | 1.421 |
| 1 | code (1×) | 2.895 | 2.466 | 1.760 | 1.757 | 1.669 |
| 2 | code (2×) | 2.805 | **2.564** ★ | 1.795 | 1.801 | 1.704 |
| 3 | commonsense | 2.810 | 2.341 | **2.245** ★ | 2.022 | 2.023 |
| 4 | finance | 3.052 | 2.449 | 2.261 | **2.405** ★ | 2.227 |
| 5 | chat | 3.062 | 2.398 | 2.318 | 2.387 | **2.444** ★ |

★ = 该 domain 训练完时的 peak frozen-eval AL（对该 domain 是最高水平）。

##### 5.4.2.b 关键发现 1：code 在 cs/fin/chat 段确实 forget，但只是 partial

|  step | code frozen-eval AL | Δ vs prev | 解读 |
|---|---:|---:|---|
| seg 1 末（1× code） | 2.466 | — | 第一次学 code |
| seg 2 末（2× code） | **2.564 (peak)** | +0.098 | saturating（second pass on same prompts） |
| seg 3 末（cs trained）| 2.341 | **−0.223** | **forgetting evidence on unseen prompts** |
| seg 4 末（fin trained）| 2.449 | **+0.108** | **partial recovery during non-code training**（hmmm 点）|
| seg 5 末（chat trained）| 2.398 | −0.051 | 微跌 |

**净 loss from peak (seg 2) to end (seg 5) = 0.166 = 6.5% of peak**。

→ paper-grade refinement of §5.4.1：
- **Live-AL drops overestimate forgetting**：codetwice live-AL code² → cs 段
  起点跌 ~1.15（§5.4.1，~50% of peak）但只是"输入分布换了 + 训练 prompts
  memorization 部分丢失"，**unseen prompts 的真实 capability 只丢 6.5%**
- **真 forgetting 存在，但是 partial（93% of peak retained after 3 non-code segs）**
  ——比 live-AL 信号暗示的弱很多，**model 的 capability is more robust than
  it looks from training-prompt AL**

##### 5.4.2.c 关键发现 2：fin 段训练给 code 带来 +0.108 partial recovery（positive transfer hmmm）

seg 4 训练的是 finance，**没碰任何 code prompt**，但 model 在 unseen code
prompts 上 AL **从 2.341 涨到 2.449**。可能解释：

1. **Sample noise** (2 reps avg, noise floor ~0.05-0.1)
2. **Positive transfer**：fin 训练加的 general capability 反过来帮 code（结构化
   output、数字推理 etc. 跟 code 共享）
3. **Memorization 余韵**：cs 段 forgetting 还没完全衰减，fin 段继续 train 时
   code-related 表征慢慢稳定

需要 cross-seed (§6.3 EMNLP-priority) 验证 +0.108 不是单 seed 噪声。

##### 5.4.2.d 副发现：math 也呈 forgetting，且**比 code forget 更多**

| 段 | math frozen-eval AL | Δ vs peak |
|---|---:|---:|
| 0（math 训完 peak）| **3.290** ★ | — |
| 1（code 1×）| 2.895 | **−0.395** |
| 2（code 2×）| 2.805 | **−0.485** ★ |
| 3（cs）| 2.810 | −0.480 |
| 4（fin）| 3.052 | −0.238（partial recovery） |
| 5（chat）| 3.062 | −0.228 |

math 净 loss from peak = **0.228 = 6.9% of peak** —— 比 code 的 6.5% 略大。
原因可能是：

- math 训完后再没碰过（4 个干扰段 vs code 的 3 个）
- code 有"double exposure"（seg 1 + seg 2）store 更多 capability，更 robust 到
  forget

→ 间接支持 **§4.4.1 codetwice "double code exposure 给 protective transfer"
hypothesis**：相同时间隔离下，多曝过一次的 code (6.5% loss) 比只曝一次的
math (6.9% loss) 略 robust（虽然差距小）。Paper 里可以提，但**别 overclaim**
（差 0.4 percentage point 是单 seed 噪声范围）。

##### 5.4.2.e Cross-domain mid-training capability snapshot

frozen-eval matrix 的另一个 take：在每个时刻 model **同时** evaluate 在 5 个
domain 上，可以看 cross-domain dynamics 是否互相干扰：

- **chat / fin 起点低（1.42 / 1.48）**——random init 后的 model 对 chat / fin
  prompts 几乎没能力
- **chat / fin/cs end values 接近 (2.32 / 2.39 / 2.44)**——5 段训练后
  trainer 状态对所有 domain 都收敛到差不多水平（2.3-2.5），**consistent with
  §5.4.3.b 4round saturation 观察**

→ 说明 codetwice 6 段（144K reqs）训练后，model 处于"all-domain saturated"
状态——再加 segments 只能 marginally 改进。这是 paper Discussion §6.1 的"online
training is feasible"claim 的另一支撑。

##### 5.4.2.f 跟 live-AL 数字的并排对比（§5.4.1 vs §5.4.2 互验）

| metric | code peak | code end | net loss |
|---|---:|---:|---:|
| **§5.4.1 Live AL** (codetwice training prompts，§5.4.1 表) | 2.288 (seg 2 末) | — | live-AL drops 0.05-1.15 in cross-domain switches |
| **§5.4.2 Frozen-eval** (codetwice unseen prompts) | 2.564 (seg 2 末) | 2.398 (seg 5 末) | **0.166 (6.5%)** ✓ |

互验结论：
- **方向一致**——live-AL 跌幅大的方向，frozen-eval 也跌
- **frozen-eval 跌幅显著小**——live-AL 上 12% drop (codetwice cs→code², actually code²→cs)，frozen-eval 只 6.5% 净 loss
- **解读**：**memorization vs generalization gap**——live-AL 反映"对 training-prompts 的 memorization 衰减"，frozen-eval 反映"general capability 的 robust 程度"。前者更剧烈，后者更稳。这是 paper Discussion 应该展开的方法论 finding

#### 5.4.3 4round_codereuse（live-AL 已出，frozen-eval 待 4round bench wave）

83541 已 COMPLETED（18h22min wall, 20 段全 exit 0, 120 ckpts），live-AL 数据
已经能算出 5 domain × 3 round-transition 的跌幅表（`live_al_round_drops_4round.py`
脚本，详见 README §7.8.5.bis；同时输出 `reqs_1000` 和 `pct_1` 两个粒度版本）。

##### 5.4.3.a Live-AL re-entry drops（5 × 3 = 15 cells）

每个 domain 在每个 cross-round transition（R1→R2, R2→R3, R3→R4）末→头 1k reqs 跌幅：

| domain | ΔR1→R2 | ΔR2→R3 | ΔR3→R4 |
|---|---:|---:|---:|
| math | +0.66 | +0.40 | +0.43 |
| **code (anchor)** | +0.39 | +0.41 | +0.37 |
| commonsense | +0.32 | +0.33 | +0.28 |
| finance | +0.16 | +0.18 | +0.22 |
| chat | +0.05 | +0.09 | +0.06 |

（数据来自 `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__reqs_1000.csv`；
同 schema 的 `pct_1` 版本 figure path 同目录后缀 `__pct_1`。）

**关键发现**：

1. **所有 5 domain 在每个 cross-round transition 上都有正跌幅** —— forgetting
   普遍存在，不是某个 domain 特例。
2. **code anchor 的跌幅极稳定（0.37 - 0.41）** —— 4 次 prompts 完全一样，
   跌幅几乎不随轮数变化。这点跟 codetwice 实验关键 contrast：codetwice 同 prompts
   连续两段（无中间 domain）跌幅 −0.02（在噪声内），4round 同 prompts 隔 4 段跌幅
   ~0.4——**说明 same-prompts 的 forgetting 受时间隔离决定，而不是"同 prompts 永
   不 forget"**。这强化了 §5.4.1 的 caveat：codetwice "无 forget"严格只是
   "epoch 2 of same prompts 无 forget"，而**当中间隔了其它 domain 时，即使是
   same prompts 也会 forget**。
3. **跌幅大小排序 math > code/cs > fin > chat** —— 跟 §5.4.1 中观察的"chat / fin
   绝对 AL 上限低"一致，跌幅幅度跟 domain 的"AL ceiling - 当前 model state"成正比。
4. **跌幅随轮数有缩小趋势（math: 0.66→0.43, cs: 0.32→0.28）但不单调** —— 暗示
   多轮重曝产生的累积 capability 让"再 forget"幅度变小，但 saturation 还没到。

##### 5.4.3.b Cross-round end-of-round AL ramps（saturation 速度）

5 个 domain 在 4 轮末尾的 mean AL（segment last 1% bin）演化，看 marginal
gain 是否 saturating：

| domain | end R1 | end R2 | end R3 | end R4 | R4 − R1 | R4 − R3 |
|---|---:|---:|---:|---:|---:|---:|
| math | 3.164 | 3.422 | 3.582 | 3.614 | +0.45 | **+0.032** |
| **code (anchor)** | 1.996 | 2.315 | 2.460 | 2.559 | +0.56 | **+0.099** |
| commonsense | 2.202 | 2.412 | 2.540 | 2.616 | +0.41 | **+0.076** |
| finance | 1.803 | 1.973 | 2.156 | 2.178 | +0.38 | **+0.022** |
| chat | 1.763 | 1.876 | 2.001 | 2.054 | +0.29 | **+0.053** |

- **所有 domain R3→R4 marginal gain 都 < 0.10**，明显 saturating。fin 和 math 几乎
  到顶（gain ≤ 0.03）。
- **anchor (code) 跟 non-anchor (math/cs/fin/chat) saturation 速度同量级** ——
  code 4 次同 prompts 的 R4 总 gain +0.56 vs non-anchor 域的 +0.29-0.45。两者在
  同一量级，**说明 prompt-set diversity 对 saturation 速度影响有限**，dominant 因素
  是"重曝次数"本身。

##### 5.4.3.c Code anchor start-of-segment AL × 4 rounds × 3 window sizes（saturating learning curve）

针对 code anchor 单独的"重新进入 segment 的瞬时 AL"分析（脚本
`anchor_start_al_at_multiple_windows.py` + `start_al_round_progression_4round.py`，
README §7.8.5.ter）。每个 W 是计算"重新进入新 segment 后头 W 个 SGLang requests 的
mean acc_len"的窗口宽度：

| W (reqs) | R1 | R2 | R3 | R4 | 增量 (R2-R1, R3-R2, R4-R3) |
|---|---:|---:|---:|---:|---|
| 120 (~0.5%) | 0.881 | 1.645 | 1.937 | 2.094 | +0.76, +0.29, +0.16 |
| **240 (~1%)** | **0.810** | **1.608** | **1.908** | **2.093** | **+0.80, +0.30, +0.19** |
| 1000 (~4.2%) | 0.944 | 1.730 | 2.014 | 2.189 | +0.79, +0.28, +0.18 |

3 个 window 都讲同款 saturating curve：
- **严格 monotonic 上升**（R(n+1) > R(n) 无一例外）
- **Increments 减半趋势**：~0.80 → ~0.30 → ~0.18 — 每多曝一次同份 prompts，能多
  retain 的 capability 越来越少
- **W=24 (n=1)** 单 trainer step 不可信（首 batch 跨 segment 边界，acc_len 反映上段
  domain，**不是 cold-start 真值**），故省略

→ paper claim：**"重曝同一 prompt set，模型 cold-start 时 retained capability 呈
saturating 上升"**。

##### 5.4.3.d 方法学澄清：ascending start AL ≠ no forgetting

5 个 domain 的 start AL 都 ascending（详见 §5.4.3.c 的 code 数据 + 全 5 domain
版本在 figure `start_al_round_progression__start.png`），**这不否定 forgetting 存在**。
两个 metric 测的是不同的事：

| Metric | 公式 | 反映 |
|---|---|---|
| **start AL across rounds** | start_R(1..4) 序列 | model 4 轮重曝下**累积保留**的能力 |
| **end → start drop** (§5.4.3.a) | end_R(n) − start_R(n+1) | 4 段非 self-domain 隔离期间**丢的能力** = forgetting |

具体到 code anchor（同 24K prompts byte-identical）：

```
end_R1 = 2.00  ─ "训完 R1 段后水平"
                 │
                 ├─ 4 段非 code 训练 → forgetting 0.39
                 ▼
start_R2 = 1.61
end_R2 = 2.31  ─ "再训 24K，多学一点"
                 │
                 ├─ 4 段非 code → forgetting 0.40
                 ▼
start_R3 = 1.91
end_R3 = 2.46
                 │
                 ├─ 4 段非 code → forgetting 0.37
                 ▼
start_R4 = 2.09
end_R4 = 2.56
```

每次 transition 都丢 ~0.4，**但每轮 24K 训练带来的 gain > forgetting**，所以 start
净额上升。**learning rate > forgetting rate 的赛跑结果，不是没 forget**。

跟 codetwice §5.4.1 决定性对比（**Fig 15** in §A.1，
`figures/phase6_anchor_isolation_comparison.png`）：

| | codetwice (back-to-back) | 4round (4-seg gap) | Δ |
|---|---:|---:|---:|
| code¹ end | 2.004 | 1.996 | **−0.008**（对照组干净）|
| code² start | **1.982** | **1.608** | **−0.374** |
| **isolation drop** | **+0.022** | **+0.388** | **18× ratio** |
| code² end | 2.288 | 2.315 | +0.027 |
| within-code² gain | +0.307 | +0.707 | +0.400 |

- **code¹ end 几乎完全一致 (Δ=−0.008)** → 验证两个 run 的实验对照组干净（前 2 段
  TRAFFIC_SEQ 同 math+code，第一段 code 训完应到同水平）。
- **code² start 差 −0.374** → byte-identical 输入下 isolation 直接造成的 forgetting
  量化值，**~20× 量级差**是 paper 的硬证据。
- **code² end 4round 反超 codetwice (+0.027)** —— 这是 **hmmm 点**：4 段非 code
  训练或许给 model 加了 general capability，反过来帮助 code 第二次学习（positive
  transfer hypothesis）。也可能是单 seed 噪声 (~0.03)。**待 frozen-eval + 多 seed
  验证再 claim**（详见 §6.3 future work）。
- **within-code² gain 4round 是 codetwice 2.3×** → 4round 模型从 1.61 起步追到
  2.32（+0.71），codetwice 从 1.98 起步只多涨到 2.29（+0.31）。说明 **recovery
  过程比首次 learning 更激烈**。

##### 5.4.3.e Anchor data identity verification

为了让 §5.4.3.c 的 saturating curve 可以归因为"纯 model state 演化"而非"prompts
变化"，验证 4 次 code segments 收到的 user prompts 完全一致：

| 证据层 | 内容 |
|---|---|
| 文件 | `cache/dataset/aurora_segments/round1/code.jsonl`，size 125716654 bytes，md5 = `40bf1515d2548b73acd304f8232935ff`，mtime 早于训练启动（4月 28 vs 5月 1） |
| timeline.csv | seg 1/6/11/16 4 行 jsonl path 完全一致；4 段 n_samples 全 = 24000 |
| send 流程 | `send_requests.sh` 调用 `send_user_requests.py` 时传 `--no-shuffle`（关 shuffle）+ `--temperature 0`（greedy generation）+ `load_dataset` 用 `for i, line in enumerate(f)` 顺序读 |

→ **4 次 code 段收到的 user prompts byte-identical 序列，唯一变量是 model state**。
唯一可能微差是 12 worker 并发 dispatch 在 SGLang 端的 micro-batch 拼接顺序（ms 级
非确定性，不影响 acc_len 期望）。

##### 5.4.3.f Trainer warmup caveat（math R1 数据缺失）

整个 run 的第一段（seg 0 = math R1）头 ~240 SGLang reqs 期间 trainer 进程在做
dispatch 设置 / callback init / scratch_draft 加载，**没产出任何 acc_len 行**。
所以：

- math R1 的 start AL（W=120/240）= **N/A**（0 trainer step in window）
- math R1 W=1000 = 0.378（n=37 step）—— 跑到第 1000 reqs 时 trainer 才热起来，
  这 37 step 还反映 random init draft 的低能力

→ paper / appendix 提一句即可，**不影响 4round forgetting + saturation 的核心结论**
（只是少 1 个 R1→R2 比较点，math 的 R2→R3 + R3→R4 仍展示 saturating 模式）。

##### 5.4.3.g 4round frozen-eval ✅ done (job 83989)

snapshot bench wave (job 83989, --time=60h, 26h47min wall) on 120 ckpt × 5
eval × 2 rep = 1200 cells。CSV: `results/frozen_eval_trajectory_phase6_4round_codereuse.csv`，
trajectory figure: `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` (Fig 17)。

**Code (anchor) 4 轮 end-of-segment AL 演化**（4 次都用同 prompts）：

| 轮次 | seg | code end AL | 增量 |
|---|---|---:|---:|
| R1 | 1 | 2.507 | — |
| R2 | 6 | 2.724 | **+0.217** |
| R3 | 11 | 2.795 | +0.071 |
| R4 | 16 | 2.835 | +0.040 |

→ saturating curve（增量 0.22 → 0.07 → 0.04），跟 §5.4.3.c live-AL start AL
saturating 一致，但 frozen-eval 是 unseen-prompts 上的真实 capability。

**Forgetting / recovery per round**（每轮中间隔 4 段非 code）：

| transition | code peak | 冷启 (next math 段 end) | drop | 恢复后 (next code 段 end) | recovery |
|---|---:|---:|---:|---:|---:|
| R1→R2 | 2.507 | 2.294 | **−0.213** | 2.724 | +0.430 |
| R2→R3 | 2.724 | 2.444 | **−0.280** | 2.795 | +0.351 |
| R3→R4 | 2.795 | 2.532 | **−0.263** | 2.835 | +0.303 |

每轮 forget ~0.25 (~10% of peak)，recovery 每轮 > forgetting (net positive)，
但 recovery saturating (0.43 → 0.35 → 0.30)。

**净 forgetting from R4 peak (seg 16) to run end (seg 19 chat 训完)**：
2.835 → 2.622 = **loss 7.5%**（跟 §5.4.2 codetwice 6.5% 同量级）。

**§5.4.3.g 总结**：4 轮重曝下 forgetting 仍持续存在（每轮 ~10% drop）但被
recovery 完全 overcome（每轮 net positive）。Saturation 同时存在（recovery
速率逐轮下降），暗示再多几轮 marginal gain 会越来越小。**这是 paper 里的关键
EMNLP-grade finding：domain-shift forgetting 真实但 partial，可被同 domain 重曝
的 recovery 抵消并且累积。**

##### 5.4.3 caveat 总结

- **anchor caveat**：code 锚点 4 次都是同一份 prompt（已 §5.4.3.e 验证），所以
  `peak_code_R{r}` for r > 1 反映的是对**同一组 prompts 的 saturation**，不是对新
  code 数据的 generalization。`forgetting_metrics_4round.py --anchor-domain code`
  默认会把 code 单独拆出 caveat 章节。
- **non-anchor domain 4 轮 dynamics**：math / cs / fin / chat 在 4round 里
  有 R1/R2/R3/R4 共 4 次出现（R3/R4 是 R1/R2 prompt 路径的重放），是否
  在 R3/R4 仍能看到稳定 +ΔAL（cumulative recovery > 0），表示 4 轮重曝对
  generalization 仍然有边际增益（已在 §5.4.3.b end-of-round table 看到 yes）。
- **trainer warmup 影响 seg 0**：详见 §5.4.3.f，math R1 在 W ≤ 240 reqs 窗口下
  没数据（trainer 进程还没产生 acc_len 行），不构成 systematic bias，但作图 / 算
  R1→R2 跌幅时要 NaN-fill 显式跳过。

---

## 6. Discussion

### 6.1 对实践的启示

1. **online speculator training 是可行的**——sequential 不输 shuffled。
   把 spec dec draft 训放进 serving loop，能持续追上 traffic 分布。
2. **vocab 是死路**——既然 EAGLE3 32K vocab 已经 cover ~99.5% test token，
   后续 domain-aware 优化应该把精力放在 capability 上（数据混比、replay
   buffer、anchored re-exposure 等），而不是再搞 vocab。
3. **anchor domain 的 saturation effect 是个独立 phenomenon**——4round 中
   的 code 锚点 4 次都是同一份 prompts，per-prompt acceptance 会 saturate；
   这跟 cross-domain generalization 是两件事，分析时必须拆开。

### 6.2 Limitations

- **single target/draft architecture**：只跑了 Qwen3-4B + EAGLE3 K=5 一种
  组合，未做 model-axis scan。
- **5 domain pool**：onlinesd registry 的 5 域不一定 represent 真实 traffic
  分布；real-world 域更多更杂。
- **single-seed → power 受限**：每条 traffic shape 跑了 seed=42 单点；seed=43
  的 sequential 早期 cancel，没有 cross-seed CI。在 §5.4.1 codetwice 实验
  下，code¹→code² 的 −0.02 跌幅 SE ≈ 0.04，意味着 effect size < 0.04 的真实
  forgetting **当前 power 检测不到**——所以"未观察到 forget"不能 strict claim
  成"无 forget"；增 seed 后 noise floor 缩小可能露出小 effect。
- **同 jsonl 重曝 ≠ 严格"重新暴露 same domain"**：codetwice 的两段 code 都用
  `round1/code.jsonl`，4round 的 4 次 code 也都是同一份；这意味着"双 code /
  4× code"实验混了"epoch 2 of same prompts (saturation)"和"同 domain 不同
  prompts (true generalization)"两种贡献。结果应当解读为"epoch 2-4 of code
  prompts 不会 forget"，而不是"同 domain 重曝普遍不会 forget"。严格隔离
  forgetting 需要把 anchor domain 拆成 `round1/code` + `round2/code`（不同
  子集），是 §6.3 future work。
- **forgetting metric 的局限**：peak/return/recovery 都是单 ckpt 单 eval，
  没考虑 trajectory shape；al_segment_bins.py 部分弥补了这点。

### 6.3 Future work

- **EMNLP-priority：seed=43 replicate of codetwice + 4round_codereuse**——
  师兄 confirm paper 升级到 EMNLP 级别后，必须有 cross-seed 验证。两个 run
  各跑一次 seed=43（每个 ~6h + ~18h GPU walltime），focus 验证以下两件事：
  (a) §5.4.3.d Fig 15 的 isolation drop 0.388 vs 0.022 在 seed=43 下是否
  保持 ≥10× 量级差（核心 finding 必须 robust）；(b) code² end 4round 反超
  codetwice (+0.027) 是 positive-transfer 真信号还是单 seed 噪声（差值 0.03
  与单 seed SE ≈ 0.04 同量级，**当前不能 claim**）。
- 跨 seed 跑出 sequential / shuffled / codetwice / 4round 的 bootstrap CI
  （特别针对 §6.2 power 受限点：现在 codetwice 同 domain 切换 SE ≈ 0.04，
  3 seeds 能让 SE 缩到 ~0.025，4-5 seeds 到 ~0.02 — 足以 detect 真实
  effect size ≥ 0.05 的 forget）
- **严格"同 domain 重曝"实验**：把 codetwice 重做成 `math, round1/code,
  round2/code, cs, fin, chat`（用不同 code 子集而非同一份 jsonl）；同样
  把 4round_codereuse 的 anchor 改成 `round1/code → round2/code → round1/code
  → round2/code`，让"重曝"信号和"epoch 2 of same prompts"两种贡献分开
- 加 memory-aware finetuning / replay-style baseline 与 traffic-shape 缓解策略做对比
- 把锚点从 code 推广到任意 domain，看是否所有 domain 的"4 次重曝"都展示同款
  saturation
- 用真实 production traffic（非 controlled 5-domain pool）重做实验，看
  forgetting 强度 / 缓解策略效果是否泛化

---

## 7. Conclusion

本工作把 EAGLE3 speculative decoding 的 draft 训练从 offline shuffle 推到
online sequential，**首次系统量化了 cross-domain forgetting / recovery
动态**。配套的 controlled-comparison 工程（同数据量、同架构、同 spec config
下做 sequential vs shuffled vs phase6 traffic-shape 变体）让任何 forgetting
数字都可以直接归因。`forgetting_metrics_4round.py` + `al_segment_bins.py`
两个 analysis 工具把"per-segment AL 形状"和"cross-round forgetting/recovery"
两组指标做成可复用的 pipeline，给后续 research 提供 ready-to-use 测度。

phase6 codetwice full run 已经给出第一个具体发现（§5.4.1）：在当前 single-seed
power 下，**forgetting 是跨域现象——同 domain 连续两段（即使是 epoch 2 of same
prompts）的 in-segment AL 切换跌幅 (−0.02 ± 0.04) 在统计噪声内；跨域切换跌幅
(0.43–2.47) 是噪声的 10× 以上**，量级差至少 20×。frozen-eval trajectory
（job 83793 在跑）+ 4round_codereuse training (job 83541 在跑) + 4round bench wave
跑完后，§5.4.2 / §5.4.3 / §6.2 / §6.3 会再补具体数字。

---

## References (placeholder)

> 引用格式 paper 时再 BibTeX 化。下面只列工作必引。

- EAGLE-3：Li et al., "EAGLE: Speculative Sampling Requires Rethinking
  Feature Uncertainty", NeurIPS 2024. (arxiv 2401.15077)
- SpecDec：Leviathan et al., "Fast Inference from Transformers via Speculative
  Decoding", ICML 2023. (arxiv 2211.17192)
- Aurora online speculator：togethercomputer/aurora (arxiv 2602.06932)
- SpecBench / SpecForge tooling：sgl-project/SpecForge

---

## Appendix A：图与表索引

> 路径全部相对本文档（`experiments/Aurora-demo1/Outline.md`）。论文里要发的
> 主图在 §A.1，supplement 用的次要图在 §A.2，明确不发的图在 §A.3。

### A.1 主图（论文正文用，已 inline 在前文 §4.x）

| ref | inline 在 | path | 用途 |
|---|---|---|---|
| Fig 1 | §4.2.1 | `../draft-demo2/figures_v2/matrix.png` | **v2** 7×5 accept_length matrix（含 mix_no_math 行；offline cross-domain capability matrix）|
| Fig 2 | §4.2.2 | `../draft-demo2/figures_v1/vocab_coverage_matrix.png` | **vocab coverage matrix**（证 vocab 不是 bottleneck）|
| Fig 3 | §4.3.1 | `figures/sequential_seed42/06_AL_vs_requests.png` | online sequential 240K req trajectory（核心 forgetting+recovery viz） |
| Fig 4 | §4.3.2 | `figures/sequential_seed42/03_forgetting_R1_vs_R2.png` | R1 vs R2 配对柱（forgetting 量化） |
| Fig 5 | §4.3.3 | `figures/sequential_seed42/05_round2_recovery_dynamics.png` | R2 段 recovery dynamics（5 段 normalize 叠加）|
| Fig 6 | §4.3.4 | `figures/comparison_runs/04_trajectories_with_seq_shading.png` | sequential vs shuffled 同图叠加（红线 vs 蓝线 + domain shading）|
| Fig 7 | §4.3.5 | `figures/comparison_runs/03_forgetting_delta_per_run.png` | sequential vs shuffled ΔR2−R1 配对柱 |
| Fig 8 | §4.4.4 | `figures/phase6_codetwice_smoke/al_segment_bins_pct.png` | phase6 codetwice smoke 段内 AL 轨迹（pct binning） |
| Fig 9 | §4.4.4 | `figures/phase6_4round_codereuse_smoke/al_segment_bins_pct.png` | phase6 4round_codereuse smoke 段内 AL 轨迹（20 段叠加，pct binning） |
| Fig 10 | §5.4.1 | `figures/phase6_codetwice_seed42/al_segment_bins_pct.png` | phase6 codetwice **full** 主图（已生成）|
| Fig 11 | §5.4.3 | `figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | phase6 4round **full** 20-段 trajectory 主图（已生成）|
| Fig 12 | §5.4.3.a | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png` | 5 domain × 3 cross-round transition 的 forgetting drops 配对柱（pct_1 binning，paper 主用）|
| Fig 13 | §5.4.3.c | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png` | 5 domain × 3 window size × 4 round 的 start AL saturating curve（每 panel 5 条 line）|
| Fig 14 | §5.4.3.c | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png` | 同上但 y = R(n+1) − R(n) 增量；显示 saturation slope 形态 |
| **Fig 15** ⭐⭐⭐ | **§5.4.3.d** | `figures/phase6_anchor_isolation_comparison.png` | **决定性对比图**：codetwice (back-to-back) vs 4round_codereuse (4-seg gap) 的 code anchor 4 个 anchor 点（code¹ start/end + code² start/end）。同 prompts byte-identical，唯一变量是 isolation gap → drop 0.022 vs 0.388 (18× ratio) 是 forgetting 因 time-isolation 的硬证据。师兄 confirm "可以直接用 / EMNLP-grade" |
| **Fig 16** ⭐⭐ | **§5.4.2** | `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` | codetwice frozen-eval AL 5-domain trajectory across 36 ckpts × 6 segments。**code 列 peak 2.564 (seg 2) → end 2.398 (seg 5) 净 loss 6.5%**——证 live-AL drops overestimate forgetting，weight-level 真实 loss 是 partial。math 列对比 forget 6.9%。|
| **Fig 17** ⭐⭐ | **§5.4.3.g** | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` | 4round_codereuse frozen-eval AL 5-domain trajectory across 120 ckpts × 20 segments。Code anchor end peaks 2.507 → 2.724 → 2.795 → 2.835 (saturating)，每轮 forget ~10% then recover net positive。R4 peak 2.835 比 codetwice 单轮 peak 2.564 高 +10% (4 轮累积效益)。|

### A.2 Supplementary（论文附录用）

#### A.2.1 demo2 v2 supplementary（`../draft-demo2/figures_v2/`）

| 文件 | 用途 |
|---|---|
| `diag_vs_offdiag.png` | specialist self vs cross-domain bar |
| `asymmetry.png` | specialist 非对称 `M[A→B]−M[B→A]` |
| `convergence_curves.png` | 180 cell 收敛曲线（6 spec × 5 eval × 6 ckpt 顺时间） |
| `per_token_accept_rate.png` | per-token α_k 主图（修复 demo1 acc_k 三重错位） |
| `per_token_accept_rate_conditional.png` | teacher-forced 上界 + free-run surrogate 条件链 |
| `per_token_accept_rate_95CI.png` | 条件链 + 95% CI |

#### A.2.2 demo2 v1 supplementary（`../draft-demo2/figures_v1/`，per-run vocab 对照）

| 文件 | 用途 |
|---|---|
| `matrix.png` | v1 6×5（v2 主图 v1 对照；math 行 byte-identical） |
| `diag_vs_offdiag.png` | v1 specialist self vs cross |
| `asymmetry.png` | v1 specialist 非对称 |
| `convergence_curves.png` | v1 收敛 |
| `per_token_accept_rate*.png` (×3) | v1 α_k 三件套 |

#### A.2.3 Aurora-demo1 sequential 单 run supplementary（`figures/sequential_seed42/`）

| 文件 | 用途 |
|---|---|
| `01_acc_len_full_trajectory.png` | trainer step 全过程曲线（debug 用，X = step 不是 cum_req） |
| `02_per_segment_distribution.png` | 10 段 box plot |
| `04_segment_durations.png` | R1 vs R2 段墙钟（spec dec speedup 验证） |

#### A.2.4 Aurora-demo1 shuffled 单 run supplementary（`figures/shuffled_seed42/`）

| 文件 | 用途 |
|---|---|
| `01_acc_len_full_trajectory.png` ~ `05_*.png` | 与 sequential 同 schema 5 张（无 06 主图，因 shuffled segment 是 mixed 不画段背景）|

#### A.2.5 Aurora-demo1 cross-run supplementary（`figures/comparison_runs/`）

| 文件 | 用途 |
|---|---|
| `01_endAL_per_segment_grouped.png` | 10 段并排柱（信息量被 03 / 04 覆盖） |
| `02_trajectories_overlay.png` | 简单两条曲线叠加（信息量被 04 覆盖） |

#### A.2.6 phase6 smoke supplementary（`figures/phase6_<shape>_smoke/`）

| 文件 | 用途 |
|---|---|
| `al_segment_bins_reqs.png` | reqs binning 版（pct 版已入 Fig 8 / 9） |

#### A.2.7 phase6_codetwice full supplementary（`figures/phase6_codetwice_seed42/`）

| 文件 | 用途 |
|---|---|
| `al_segment_bins_reqs.png` | reqs binning 版（pct 版已入 Fig 10）|
| (待补) `frozen_eval_*.png` | bench wave 83828 完成后的 frozen-eval trajectory 图 |

#### A.2.8 phase6_4round_codereuse full supplementary（`figures/phase6_4round_codereuse_seed42/`）

| 文件 | 用途 |
|---|---|
| `al_segment_bins_reqs.png` | reqs binning 版（pct 版已入 Fig 11）|
| `live_al_round_drops_4round__reqs_1000.png` | reqs_1000 binning 版的 5×3 drops 配对柱（pct_1 版已入 Fig 12）|
| `live_al_round_progression.png` | 5 domain × {start, end} × 4 round × dual binning 综合图（信息量大，但 lots-of-lines；适合 supplementary 而非主图）|
| `anchor_start_al_at_multiple_windows.png` | code anchor × 4 window (含不可信 W=24 panel)，debug-grade 用来论证为什么主图选 W=240 |
| `code_anchor_start_al_table.png` | dark-theme 表格图（advisor-facing 微信用，非 paper figure）|
| (待补) `forgetting_metrics_4round.md` | bench wave 83989 完成后跑 `forgetting_metrics_4round.py` 出的 frozen-eval forgetting 指标 markdown |

### A.3 明确不入图（防止占空间或误读）

| 路径 | 不入原因 |
|---|---|
| `figures/phase4_extreme_seed42_seed42/01..05_*.png` | Phase 4 PER_SEGMENT scan 是 separate research thread（Scylla data-axis），本文 forgetting 主线不需要 |
| `figures/phase4_mid_seed42_seed42/01..05_*.png` | 同上 |
| `figures/phase5_scylla_fit/06_scylla_per_segment_fit.png` | Scylla data-axis 拟合，separate paper |
| `figures/comparison_with_demo2v2/` | dev 分支已删除生成脚本（commit `601e2c6`），结论已不可信，**别讲** |
| `figures/sequential_trajectory.png` | 计划中 Phase 6 (sequential bench wave) 完成后的 frozen-eval overlay 主图，但 phase6 sequential bench 还没跑（未来工作） |

### A.4 必入表

| ref | source | 内容 |
|---|---|---|
| Table 1 | `../draft-demo2/figures_v1/matrix.csv` | 6×5 / 7×5 accept_length 数字 |
| Table 2 | `../draft-demo2/figures_v1/per_token_accept_rate.csv` | 5 domain × {1..5} 位置 α_k |
| Table 3 | `figures/forgetting_summary.md`（pending）| sequential_seed42 domain × (peak_R1, end_R1, return_R2, peak_R2, forgetting, recovery)，待 sequential bench wave 跑完 |
| Table 4 | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.csv` ✓ + `__reqs_1000.csv` ✓ | 4round live-AL 5 × 3 forgetting drops（已生成）|
| Table 5 | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.csv` ✓ + `__delta.csv` ✓ | 4round live-AL 5 × 3 × 4 start AL + R(n+1)−R(n) 增量（已生成，60 + 45 行）|
| Table 6 | `figures/phase6_4round_codereuse_seed42/forgetting_metrics_4round.md`（pending job 83989）| 4round R1..R4 frozen-eval (peak/end/return) + cross-round forgetting/recovery + code anchor caveat 单独段 |

### A.5 关键 commit refs（reproducibility）

**Pre-phase6 infrastructure**：

- `_run_aurora_core.sh` 默认 segment timeout 14400s + auto-extract `acc_len_per_step.tsv`：commits `e0839a0` / `0b83c03`
- `al_segment_bins.py` cumulative-x 单图 + raw layer + 无 std band：commits `acf1638` / `a029ded` / `b769e3e` / `d2d5eae`
- phase6 traffic shapes initial commit（run_phase6_codetwice.sh / run_phase6_4round_codereuse.sh）：`1adc1a9`
- phase6 README 主章节 §7.8（initial 7-section structure）：commits `b769e3e` / `4963eb1`

**Phase6 codetwice full + figures**（2026-05-01）：

- `ccdecca`：codetwice full al_segment_bins figures (pct + reqs)
- `e378ffd`：codetwice figures regen with shortened ylabel (no truncation)

**DCP→HF convert pipeline**（替代 vendor 的 broken `convert_to_hf.py`）：

- `662c80d`：bench script discovery scans `iter_xxx/hf/` 而非顶层 `config.json`
- `1f78f1c`：`tools/patch_eagle3_hf.py` 加 t2d/d2t into safetensors + fix config (initial)
- `5b2d926`：`patch_eagle3_hf.py` 重写为完整 DCP→HF converter（绕开 vendor convert_to_hf 的 t2d/d2t drop bug）

**Bench wave SBATCH 资源 + --time tuning**（2026-05-01 / 02）：

- `e86255c`：cpus 192→72, mem 1900G→1200G（适应 shared partition）
- `c924d52`：codetwice --time 8h→16h, 4round --time 16h→60h（基于实测 17min/wave）
- `fde972c`：bench script header comments cleanup + codetwice --time 16h→20h

**Phase6 4round full + figures**（2026-05-02）：

- `9f4e27b`：4round full al_segment_bins figures (pct + reqs)
- `e282c8a`/`f9f9523`/`5d3f779`：`live_al_round_drops_4round.py` 三轮迭代（rename + dual binning + format fix）
- `47c6eee`：4round live AL figures (drops + bins，dual binning)
- `499c5bd`/`aa044e1`：`live_al_round_progression_4round.py`（5 domain × start+end × 4 round）+ NaN-fill seg 0 warmup
- `3e083ad`：`anchor_start_al_at_multiple_windows.py`（code anchor × 4 window 含不可信 W=24）
- `261293b`：`start_al_round_progression_4round.py`（5 domain × multi window × {start, delta}）
- `a189181`：complete live-AL figure set commit（含 dark-theme advisor table）

**Documentation updates**（2026-05-02）：

- `8ae93cd`：Outline §5.4.1 codetwice live-AL findings + README §7.8.7 DCP→HF flow + ylabel fix
- `2f5e1f6`：Outline §3.2.bis bench wave purpose + §4.4.4 job table
- `deadbfd`：Outline §5.4.3 4round live-AL findings + README §7.8.5.ter 3-script family
- `cacbf38` / `d27d3fc`：`compare_codetwice_vs_4round_anchor.py` + 修标注重叠（决定性对比图脚本，paper Fig 15）

**Frozen-eval analysis pipeline**（2026-05-03，§5.4.2 fill）：

- `b102670`：`ingest_event_log.py` 加 `--run-prefix` auto-derive（前 hardcode `sequential_*` filter，phase6 dir 全跳过 → 360 cells `WARN: no rows aggregated`）
- `124147e`：`ingest_event_log.py` 修 glob `results_*.jsonl` → `*results_*.jsonl`（bench 实际写 `<name>_results_<ts>.jsonl`，filename 中部含 `results_` 不前缀，老 glob 0-match）
- `eb3924d`：`analysis/frozen_eval_trajectory.py` 新建（generic 5-domain × N-ckpt × N-seg trajectory 图）
- `ecd506f`：fix ckpt→segment 分配从 t_unix 改成 ckpt-index based（patch_eagle3_hf 改 iter dir mtime → t_unix 全失效）
- `fc2587d`：codetwice frozen-eval trajectory figure + csv（Fig 16）
- (待 commit)：4round_codereuse frozen-eval trajectory figure + csv（Fig 17，§5.4.3.g）

完整 commit 链可 `git log --oneline -- experiments/Aurora-demo1/`。

### A.6 所有 figure / table 的清单一览（按用途分组）

> 这一节是给师兄/合作者快速定位"某个 finding 来自哪张图"的索引。所有 path
> 相对仓库根 `SpecForge/`。⭐ 数量表 paper 重要性：⭐⭐⭐ = 核心主图；⭐⭐ = 主图；
> ⭐ = 次要主图；无 = supplementary / debug。

#### A.6.1 Effect-1：vocab 不是 bottleneck（demo2 offline matrix）

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐ | `experiments/draft-demo2/figures_v1/vocab_coverage_matrix.png` | vocab coverage matrix：6 × 5 train→eval top-32K coverage ≥ 99.4% |
| ⭐ | `experiments/draft-demo2/figures_v1/vocab_coverage_matrix.csv` | 数据 |

#### A.6.2 Effect-2：capability 才是 bottleneck（demo2 mix_no_math ablation）

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐⭐ | `experiments/draft-demo2/figures_v2/matrix.png` | v2 7×5 accept_length matrix（含 mix_no_math 行）|
| ⭐⭐ | `experiments/draft-demo2/figures_v2/matrix.csv` | 数据：mix→math 3.10 / mix_no_math→math 2.56 / Δ +0.54 |
| ⭐ | `experiments/draft-demo2/figures_v2/diag_vs_offdiag.png` | specialist self vs cross-domain bar |
| ⭐ | `experiments/draft-demo2/figures_v2/per_token_accept_rate.png` | per-token α_k |

#### A.6.3 Effect-3：online sequential ≥ offline shuffle（Aurora-demo1 Phase 3）

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐⭐ | `experiments/Aurora-demo1/figures/comparison_runs/04_trajectories_with_seq_shading.png` | sequential vs shuffled 同图叠加 + sequential domain 颜色背景 |
| ⭐⭐ | `experiments/Aurora-demo1/figures/comparison_runs/03_forgetting_delta_per_run.png` | 5 domain × 2 run 的 ΔR2−R1 配对柱 |
| ⭐ | `experiments/Aurora-demo1/figures/sequential_seed42/06_AL_vs_requests.png` | sequential 240K req trajectory |
| ⭐ | `experiments/Aurora-demo1/figures/sequential_seed42/03_forgetting_R1_vs_R2.png` | R1 vs R2 配对柱 |
| ⭐ | `experiments/Aurora-demo1/figures/sequential_seed42/05_round2_recovery_dynamics.png` | R2 段 recovery 动力 |

#### A.6.4 Effect-4：domain-shift forgetting + saturating learning（phase6）

##### A.6.4.1 codetwice (6 段：math, code, code, cs, fin, chat)

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_codetwice_seed42/al_segment_bins_pct.png` | live AL 6-段 trajectory，pct binning |
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_codetwice_seed42/frozen_eval_trajectory.png` | **Fig 16**：5-domain × 36 ckpt frozen-eval。code peak 2.564 → end 2.398 = 6.5% loss |
| ⭐ | `figures/phase6_codetwice_seed42/al_segment_bins_reqs.png` | reqs binning supplementary |
| ⭐ | `figures/phase6_codetwice_seed42/frozen_eval_trajectory.csv` | 数据 |

##### A.6.4.2 4round_codereuse (20 段：4 × 5 domain，每轮 code 锚 round1/code)

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | live AL 20-段 trajectory，pct binning |
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.png` | **Fig 17**：5-domain × 120 ckpt frozen-eval。code 4 轮 peak 2.507→2.724→2.795→2.835 saturating |
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.png` | 5×3 cross-round drops 配对柱（pct_1）|
| ⭐⭐ | `experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png` | 5 domain × 3 window saturating start AL curves |
| ⭐ | `figures/phase6_4round_codereuse_seed42/start_al_round_progression__delta.png` | R(n+1)−R(n) increment slope 图 |
| ⭐ | `figures/phase6_4round_codereuse_seed42/live_al_round_progression.png` | 5 domain × {start, end} × 4 round dual binning |
| ⭐ | `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__reqs_1000.png` | reqs_1000 binning supplementary |
| ⭐ | `figures/phase6_4round_codereuse_seed42/anchor_start_al_at_multiple_windows.png` | code anchor × 4 window debug-grade |
| ⭐ | `figures/phase6_4round_codereuse_seed42/code_anchor_start_al_table.png` | dark-theme 表格图（advisor-facing 微信用，不入 paper）|
| ⭐ | `figures/phase6_4round_codereuse_seed42/al_segment_bins_reqs.png` | reqs binning supplementary |
| ⭐ | `figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv` | frozen-eval 数据 |

##### A.6.4.3 codetwice vs 4round 对照（决定性对比）

| ⭐ | path | 说明 |
|---|---|---|
| ⭐⭐⭐ | `experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png` | **Fig 15** 决定性对比图：同 prompts，唯一变量 isolation gap → drop 0.022 vs 0.388 (18× ratio)。师兄 confirm "EMNLP-grade" |

#### A.6.5 不入 paper（明确排除）

| path | 不入原因 |
|---|---|
| `figures/phase4_extreme_seed42_seed42/01..05_*.png` | Phase 4 PER_SEGMENT scan 是 separate paper（Scylla data-axis）|
| `figures/phase4_mid_seed42_seed42/01..05_*.png` | 同上 |
| `figures/phase5_scylla_fit/06_scylla_per_segment_fit.png` | Scylla data-axis 拟合，**师兄 2026-05-01 明确不进 forgetting paper** |
| `figures/comparison_with_demo2v2/` | dev 分支已删除生成脚本（commit `601e2c6`），结论已不可信 |
| `figures/sequential_trajectory.png` | sequential bench wave 还没跑（变体优先），暂未生成 |
