# MoS (Mix of Speculators) for Domain-Shift Forgetting — Project Plan

**Deadline**: 2026-05-26, 22:00 Sydney time (UTC+10) ≈ 5/26 20:00 China time.
**Now**: 2026-05-09 evening. **Window**: ~17 calendar days.
**Supervisor (师兄 Zhongzhu Zhou)** ask: "做一下 plan, MoS 的 / mix of speculator,
domain shift 问题"——在我们当前 *characterize forgetting* 的 EMNLP submission 之
上，规划 MoS 这个 *method-side* 方向。

---

## 1. 当前位置 (where we are right now)

### 已完成的基础工作（即 EMNLP submission 的素材）

我们已经用 **Aurora online speculator training + EAGLE3 draft** 在 Qwen3-4B / Llama-3.1-8B
两个 target 上把 *domain-shift forgetting* 量化清楚：

| paper headline | 数字 |
|---|---|
| **Fig 15 (Qwen)** isolation drop ratio | codetwice +0.022 vs 4round +0.388 = **18× ratio** |
| **Fig 15-Llama** absolute Δ | codetwice -0.032 vs 4round +0.893 = abs Δ 0.925 = **2.5× Qwen 0.366** |
| **Fig 28 (replay mitigation)** | math drop 减小 **67.6%**，仅花 2.5% replay budget |
| **production cost (§5.8.3)** | Qwen 4round 16-29% throughput 损失 / Llama 4round 20-35% |
| **mechanism (§5.8.2)** | late training attn_k 是位移最大的层 (cross-seed reproducible) |

### 当前论文里的 mitigation（§5.7 Phase 8）

我们目前唯一的 method-side intervention 是 **replay slot insertion**：在
sequential traffic 里每个 R1 domain 后插一段从历史 reqs 抽样的 replay 段。两个
variant：
- **Stratified per-domain held-out replay** (6K reqs, 2.5% budget)：math drop −67.6%
- **1% reservoir cumulative random replay** (3.6K reqs, 1.5% budget)：math drop −55.4%

但 replay 有局限：
- 仍是 *single online-trained speculator*，参数仍在 domain shift 下漂移；
- 对已 saturate 的 domain（fin/chat）几乎无效；
- production deployment 需要维护 replay buffer 这一额外组件；
- 不解决 mechanism level 的 attn_k 漂移问题。

---

## 2. MoS 提议 (the new direction)

**核心想法**：与其训练单个 draft 让它在所有 domain 上轮流抗 forgetting，不如训练
**N 个 frozen specialist drafts，每个只在一个 domain（或一组相近 domain）上训
练**，inference 时通过 router 把请求分到对应的 specialist。

把 *domain-shift forgetting* 从 "训练时的难题" 变成 "inference 时的路由问题"：
- 每个 specialist 只见过自己的 domain → **不存在 cross-domain forgetting**
- specialist 一旦训完就 freeze → **永远不漂移**
- domain-shift 的负担全部转到 router 上

### 跟当前论文的关系

| 当前论文（EMNLP submission） | MoS 方向 |
|---|---|
| **Measurement paper**：刻画 forgetting 现象 | **Method paper**：用 MoS 方法消除 forgetting |
| 做诊断（"是什么 / 多严重"）| 做处方（"怎么修"） |
| Phase 6/7：existence proof + cross-target reproduction | Phase 9：MoS 实现 + 与 single-draft baseline 对比 |
| Phase 8：replay 作为 light-weight algorithmic mitigation | MoS 作为 architectural mitigation |

**两篇论文 narrative**：current EMNLP submission 是 Story 1 (problem); MoS 是
Story 2 (solution)。MoS 论文可以用 EMNLP findings 作为 Section 1 motivation。

### 研究问题 (RQs for MoS)

| RQ | 问题 |
|---|---|
| **MoS-RQ1** | *Specialization 真的避免 forgetting 吗？* — frozen specialist 在自己 domain 上的 AL 是否 ≥ single online-trained 的同 domain AL？ |
| **MoS-RQ2** | *Routing accuracy 多高才够？* — 给定 router 的 accuracy x%，MoS 的 effective AL = x · self-AL + (1-x) · cross-AL；x 多大才能超过 baseline？ |
| **MoS-RQ3** | *MoS vs replay (§5.7) 哪个更好？* — 同样 budget 下，MoS 的 forgetting reduction 比 replay 高多少？ |
| **MoS-RQ4** | *MoS 的 production cost 是什么？* — N specialist drafts 的 GPU memory + routing latency overhead 跟 forgetting 节省之间怎么 trade off？ |
| **MoS-RQ5** *(stretch)* | *Granularity sweet spot？* — 5 domain 是否最优，还是 2-3 specialist + each-cover-multiple 更好？ |

---

## 3. 实验设计

### 3.1 MoS 系统设计（4 个 component）

1. **Specialist drafts (N=5)**：每个 specialist 在单 domain 24K 请求上 from-scratch
   train EAGLE3 draft，与 Phase 6 sequential 第一段 *byte-identical* 但 *只训这 1
   段就停*。5 × ~3h GPU = ~15h 单线，或 2-3 节点并行 ~5-7h。
2. **Router**（三种 variant 对比）：
   - **Oracle router**：直接给每个 request 真 domain 标签，当 perfect-routing
     上界。
   - **Heuristic router**：基于 prompt prefix / instruction template 的 zero-shot
     classifier（论文 §5.6 Llama 已经做过 chat-template detection，类似想法）。
   - **Embedding router**：用 sentence-bert 或 prompt 前 N tokens 的 hidden
     state，最近邻到 5 个 specialist 训练集中心。
3. **MoS-ensemble inference**（无 router）：所有 5 specialist 并行 draft，target
   verify，取 max accept length。
4. **MoS-route inference**：router 选 1 个 specialist，只跑那一个。

### 3.2 实验对照

| 系统 | Description | 对应当前论文 |
|---|---|---|
| **B1 single-online sequential** | Phase 6 sequential_seed42 baseline，suffers forgetting | §5.2 |
| **B2 single-online + replay** | Phase 8 reservoir，math drop −55% | §5.7 |
| **B3 frozen pretrained-on-all** | Phase 1-2 baseline_round1，120K shuffled offline pretrain | §4.2 |
| **MoS-O** | Oracle router + 5 specialists | NEW |
| **MoS-H** | Heuristic router + 5 specialists | NEW |
| **MoS-E** | Ensemble (no router) + 5 specialists | NEW |

### 3.3 测量协议

完全复用当前论文的 3 个 metric：
1. **Live AL trajectory**：训练时（specialist training only），观察各 specialist 是否
   monotone improve 而不 oscillate。
2. **Frozen-eval cross-domain matrix**：5 × 5 (eval domain × system) AL 表，
   compute self-domain mean / off-domain mean / overall mean。
3. **Production-realistic mixed traffic**：用 Phase 8 sequential 同 240K reqs，
   measure aggregate AL → throughput tok/s on each system。

### 3.4 关键 sanity check

- Specialist 在 *自己 domain* 的 AL ≥ single-online sequential 在 *同 domain
  R1-end* 的 AL（= 没 forgetting 干扰的 ceiling）；
- Specialist 在 *别人 domain* 的 AL ≤ single-online sequential 在 *同 domain
  R1-end* 的 AL（specialization 不应该 transfer 到 off-domain）；
- Oracle router 的 mixed-traffic AL ≥ single-online + replay；
- Ensemble 的 AL ≥ Oracle router 的 AL（ensemble 是 strict upper bound）。

---

## 4. Timeline (17 天，5/10 - 5/26)

| 日期 | 阶段 | Deliverables |
|---|---|---|
| **5/10 (Sat)** | 当前论文修复 | Fix BLOCKER #2 throughput cost CSV regen + Outline §5.8.3 表更新（已完成 commit `6b87337`）。Fix MAJOR #2 (forgetting_metrics 的 floor=1)、MAJOR #3 (plot label 仍写 floor=1)、MAJOR #5 (reservoir docstring stale)。**Goal**: Outline.md 进入 paper-ready 状态。|
| **5/11 (Sun)** | 当前论文 final pass | 跑独立 review prompt，汇总 BLOCKER/MAJOR 全部 close 之后给师兄一稿。 |
| **5/12 (Mon)** | MoS 设计 doc | 写 `MoS_DESIGN.md` 把 §3 部分细化：specialist train script wrapper 设计、router 接口、SGLang 集成点、bench protocol。**Goal**: 师兄当天 review 设计 |
| **5/13 (Tue)** | 实现 specialist 训练 | 写 `run_mos_specialist.sh`（base 当前 `_run_aurora_core.sh`，TRAFFIC_SEQ 改成单 domain 24K）。Smoke 1 specialist (~30 min)。 |
| **5/14 (Wed)** | 全量 specialist 训练 | 5 specialist 并行投上 (h200 节点 8 GPU 可同时 train 2 个 specialist)，~6-8h 完成全部 5 个。每完成一个立即 DCP→HF convert。 |
| **5/15 (Thu)** | Bench wave specialist self-domain | 5 个 specialist × 自己 domain frozen-eval (200-400 prompts)，得到 self-domain AL ceiling 数字。**Sanity check**：specialist self-AL ≥ Phase 6 sequential R1-end 的对应数字。|
| **5/16 (Fri)** | Bench 5×5 cross-domain matrix | 5 specialist × 5 eval domain = 25 cell bench wave，~10h 全跑完。算 self / off-domain mean。 |
| **5/17 (Sat)** | 实现 Oracle router | 写 `mos_route.py`：给定 (prompt, true_domain) → run that specialist only。集成到 SGLang 的 multi-spec 入口（参考 vendor/aurora/aurora/inference/sgl_engine.py）。 |
| **5/18 (Sun)** | 实现 Ensemble | 写 `mos_ensemble.py`：5 specialist 并行 draft → max accept。注意 GPU memory：5 个 EAGLE3 draft head 加起来 ~250M 参数，单 GPU 能放下；speculator forward pass 5 次串行 / parallelize on 5 streams. 估算 latency overhead < 10%（draft 比 target 小 10×）。|
| **5/19 (Mon)** | 实现 Heuristic / Embedding router | 实现两种轻量级 router：(a) prompt 模板 keyword (5 类 zero-shot pattern); (b) sentence-bert embedding 近邻分类。在 Phase 8 traffic 上验证 router accuracy。|
| **5/20 (Tue)** | Production-realistic mixed traffic bench | 用 Phase 8 sequential 240K traffic 跑 (B1, B2, B3, MoS-O, MoS-H, MoS-E) × full traffic = 6 system × 全 trajectory bench。重 GPU 但 critical → 2 节点 ~24h end-to-end。|
| **5/21 (Wed)** | 数据汇总 + 主图 | 出 paper Fig 1: MoS-vs-baselines aggregate AL (single number per system) + Fig 2: 5×5 cross-domain matrix (specialist self-AL 占主对角) + Fig 3: router-accuracy vs effective AL (MoS-RQ2 swept curve). |
| **5/22 (Thu)** | 数据汇总 + cost analysis | Fig 4: MoS GPU memory + latency overhead vs forgetting reduction Pareto curve（vs Phase 8 replay）。**关键问题**：5 specialist 比 single-draft 多用 5× memory，但 forgetting 完全消除——是否值得？|
| **5/23 (Fri)** | 论文写作 | 写 MoS extended paper section（如果作为 EMNLP submission §5.9 / §6 加进去）or 单独 follow-up paper draft。**Decision point**：和师兄商量是 squeeze 进 EMNLP 还是 split 成 follow-up。|
| **5/24 (Sat)** | 论文写作 + advisor pass | submit draft 给师兄，按 feedback 修改。 |
| **5/25 (Sun)** | Final polish | response 师兄第二轮 feedback。Verify all numbers / paths / figures。|
| **5/26 (Mon, 22:00 Sydney = 20:00 China)** | **DEADLINE** | submit 或 final draft 锁定。|

### Buffer / risk

- **5/14 specialist 训练**：H200 8-GPU 单节点能并行 4 个 specialist train，~7h 完成。
  Risk: GPU 抢占（按当前 cluster 状况，gpuh2001/2002 偶尔被人占用）。Mitigation:
  开始就在 2 节点投 sbatch，4+1 拆开。
- **5/15 bench wave**：5 specialist × 5 eval × 多 ckpt = potentially 1000+ cells.
  Mitigation: 只 bench end-of-train ckpt（specialist 是 frozen，只一个 ckpt），
  cells = 5×5×rep(2) = 50 cells = ~1h。
- **5/20 production bench**：6 system × 240K traffic × 多 ckpt 是大块。
  Mitigation: B1/B2/B3 已经有数据，只需新跑 3 个 MoS variant；reuse Phase 8
  sequential cluster setup。
- **MoS-RQ4 cost analysis**：需要 GPU memory 实测（具体 KV cache + draft head
  combined），不能纯 paper-paper-back-of-envelope。Mitigation: 单跑一个
  benchmark profiling job 即可。

---

## 5. Deliverables 清单（5/26 前必须有）

| Deliverable | 文件 | 状态 |
|---|---|---|
| Current EMNLP submission outline 修复 | `experiments/Aurora-demo1/Outline.md` final | 🟡 in progress (BLOCKER 部分修完) |
| MoS 设计 doc | `MoS_DESIGN.md` | ⏸ 5/12 写 |
| Specialist train script | `experiments/Aurora-demo1/run_mos_specialist.sh` | ⏸ 5/13 写 |
| 5 specialist ckpts | `experiments/Aurora-demo1/checkpoints/mos_*` | ⏸ 5/14 train |
| 5×5 cross-domain matrix | `figures/mos_5x5_matrix.png` + CSV | ⏸ 5/16 |
| Router 实现 | `analysis/mos_route.py` + `mos_ensemble.py` | ⏸ 5/17-5/19 |
| Production bench | `figures/mos_production_throughput.png` + CSV | ⏸ 5/20-5/21 |
| MoS paper section | `experiments/Aurora-demo1/Outline.md §6 (or new file MoS_PAPER.md)` | ⏸ 5/23-5/25 |

---

## 6. 决策点 (need 师兄 confirm)

下面这些选择我倾向有方案但需要师兄拍板：

1. **是 squeeze MoS 进 EMNLP submission（§6 / §5.9 algorithmic-mitigation 升级），
   还是 split 成 follow-up paper？**
   - Squeeze: paper 一篇说全两个 story。但 17 天 timeline 紧，可能赶不上严格
     pre-submission review。
   - Split: 当前 EMNLP submission 干净保留 measurement paper 立场；MoS 做下一篇
     follow-up（NeurIPS / ICLR / MLSys 都合适）。**我倾向 split**。
2. **Router 主推 Oracle 还是 Heuristic？**
   - Paper claim 强度：Oracle 是 perfect-routing 上界 → narrative 是 "如果你能完美
     routing 就解决一切"；Heuristic 是 production-realistic 但 router 准确率
     直接影响 effective AL。
   - **建议 paper 主推 Oracle 给上界，Heuristic 给 production-feasibility 数字**。
3. **Specialist granularity = 5 (per domain) 还是 fewer (e.g. 2 = code/non-code)？**
   - 5 specialist 是 *our 5 domain 自然分组*，但 production traffic 可能不止 5
     类。建议 5 作为 starting point（直接对应当前 paper），后续 sweep。
4. **Cross-target (Llama 8B) 是否在 deadline 前同步做？**
   - 如果做，cost +1 周（5 specialist Llama train 比 Qwen 慢 ~30%）；deadline
     不允许。**建议 deadline 前只做 Qwen 4B specialist，Llama 留 follow-up**。
5. **MoS-ensemble 的 latency 风险**：5 specialist forward 串行肯定慢，能否
   parallelize on 5 stream / 5 SGLang server？需要 SGLang 改动可能巨大。
   **建议 ensemble 仅作为 upper-bound reference**，不主推 production 部署。

---

## 7. Stretch goals (deadline 之后 / follow-up paper material)

- Cross-target: Llama 8B specialist + 5×5 matrix
- Router 训练：用 prompt embedding 训一个轻量 LSTM/MLP classifier
- Adaptive granularity: hierarchical specialist (code-Python / code-Rust / …)
- MoS + replay 组合：specialist 仍允许少量 online finetune + replay buffer
- Theoretical analysis: MoS routing accuracy → effective AL 的 closed form

---

## 8. 立即下一步 (next 48 hours)

1. **今晚（5/9）** finish current paper BLOCKER fixes (commit `6b87337` 已修了
   3 个 BLOCKER + MAJOR #1，剩下 MAJOR #2-5)
2. **5/10 上午** 跑 REVIEW_PROMPT.md 第二轮 audit
3. **5/10 下午** 给师兄发：
   - 当前 paper Outline (with audit close)
   - 这份 MoS plan
4. **5/11** 等师兄反馈，或开始 MoS_DESIGN.md
