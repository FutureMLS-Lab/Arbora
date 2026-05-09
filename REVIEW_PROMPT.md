# 论文素材独立审计 prompt（专业 reviewer 视角）

## 你的角色

你是一名外部 reviewer / 学术合作者，**第一次接触本工作**。你的任务是把
`experiments/Aurora-demo1/Outline.md`（论文 outline + 量化结果）当成 EMNLP
short paper 投稿前的最终 dry run，**找出关键设计/数字/图的潜在问题**。

工作风格：
- 不要客气，直接列出疑点；
- 每条疑点必须配 *具体的 path:line + 数据证据*，**别口头空指**；
- 区分 BLOCKER（投稿前必须修，不修可能被 desk-reject）/ MAJOR（影响 reviewer
  评分的硬伤）/ MINOR（presentation polish）；
- 你的最终输出是一份 markdown 报告，写到本仓库根的 `REVIEW_REPORT.md`。

---

## 必读起点（按顺序）

1. `experiments/Aurora-demo1/Outline.md` — paper outline + 数字（约 1000 行）
2. `experiments/Aurora-demo1/README.md` §10 / §11 / §12 — 实验运行细节（job log
   + bug catalog + final inventory）
3. `AGENTS.md` §0.1 — 项目状态 / branch
4. 关键代码文件（按需打开）：
   - `experiments/Aurora-demo1/analysis/al_segment_bins.py` — 主 binning 逻辑
   - `experiments/Aurora-demo1/analysis/plot_AL_vs_requests.py` —
     `steps_to_cum_requests_ts` (cum_req 计算) + Fig 3 layout (trajectory + 右侧 table)
   - `experiments/Aurora-demo1/analysis/compute_sequential_forgetting.py` —
     §4.2 sequential drop = R2_start - R1_end (next - prev), pct_1 binning
   - `experiments/Aurora-demo1/analysis/live_al_round_drops_4round.py` —
     §4.5 4round cross-round drops, pct_1 binning
   - `experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py` —
     §4.5 start-AL saturation + delta progression (W=1000 only after 2026-05-10
     drop of W=120/240; 这两个窗口在 math R1 cold start 数据为空)
   - `experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py` —
     SGLang floor=1 → trainer floor=0 的 `--subtract-bonus` 应用点
   - `experiments/Aurora-demo1/analysis/per_layer_forgetting.py` — Frobenius
     位移分析
   - `experiments/Aurora-demo1/analysis/throughput_per_domain.py` /
     `plot_throughput_cost_bars.py` — §7.2 throughput cost + grouped bar 图链路
   - `experiments/Aurora-demo1/analysis/plot_sequential_forgetting.py` —
     §5.1 cross-target qwen vs llama ratio comparison (drop / R1_end)
5. 关键 vendor 代码（验证 trainer 端 AL 定义）：
   - `vendor/aurora/aurora/training/eagle3_trainer.py:395-415` —
     `train/simulated_acc_len` 的精确计算（`sum_i Π(acc_j) for j ≤ i`，floor=0）

---

## 审计 Checklist（请按这个列表逐条核验）

### 1. 度量方向约定（贯穿全文）

paper 全文统一使用 **drop = next - prev**（后段头 − 前段末）：
- drop < 0 = 遗忘（trainer 离开该 domain 后再回来时 AL 跌了）
- drop > 0 = monotone learning（无 isolation）

请验证：

- [ ] §4.2 / §4.3 / §4.4 / §4.5 / §4.6 / §5.1 / §5.3 / §5.4 / §7.3 / §8 所有
      drop 数字符号一致（forgetting 都是负号）。
- [ ] Fig 3 (sequential trajectory + 右侧 table)、Fig 12 (4round drops)、
      qwen_vs_llama plot 的标签都明确写出 "drop = next - prev (drop < 0 =
      forgot)" 或 "drop = R2/X start − R1/X end"。
- [ ] §4.6 headline ratio 用的是 **|drop| ratio = 18×**（不是带符号 ratio）。
- [ ] §5.4 cross-target 用的是 **|Δ| (4round vs codetwice)**（不是带符号差）。
- [ ] 任何 "+0.388" / "+0.022" 等老符号没漏改干净。

### 2. Bonus token convention（floor=0 vs floor=1）

paper 主张 *所有 AL 数字统一 trainer 约定 floor=0（不含 bonus token）*。请验证：

- [ ] trainer log 的 `acc_len=X.XX` 字段就是 `simulated_acc_len`，**不含 bonus**
      （在 vendor 代码里精确确认）。
- [ ] 所有读 `acc_len_per_step.tsv` 的 analysis 脚本（live-AL pipeline）都是 floor=0。
- [ ] 所有读 SGLang event log / `frozen_eval_trajectory.csv` 的脚本都正确 subtract
      bonus（默认 `--subtract-bonus 1.0`）。**特别检查**：
  - `analysis/frozen_eval_trajectory.py` 的 subtract 是否生效；
  - `tools/ingest_event_log.py` 输出的 `AL_mean` 是 floor=1 raw（注意，下游必须
    显式 subtract）；
- [ ] §7.2 throughput cost 用 tok/s（含 bonus，production-realistic），与 AL 是
      不同 metric，不需要做 floor 对齐。Outline 是否清晰区分了 "AL=floor 0
      production-deduplicated" vs "tok/s=floor 1 production-realistic"？
- [ ] Outline 主表（§4.x / §5.x / §7.x）所有数字之间是 *同一坐标系比较*，不存
      在 mixed convention。

### 3. Drop window 约定（pct_1 = last/first 1%）

paper 全文统一 **pct_1 binning**（last 1% / first 1% bin，PER_SEG=24K 时 ≈
240 reqs/bin）。请验证：

- [ ] §4.2 sequential 的 `compute_sequential_forgetting.py` 读的是
      `bin_kind == "pct_1"`，不是 reqs_1000 或其他 binning。
- [ ] §4.5 4round 的 `live_al_round_drops_4round.py` 也是 pct_1。
- [ ] §7.3 engineering ablation 的 drop_btw 0.0219 / 0.0275 / 0.0235 是 pct_1。
- [ ] Fig 3 marker 用 `end_of_segment_last_k` / `start_of_segment_AL` with
      `win_reqs = pct1_reqs = per_seg * 0.01 = 240` (PER_SEG=24K 时)，跟
      Outline §4.2 table 数字 byte-identical。
- [ ] §4.5 start_al_round_progression__start.png 的 W=1000 panel：math R1 = 0.38
      （cold start trainer warmup 后捕获到的最早值）；W=120/240 panel **已被
      去掉**因为 trainer warmup 让那两个窗口里 math R1 有 0 logged steps。

### 4. Segment 定义 + cum_req 计算

`al_segment_bins.py` 与 `steps_to_cum_requests_ts` 对均匀 24K segment 的处理：

- [ ] codetwice 6×24K + 4round 20×24K + sequential 10×24K + shuffled 10×24K
      所有 traffic_timeline.csv 的 n_samples 都是 24000。任何 segment exit_code
      != 0 都是 BLOCKER。
- [ ] cum_req 计算在 (Phase 6 / 7) 24K 等长 segment 下与早期版本 byte-compatible
      （commit c8559b5 之前的图作 baseline 对比）。

### 5. 4round_codereuse 的列含义

§4.5 的 ΔR1→R2 / ΔR2→R3 / ΔR3→R4 三列：

- [ ] **code anchor（4 轮全用 round1/code，byte-identical）的三个 ΔR 都是真
      forgetting**——理由：每轮 code 段的 prompts 完全相同，所以每次 cross-round
      drop 测的就是 "同一 prompt 在 4 段非-code 介入后的 acceptance 跌幅"。
- [ ] **non-anchor domains 的 ΔR2→R3 / ΔR3→R4 不是 forgetting**——R3 = round1/*
      prompts 重曝、R4 = round2/* prompts 重曝，drop 测的是 *recall on previously-
      seen prompts + cumulative training* 的合成量。Outline §4.5 是否清楚地标
      注 "ΔR1→R2 = forgetting / ΔR2→R3 = recall on R1 / ΔR3→R4 = recall on R2"。

### 6. Causal 论点 (§4.6 Fig 15 18× isolation drop ratio)

§4.6 的核心 claim：codetwice (g=0) drop −0.022 vs 4round (g=4) drop −0.388 →
**|drop| ratio 18×**。这是 paper 的 #1 头条。

- [ ] codetwice 与 4round 是否真 *byte-identical prompts*？验证 md5：
      `cache/dataset/aurora_segments/round1/code.jsonl` 在两个 run 的
      timeline.csv 里指向的 jsonl 必须是同一个文件 (md5 相同)。
- [ ] 控制变量 strict：`--temperature 0` + `--no-shuffle` + 同 seed=42 + 同 lr
      + 同 dispatch_batch_size + 同 model + 同 trainer hyperparams。任何一个不一致
      都会让 18× ratio 不再是 *isolation 的 causal effect*。
- [ ] cross-seed (seed=43) 的 18× / 16.5× 跟 seed=42 是否 reproducible？

### 7. Llama cross-target (§5.4 Fig 15-Llama 2.5× absolute |Δ|)

§5.4：Llama codetwice +0.032 vs 4round −0.893 → |Δ| 0.925 vs Qwen 0.366
= 2.5× absolute magnitude。

- [ ] Llama codetwice 跟 Llama 4round 是否真 byte-identical prompts（同
      cache/dataset/aurora_segments/round1/code.jsonl）？
- [ ] Llama 4round 的 20/20 segs 是否完整？检查
      `experiments/Aurora-demo1/results/phase7_llama_4round_seed42/traffic_timeline.csv`
      应有 20 行全部 exit_code=0，n_samples=24000。
- [ ] Llama 4round 的 acc_len_per_step.tsv 行数是否合理（应 ≈ 60000 step ×
      1 line/step ≈ 58000-60000）。**特别检查 step1_count == 1**（防 trainer
      log append 污染）。
- [ ] §5.1 / §5.3 cross-target 是否使用 **ratio (drop / R1_end)** 而不是 absolute
      drop 做对比（不同 target 的 R1 end ceiling 不一样，绝对值不可比）。
      Qwen mean ratio = −12.5% vs Llama mean ratio = −14.7%，
      gap 主要来自 code (Qwen −16.9% vs Llama −29.7%, 1.76×)。

### 8. Per-layer Frobenius (§7.1)

attn_k late-training dominance + cross-seed reproducible。

- [ ] §7.1 是否清楚说明数据来源是 `phase6_4round_codereuse_seed42` (Qwen 4B)？
- [ ] §7.1 是否清楚说明 11 个 layer group 来源（EAGLE3 draft state_dict 的 named
      params，覆盖 100% 参数：embed_tokens / fc / midlayer.self_attn.{q,k,v,o}_proj /
      midlayer.mlp.{gate,up,down}_proj / 4 个 layernorm 合并 / lm_head）？
- [ ] `analysis/per_layer_forgetting.py` 的 `LAYER_GROUPS` dict 跟 §7.1 描述一致。
- [ ] `relative_movement = ‖W_{t+500} − W_t‖_F / ‖W_t‖_F` 这个比值是否对
      embed / lm_head 这种 vocabulary scale 极大的层 dominantly 有效（不会被 norm
      归一化掩盖）？
- [ ] `per_layer_forgetting.csv` 的 220 rows = 20 segs × 11 layer groups 吗？
      (cross-seed 也是同结构 220 rows 吗)？
- [ ] **paper claim**：attn_k late 平均 0.132，attn_q 0.120，attn_v 0.057 —
      attn_k 是 late-training 位移最大的层。随机抽 3 个 seg 验证 attn_k > attn_q
      > attn_v 顺序成立。

### 9. Throughput (§7.2)

- [ ] §7.2 cell 数：4 run (Qwen+Llama × codetwice+4round) × 5 domain = **20 cell
      grid**；其中 codetwice chat 列 2 个 cell（Qwen + Llama）因为 chat 是最后一
      段没有 cross-seg trough，强制 0%。剩 18 个有效 cell。Outline 是否清楚标注
      这个 0% 占位？
- [ ] Fig 35a / 35b（trajectory chart）是否正确把 trainer ckpt iter 映射到 6/20
      个 segment？
- [ ] Fig 35c (cost bar) 数据来源 `production_cost_per_run_domain.csv` 与
      Outline §7.2 表数字是否一致？
- [ ] cost summary table 的 peak/trough 是 *self-domain 的 peak* 还是 *任何
      domain 的 peak*？（应该是 self-domain：trainer 训练这个 domain 时 eval=同
      domain 的 tok/s peak vs trainer 离开后 eval=同 domain 的 tok/s trough）。

### 10. 工程消融 §7.3

- [ ] Variant A baseline 的 drop_btw −0.0219 = `start_code² AL − end_code¹ AL`
      in `phase6_codetwice_seed42/al_segment_bins.csv` (pct_1 binning)，验证一致。
      **特别注意符号**：drop = next - prev，所以是负数。
- [ ] Variant B (`phase4_codetwice_grad_accum_8`) 跟 Variant A *只有*
      `draft_accumulation_steps=8` 这一个工程超参不同（其它 lr / seed / batch_size /
      TRAFFIC_SEQ 全部一致）？
- [ ] Variant C (`phase4_codetwice_wd_0p01`) 跟 Variant A *只有*
      `weight_decay=0.01` 这一个工程超参不同？
- [ ] noise floor 0.0018 的来源：phase6_codetwice_seed42 (−0.0219) vs
      phase6_codetwice_seed43 (−0.0237) 的 absolute delta = 0.0018。验证：
      `seed=42 al_segment_bins.csv` 和 `seed=43 al_segment_bins.csv` 重新算
      `start_code² − end_code¹`（pct_1 binning）。
- [ ] §7.3 是否清楚说明 noise floor 的逻辑：noise floor = "完全相同实验、只换
      seed" 时 drop 自身抖动的幅度（不来自任何超参变化，只来自 random data
      shuffle）。任何 variant 与 A 的 |Δ| < 0.0018 都视作 "跟纯换 seed 不可
      区分"。

### 11. §6 MoS 设计（mitigation，实验数据待回填）

§6 是 paper 的 RQ3 mitigation 部分。**实验数据正在收集中**（specialist 训练
+ B2 训练 + 三 system bench），但实验 *设计* 应该已经清楚。请审：

- [ ] **specialist 训练数据 vs bench 数据**：specialist 训练用 *新采样* 的 24K
      reqs/domain（与 §4.2 sequential 240K bench 不重叠）。Outline 是否清楚地论
      证为何这样设计（避免 memorization advantage）？raw 5-domain corpora 是否
      真有 ≥50K reqs 的 headroom 可以再抽 24K？
- [ ] **B2 baseline 设计**：5×24K = 120K reqs mixed shuffle，同 SpecForge offline
      + 同 epoch / lr。**与 MoS-Oracle 是 same-compute 对照**——5 specialist 总
      训练数据 = 120K reqs，B2 也是 120K reqs；区别只是 "5 个 single-domain
      independent" vs "1 个 mixed-domain"。
- [ ] **Oracle router 0 训练**：bench 的 traffic_timeline.csv 里每段 segment
      自带 `round1/math` 等 label，inference 时直接 lookup。Outline 是否清楚 "0
      router 训练" 是有意 scope 限制（学习型 router 留 follow-up）？
- [ ] **判定标准**：MoS-Oracle vs B1 / MoS-Oracle vs B2 各 ≥ 0.10 AL 才能 claim
      "routing 是 inference-time 真有效的 mitigation"。Outline 期望落点是否
      reasonable？

### 12. Outline 整体一致性

- [ ] 所有 figure inline 引用的 path 都存在 disk 上。
- [ ] Fig 5 / Fig 7 / Fig 18 已经全部从 Outline 删除（用户判定 useless / 没法
      对比 / 太挤）；index 也清理了。
- [ ] Fig 编号无冲突。
- [ ] Status block 简洁（不含历史 headline 数字、AL convention 注解、过去日期）。
- [ ] 论文 contribution 三件套（§1.2）的具体数字是否跟正文一致？
- [ ] paper 应该是 measurement paper（不是 method paper）。Outline 里有没有任
      何地方含蓄地把本工作 frame 成 method paper（例如 "我们提出 X"，但
      contribution 其实是 measurement）？MoS 是 mitigation proposal，不是 paper
      的主 contribution（measurement 才是）。
- [ ] Outline 里**完全没有 replay 字眼**——replay 是过去探索的失败路径，已经
      全部从 Outline 移除（保留在 README §11 历史路径里）。任何 replay reference
      残留都是 BUG。

---

## 输出格式

写到 `REVIEW_REPORT.md`，结构：

```markdown
# 论文素材独立审计报告

## 总体判断
（1 paragraph：BLOCKER / MAJOR / MINOR 各几条；推荐论文是否可以投稿）

## BLOCKER（必须修）
1. 标题
   - **Where**: file:line / Outline §X.Y
   - **Issue**: 具体疑点
   - **Evidence**: 我跑了什么 / 看了什么 → 看到了什么数字
   - **Fix recommendation**: 一句话怎么改

## MAJOR
（同上格式）

## MINOR
（同上格式）

## 我额外做的 sanity check（即使没问题也列）
- check 名 / 验证方法 / 结论 ✅
```

---

## 工作约束

- **时间预算**：~2-3h；超过就停下记录已发现的问题。
- **不要修改代码 / Outline / 任何 source 文件**——只读、不写。报告里只给 fix
  recommendation，让原作者自己改。
- 如果某个 check 需要在 cluster 上跑（SSH alias `gpupcy2`），先 `git status`
  看 server 当前 branch 是不是 `claude/phase8-replay-mitigation`，不是就拒绝
  跑数据 query（避免数据 mismatch）。
- 写报告时 *引用 git commit hash 而不是 "current state"*——比如 "as of commit
  87665c0"，方便 traceability。

最终交付：`REVIEW_REPORT.md` + 一句话 verdict（paper 状态）。
