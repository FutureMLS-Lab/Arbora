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

1. `experiments/Aurora-demo1/Outline.md` — paper outline + 数字（约 1500 行）
2. `experiments/Aurora-demo1/README.md` §10 / §11 / §12 — 实验运行细节（job log + bug
   catalog + final inventory）
3. `AGENTS.md` §0.1 — 项目状态 / branch
4. 关键代码文件（按需打开）：
   - `experiments/Aurora-demo1/analysis/al_segment_bins.py` — 主 binning 逻辑
   - `experiments/Aurora-demo1/analysis/plot_AL_vs_requests.py` —
     `steps_to_cum_requests_ts` (cum_req 计算)
   - `experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py` —
     SGLang floor=1 → trainer floor=0 的 `--subtract-bonus` 应用点
   - `experiments/Aurora-demo1/analysis/compare_replay_3way.py` /
     `plot_phase8_replay_trajectory.py` — Phase 8 mitigation 的可视化
   - `experiments/Aurora-demo1/analysis/per_layer_forgetting.py` — Frobenius
     位移分析
   - `experiments/Aurora-demo1/analysis/throughput_per_domain.py` /
     `plot_throughput_trajectory.py` — §5.8.3 throughput 链路
5. 关键 vendor 代码（验证 trainer 端 AL 定义）：
   - `vendor/aurora/aurora/training/eagle3_trainer.py:395-415` —
     `train/simulated_acc_len` 的精确计算（`sum_i Π(acc_j) for j ≤ i`，floor=0）

---

## 审计 Checklist（请按这个列表逐条核验）

### 1. Bonus token convention（floor=0 vs floor=1）

paper 主张 *所有 AL 数字统一 trainer 约定 floor=0（不含 bonus token）*。请验证：

- [ ] trainer log 的 `acc_len=X.XX` 字段就是 `simulated_acc_len`，**不含 bonus**
  （在 vendor 代码里精确确认）。
- [ ] 所有读 `acc_len_per_step.tsv` 的 analysis 脚本（live-AL pipeline）都是 floor=0。
- [ ] 所有读 SGLang event log / `frozen_eval_trajectory.csv` 的脚本都正确 subtract
  bonus（默认 `--subtract-bonus 1.0`）。**特别检查**：
  - `analysis/frozen_eval_trajectory.py` 的 subtract 是否生效；
  - `analysis/forgetting_metrics.py` / `forgetting_metrics_4round.py` 是否正确
    处理（README §7 说明）；
  - `tools/ingest_event_log.py` 输出的 `AL_mean` 是 floor=1 raw（注意，下游必须
    显式 subtract）；
- [ ] Outline 主表（§5.3 / §5.4 / §5.5 / §5.6 / §5.7）所有数字之间是 *同一坐标系
  比较*，不存在 mixed convention。

### 2. Segment 定义 + cum_req 计算

`al_segment_bins.py` 与 `steps_to_cum_requests_ts` 对 *变长 segment* 的处理：

- [ ] 对 Phase 8 replay slot（240-2000 reqs）：seg_n_samples 是否正确传入？
  确认 cum_starts / within_reqs 用的是 per-seg 真实 reqs，不是全局 per_seg=24K。
  跑下面这个 sanity 验证 (cluster 端):
  ```bash
  conda run -n specforge python -c "
  import csv
  rows = list(csv.DictReader(open(
    'experiments/Aurora-demo1/results/phase8_replay_seed42/al_segment_bins.csv')))
  for s in range(15):
      seg_rows = [r for r in rows if int(r['seg_idx'])==s and r['bin_kind']=='pct_1']
      if seg_rows:
          last = max(seg_rows, key=lambda r: int(r['bin_idx']))
          print(f'seg{s} {last[\"segment\"]:35} last_bin_end_req={last[\"bin_end_req\"]}')
  "
  ```
  期望：replay-after-math last_bin_end_req ≈ 400，replay-after-chat ≈ 2000，
  main segs = 24000。**任何偏差都是 bug**。
- [ ] 对均匀 24K segs (Phase 6 / 7)：seg_n_samples=None fallback 路径是否确实给
  出与早期版本 byte-compatible 的输出（commit c8559b5 之前的图作 baseline 对比）。

### 3. End-of-segment AL 测量窗口

paper §5.2 / §5.6.1 / §10.4.1 所有 R1/R2 end-AL 表都该用 *last 1000 reqs*
窗口（与 §5.4.3 的 W=1000 reqs 统一）。

- [ ] 检查 `analysis/plot_phase3_results.py` 的 `end_of_segment_metrics`：
  签名是 `tail_reqs=1000, per_segment_reqs=24000`，`tail_frac =
  tail_reqs / per_segment_reqs`，从 `run_meta.json` 读 per_segment 而不是
  hardcode。
- [ ] 同检查 `analysis/compare_runs.py` 的 `end_of_segment` 函数。
- [ ] Outline 表中数字是否对应 last-1k-reqs 窗口而不是更老的 last-15%-window？
  快速对账：sequential_seed42 mean R2-R1 应该是 +0.234（last-1k-reqs），不是
  +0.262（last-15%-window）。

### 4. 4round_codereuse 的列含义

§5.4.1 的 ΔR1→R2 / ΔR2→R3 / ΔR3→R4 三列：

- [ ] **code anchor（4 轮全用 round1/code，byte-identical）的三个 ΔR 都是真
  forgetting**——理由：每轮 code 段的 prompts 完全相同，所以每次 cross-round
  drop 测的就是 "同一 prompt 在 4 段非-code 介入后的 acceptance 跌幅"。
- [ ] **non-anchor domains 的 ΔR2→R3 / ΔR3→R4 不是 forgetting**——R3 = round1/*
  prompts 重曝、R4 = round2/* prompts 重曝，drop 测的是 *recall on previously-
  seen prompts + cumulative training* 的合成量。Outline 是否正确区分这两类列、
  没有把 non-anchor recall 列当 forgetting？

### 5. Phase 8 replay schedule

§5.7：Variant A (stratified per-domain held-out) vs Variant B' (1% reservoir cumulative)。

- [ ] traffic_timeline.csv 的 15 段：5 个 main 24K segs + 5 个 replay slots
  (400/800/1200/1600/2000 for A，240/480/720/960/1200 for B') + 5 个 R2 main
  segs。**replay slot 数据 source 是否正确**：A 用每 domain pool[48K:50K]
  held-out 切片，B' 用 trainer 累计已见 reqs 的 1% 随机打乱。
- [ ] Fig 28 / 29 的 Sequential baseline 是 `sequential_seed42` (Qwen 4B Phase 6)
  而不是 `phase7_llama_sequential_seed42` (Llama)——见 commit f526491。
- [ ] §5.7.1 headline 数字 (math drop 缩 67.6% / code 22.1% / cs 15.9% / fin
  4.5% / chat 0.2%) 是从 al_segment_bins 直接出还是 compare_replay_3way 的
  derivative？数据 lineage 是否清晰可追溯到原始 acc_len_per_step.tsv？

### 6. Causal 论点 (Fig 15 18× isolation drop ratio)

§5.5 的核心 claim：codetwice (g=0) drop +0.022 vs 4round (g=4) drop +0.388 →
18× ratio。这是 paper 的 #1 头条。

- [ ] codetwice 与 4round 是否真 *byte-identical prompts*？验证 md5：
  `cache/dataset/aurora_segments/round1/code.jsonl` 在两个 run 的 timeline.csv
  里指向的 jsonl 必须是同一个文件 (md5 相同)。
- [ ] 控制变量 strict：`--temperature 0` + `--no-shuffle` + 同 seed=42 + 同 lr
  + 同 dispatch_batch_size + 同 model + 同 trainer hyperparams。任何一个不一致
  都会让 18× ratio 不再是 *isolation 的 causal effect*。
- [ ] cross-seed (seed=43) 的 18× / 16.5× 跟 seed=42 是否 reproducible？

### 7. Llama cross-target (Fig 15-Llama 2.5× absolute Δ)

§5.6.4：Llama codetwice -0.032 vs 4round +0.893 → abs Δ 0.925 vs Qwen 0.366
= 2.5× absolute magnitude。

- [ ] Llama codetwice 跟 Llama 4round 是否真 byte-identical prompts（同
  cache/dataset/aurora_segments/round1/code.jsonl）？
- [ ] Llama 4round 的 20/20 segs 是否完整？检查
  `experiments/Aurora-demo1/results/phase7_llama_4round_seed42/traffic_timeline.csv`
  应有 20 行全部 exit_code=0，n_samples=24000。
- [ ] Llama 4round 的 acc_len_per_step.tsv 行数是否合理（应 ≈ 60000 step ×
  1 line/step ≈ 58000-60000）。**特别检查 step1_count == 1**（防 bug 8 trainer
  log append 污染）。

### 8. Per-layer Frobenius (§5.8.2)

attn_k dominance + 1.50→0.65 monotone decay + cross-seed delta <1%。

- [ ] `analysis/per_layer_forgetting.py` 的 layer-group mapping 是否覆盖 EAGLE3
  draft 的全部 11 组参数（embed / fc / 4 attn / 3 mlp / layernorm / lm_head）？
- [ ] `relative_movement = ‖W_{t+500} − W_t‖_F / ‖W_t‖_F` 这个比值是否对
  embed / lm_head 这种 vocabulary scale 极大的层 dominantly 有效（不会被 norm
  归一化掩盖）？
- [ ] `per_layer_forgetting.csv` 的 220 rows = 20 segs × 11 layer groups 吗？
  (cross-seed 也是同结构 220 rows 吗)？
- [ ] **paper claim**：attn_k 0.16-0.19 vs attn_q/v 0.07-0.09，**比值是否真的
  ≥ 2× across all 20 segs**？随机抽 3 个 seg 验证。

### 9. Throughput (§5.8.3)

- [ ] Fig 35a / 35b（新 trajectory chart）是否正确把 trainer ckpt iter 映射到
  6/20 个 segment：codetwice 6 segs × 3000 train steps = 18000 steps；
  4round 20 × 3000 = 60000 steps。
- [ ] cost summary table 的 peak/trough 是 *self-domain 的 peak* 还是 *任何
  domain 的 peak*？（应该是 self-domain：trainer 训练这个 domain 时 eval=同
  domain 的 tok/s peak vs trainer 离开后 eval=同 domain 的 tok/s trough）。
- [ ] AL → tok/s slope 的 per-domain 数字（math 154 / code 93 / cs 128 /
  fin 126 / chat 138）是否对得上 `throughput_per_cell.csv` 的 linear regression？

### 10. 工程消融 §5.8.4

- [ ] Variant A baseline 的 drop_btw +0.0219 = `seg 1 last AL − seg 2 first AL`
  in `phase6_codetwice_seed42/al_segment_bins.csv` (pct_1 binning)，验证一致。
- [ ] Variant B (`ablate_accumulate8_codetwice_seed42`) 跟 Variant A *只有*
  `draft_accumulation_steps=8` 这一个工程超参不同（其它 lr / seed / batch_size /
  TRAFFIC_SEQ 全部一致）？
- [ ] Variant C (`ablate_l2reg_codetwice_seed42`) 跟 Variant A *只有*
  `weight_decay=0.01` 这一个工程超参不同？
- [ ] noise floor 0.0018 的来源：phase6_codetwice_seed42 (+0.0219) vs
  phase6_codetwice_seed43 (+0.0237) 的 absolute delta。验证：
  `seed=42 al_segment_bins.csv` 和 `seed=43 al_segment_bins.csv` 重新算
  `seg 1 last − seg 2 first`。

### 11. Outline 整体一致性

- [ ] 所有 figure inline 引用的 path 都存在 disk 上（已验证 46/46，但 MAJOR
  改动后请重验）。
- [ ] Fig 编号无冲突（Fig 30/31/32 既出现在 Phase 8 single-run trajectory 也
  出现在 §5.8 的早期 draft 里——确认现在是 Fig 30/31/32/33 给 Phase 8、Fig
  34/34-bis/35/36 给 §5.8）。
- [ ] Status block 的三个 paper headline 数字（18× / 2.5× / 67.6%）跟正文
  §5.5 / §5.6.4 / §5.7.1 是否完全一致？
- [ ] 论文 contribution 三件套（§1.2）的具体数字是否跟正文一致？
- [ ] paper 应该是 measurement paper（不是 method paper）。Outline 里有没有任
  何地方含蓄地把本工作 frame 成 method paper（例如 "我们提出 X"）？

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
