# Codex Review — Full Project Sanity Audit (pre-EMNLP, 2026-05-12)

## Mission

EMNLP 2026 deadline 是 **2026-05-26 22:00 EDT**。距 deadline 还有 14 天。
之前 3 轮 Outline + README cleanup（sign flip + AL convention 统一 + MoS interim
data 回填）已 land。现在要你 **整本 paper / repo 范围内做最后一轮独立 review**，
找出仍存在的：

1. 数字 / 表 / 图 之间的不一致（stale numbers, contradiction across docs）
2. 论证缺口（claim 没有对应 evidence / evidence 不支撑 claim）
3. Figure 路径或文件不存在 / 命名不一致
4. Outline ↔ README ↔ analysis scripts 三方约定不齐
5. 任何明显的 reviewer 会一眼挑出的破绽

**严格 review-only**：**不要修改任何文件**。把发现写成 markdown report 报告即可。
我之后会基于你的报告自己改。

## Context — Paper 核心 claim 树

```
RQ1 existence
  └─ Fig 3 sequential 5/5 drop 全负（§4.2）+ Fig 6 shuffled control（§4.3）
RQ2 quantification
  ├─ Fig 10 codetwice (g=0) drop −0.022（§4.4）
  ├─ Fig 11 4round (g=4) drop −0.388（§4.5）
  ├─ Fig 15 HEADLINE: 18× |drop| ratio cross-seed (16.5× / 18×)（§4.6）
  ├─ Fig 20 = Fig 15-Llama: 2.5× absolute |Δ| 跨 target（§5.4）
  └─ Saturating start-AL Fig 13 + frozen-eval Fig 16/17
RQ3 mitigation — MoS proposal（§6）
  ├─ MoS-Oracle vs B1 完成: +0.45 AL on 5/5 (Fig 37 preliminary, B2 missing)
  └─ B2 same-compute baseline RUNNING (94641)
Reviewer-defense
  ├─ §7.1 per-layer Frobenius: attn_k 0.132 late training 排名 #1
  ├─ §7.2 throughput cost: 16-29% Qwen / 20-35% Llama
  └─ §7.3 engineering ablation: |Δ vs A| ≤ 0.0056 vs isolation 0.388 = 14× 差距
```

## Recent State

| Commit | What |
|---|---|
| `c3f1888` | AL convention 单向化 (raw → raw) |
| `6b2533f` | 4 codex-caught + 6 self-caught residuals fixed |
| `665fa55` | 5 figure regen on cluster (4 frozen-eval + comparison_3way) |
| **本次清理（uncommitted）** | Outline 顶 banner / §1.2 / §8 RQ3 / Appendix A Fig 35c + README §0 row 42 / §12.4 #3 — 7 处 stale info 同步到 MoS-Oracle 完成态 |

## Files to read (in this order, on cluster or local)

1. `experiments/Aurora-demo1/Outline.md` (~1104 lines) — paper truth source
2. `experiments/Aurora-demo1/README.md` (~1036 lines) — phase tracking + bug catalog
3. `README.md` (top-level, ~120 lines) — repo-level AL convention statement
4. `AGENTS.md` — workflow + Phase 7 lesson catalog（§0.5.5 RESUME deprecated 等）
5. `experiments/Aurora-demo1/figures/` 目录 listing — 跟 Outline Appendix A 对账

Numerical-claim verification (cluster only, optional):
- `figures/phase6_codetwice_seed42/al_segment_bins.csv` — Outline §4.4 表数字
- `figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round__pct_1.csv` — §4.5 Table 2 数字
- `figures/phase7_llama_4round_seed42/live_al_round_drops_4round__pct_1.csv` — §5.3 cross-target 表
- `figures/mos_bench/comparison_summary.csv` (cluster) — §6.2 MoS-Oracle 数字
- `figures/throughput_analysis/production_cost_per_run_domain.csv` — §7.2 cost bars

## Review dimensions (检查清单)

### A. Outline 内部一致性

- [ ] Status banner (顶部 quote block) 跟 §6.2 / §8 RQ3 / §1.2 contributions 状态一致？
- [ ] Figure 索引 (Appendix A) 覆盖正文所有 ![Fig X](path) 引用？反过来，Appendix A
      列的 figure 都在正文出现？
- [ ] §3.1 "每域 ~50K samples，共 250K" 跟 §6.1 finance 18.7K cap / 总 114,709 reqs
      表述是否兼容？读者是否会被 50K vs 18.7K 困惑？
- [ ] §1.2 contribution table 数字（18× / 2.5× / specialist data）是否跟正文 §4.6 /
      §5.4 / §6 数字对得上？
- [ ] sign convention: 整 Outline 应该统一 "drop = next − prev (drop < 0 = forgot)"。
      检查是否有遗留正号 |drop| 没标 abs / 或写 "decrease" 但其实数据是 next-prev。
- [ ] §4.5 "非 anchor domains" 那张表 ΔR2→R3 / ΔR3→R4 注释 "测的是 recall not
      forgetting"——这个解释是否完整？读者能否在不读 code 的情况下理解？

### B. README 内部一致性

- [ ] §0 当前进度表行间是否前后矛盾（如：response gen RUNNING 但 training 已 done）？
- [ ] §1-§12 中 phase/bug references 是否仍准确？尤其 §10.5 / §11.5 bug catalog
      引用的文件路径 / 行号是否还活着？
- [ ] §12.2 figure 索引（59 figure refs）跟 §0 progress table / Outline Appendix A
      是否互不冲突？
- [ ] §12.4 headline numbers 三个跟 Outline §4.6 / §5.4 / §6.2 完全一致？

### C. Outline ↔ README 跨文档

- [ ] AL convention 表述：Outline §1.4 / Appendix B vs README §7 — 是否说同一件事？
      （"raw SGLang accept_length 与 trainer simulated_acc_len 同 scale"）
- [ ] Phase / experiment 命名：Outline 不提 phase 编号但用 "§4.4 codetwice"；
      README 用 phase 编号 + run tag。两边对照关系清楚吗？
- [ ] MoS 数字：Outline §6.2 表 vs README §0 row 44 vs README §12.4 #3 — 三个
      地方都引 OVERALL 2.83 / +0.45 / +19.4%，verify 三个一致。

### D. Figure 完整性

- [ ] Outline Appendix A 每行 path 应存在 (`ls -la`)？
- [ ] 正文 ![Fig 23](path) / ![Fig 26](path) 等所有引用对应文件存在？
- [ ] Cross-seed bis figures 是否在 Appendix A 都列了对应行？
- [ ] Fig 35c (`cost_bars_4target_2shape.png`) 在 §7.2 引用，刚刚加入 Appendix A
      ——verify 文件存在且 dim 合理。
- [ ] Fig 37 caption 说 "MoS-Oracle vs B1 (B2 still running)"——准确反映了
      `comparison_3way.png` 的内容吗（图里 B2 是 placeholder 还是 missing bar）？

### E. 论证完整性 / RQ → evidence map

- [ ] **RQ1 existence**: §4.2 + §4.3 + §4.4 codetwice same-domain control 三个
      evidence 是否足以独立支撑 "domain-shift forgetting 真实存在" 这个 claim？
      reviewer 会不会问 "你没控制 trainer noise / cold-start effect"？§7.3 ablation
      有没有提供足够 noise-floor 数字回应？
- [ ] **RQ2 quantification**: Fig 15 18× ratio 跨 seed (16.5×/18×)，Fig 15-Llama
      2.5× absolute——absolute vs ratio 两个 cross-comparison 是否被清楚区分？
      （绝对值不可跨 target，ratio 跨 target 可比——这一点在 §5.1 / §5.3 已加 ratio
      列，verify 解释充分）
- [ ] **RQ3 mitigation**: MoS-Oracle 当前 evidence 是 "vs B1 + 0.45 on 5/5"。
      B1 是 online finetune 末态；B2 same-compute mix 还在跑。如果 B2 ≈ MoS，则
      "specialization > mixing" 论点站不住；reviewer 一定会问。Outline §6.2 是否
      preemptively 处理这个 risk？

### F. Stale / outdated 信息

- [ ] 日期 stamps: 找所有 "TBD" / "5/22 回填" / "预计 ~17-20:00 5/12" / 等具体
      日期——今天 5/12，未来日期是否都还合理？
- [ ] Outline § references 是否还指向真实存在的 section（重排过 section 编号
      后的孤儿引用）？
- [ ] "future work" 提及的 follow-up（learning router / Llama specialist / scaling sanity）
      是否还跟 §6 / §12.3 not-budgeted 列表一致？

### G. Code / scripts (sample only, depth ≤ 2)

- [ ] `analysis/aggregate_mos_bench.py` + `analysis/plot_mos_comparison.py`：post-cleanup
      raw → raw pipeline 是否真的无残留 ±1.0？(grep `+ 1` / `- 1` / `subtract` 范围内)
- [ ] `tools/build_specialist_data.py`：finance 18.7K cap 在脚本里如何 handle？
      Outline §6.1 解释跟代码行为是否对得上？
- [ ] `analysis/frozen_eval_trajectory.py`：post-fix 默认 `--subtract-bonus=0.0`？
      help text 中是否还有 stale "trainer floor=0" 字样？

### H. Paper-ready 评估

- [ ] 如果今天就要 submit，最 critical 的 missing 是什么？（candidate：B2 baseline
      数字 / Llama MoS 实验 / scaling sanity / replay 重新进 paper）
- [ ] Section 顺序是否合理？读者能否从 §1 → §8 → Appendix 顺读理解？
- [ ] 是否有 reviewer "我一眼能挑出来" 的破绽——比如 "你比 B1 只是因为 B1 是
      online 而 MoS 是 offline，根本不是 fair comparison"？Outline §6.1 关键控制 1/2
      处理够吗？

### I. 数字精度 + cross-CSV 验证（可选，cluster 上跑）

如果方便 SSH cluster，跑这些 quick checks：

```bash
# §6.2 MoS 表 OVERALL=2.83, +0.45 — verify
ssh gpupcy "awk -F, 'NR>1 {sum+=$3; n++} END{print sum/n}' \
  /data/.../figures/mos_bench/aggregate.csv"  # 期望 ~2.83

# §4.5 Table 2 code anchor 4 drops — verify −0.388 / −0.407 / −0.367
ssh gpupcy "head /data/.../live_al_round_drops_4round__pct_1.csv"

# §7.3 noise floor 0.0018 — verify  
ssh gpupcy "diff between phase6_codetwice_seed42 vs seed43 drop_btw"
```

## Output Format

写一份 markdown report，结构：

```
# Codex Full-Project Audit — 2026-05-12

## Verdict: [CLEAN / NEEDS_FIX / BLOCKING_ISSUES]

## A. Outline 内部
- [PASS/WARN/FAIL] description
- ...

## B. README 内部
...

## C. Outline ↔ README
...

## D. Figures
...

## E. RQ → evidence
...

## F. Stale info
...

## G. Code spot-check
...

## H. Paper-ready judgment
...

## I. Numerical verify (if SSH was available)
...

## Top 3 most urgent
1. ...
2. ...
3. ...

## Nitpicks (cosmetic, can ignore)
- ...
```

每条 finding 要包含：
- 文件路径 + 行号（如可定位）
- 当前文本（短 quote）
- 为什么是问题
- 建议怎么改（**不要自己改，只建议**）

把 FAIL/WARN 都写进来，最后 "Top 3" 帮我 prioritize。

## Rules

- **不修改任何文件** — review-only
- 你可以 ssh `gpupcy` (`gpupcy2.cluster.local`)，但不必须；纯 local review 也 OK
- 不需要跑训练 / 不需要起 sbatch；最多读 CSV
- 信息量优先于篇幅；同质 finding 合并报告
- 如果有冲突的两处 claim、不确定哪个正确，列出两边 + 给我判断依据，**不要替我决定**

时长预算：~30 分钟人脑 / ~5 分钟读 + grep。
