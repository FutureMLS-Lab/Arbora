# MoS Pipeline 二次 Audit — Coverage Gaps + 后修验证 (Codex)

## Context（必读）

第一轮 audit 已完成（`REVIEW_REPORT_MOS.md`），核心 finding 是
`aggregate_mos_bench.py` 和 `frozen_eval_trajectory.py` 在 SGLang
`accept_length` 上做 `-1.0` 减法是 over-correction。Empirical cross-check on
phase6_codetwice:

| Measurement | Value |
|---|---:|
| Live trainer `simulated_acc_len` math seg0 last 50% bins | 3.042 |
| Same draft frozen SGLang raw `accept_length` math eval | 3.075 |

→ 两者 essentially equal in this codebase. `-1.0` 是 over-correction by ~1.0.

**已修复**（display-layer only，避免动 scripts + 重跑 bench）：
- `plot_mos_comparison.py:read_aggregate` 加 `+1.0`
- Outline §6.2 / §4.4 / §4.5 / §5.3 frozen-eval 表所有 cell 手动 `+1.0`
- comparison_3way.png 重画

§6.2 conclusion flipped:
- Before: MoS-Oracle 1.825 vs B1 2.376 = **−0.55 underperform**
- After (+1.0 correction): MoS-Oracle 2.825 vs B1 2.376 = **+0.45 outperform on 5/5 domains**

第一轮 audit 详见 `REVIEW_REPORT_MOS.md`。本 prompt 是第二轮 codex 审计，
**只查第一轮没覆盖到 / 仍不确定的部分**。

---

## 你的任务

作为 codex（code-aware second reviewer），sweep 整个 codebase 找出第一轮 audit
没覆盖到的潜在问题，特别针对以下 5 个 coverage gap。

最终交付：`REVIEW_REPORT_MOS_V2.md`（仓库根），按 BLOCKER / MAJOR / MINOR /
CLEAR 分类。

---

## Coverage Gap 1: `finalize_mos_bench.sh` 端到端正确性

94781 `mos_finalize` SLURM job 有 dependency chain `afterany:94640:94641`，
当两个 bench 都 terminal 时自动跑 `aggregate_mos_bench.py` + `plot_mos_comparison.py`。

**Question**：这个自动 chain 在 +1.0 修复后还正确吗？

需要 verify:
- [ ] `aggregate_mos_bench.py` 仍 -1.0（未改）→ 出的 aggregate.csv 是 `-1` 的
- [ ] `plot_mos_comparison.py:read_aggregate` 加 +1.0 → plot 用 raw scale
- [ ] `plot_mos_comparison.py:read_b1_per_domain` 不 +1.0（B1 from al_segment_bins
  is trainer floor=0 ≈ raw SGLang already）
- [ ] **Trap**: 如果 codex 跑 `finalize_mos_bench.sh` 完，B2 bench 完成后
  aggregate.csv 也会 `-1`'d；plot 时加 +1.0 → comparison 表 B2 数字也回到
  raw scale → 跟 MoS-Oracle 同 scale → 对比 valid

run on cluster 后 inspect output files + 数字 reasonable 性 sanity-check
(b2_mix overall mean AL 应 ~2.5-3.5 if MoS expectation holds).

## Coverage Gap 2: `static_refs.csv` 跟 `frozen_eval_trajectory.csv` convention 不一致

第一轮 m3 指出:
- `aggregate_static_refs.py:32` 写 raw SGLang `mean(accept_lens)`，无 `-1`
- `aggregate_mos_bench.py:73` 减 1
- `frozen_eval_trajectory.py` 默认 `--subtract-bonus 1.0` 减 1
- `ingest_event_log.py:57` 写 raw `mean(als)`，无 `-1` → `frozen_eval_trajectory_*.csv`
  实际是 raw

需要 verify:
- [ ] 哪些 downstream caller 比较了 `static_refs.csv` (raw) 和 `frozen_eval_trajectory.csv`
  (raw) 的数字？— 这两个都是 raw 同 scale 没问题
- [ ] **但**：`frozen_eval_trajectory.py` 画图时 default subtract 了 1.0；
  那么 figure y-axis 跟 Outline §4.4/§4.5/§5.3 表（已 +1.0）一致吗？或者
  figure axes 跟表偏 1.0？
- [ ] 取 1 个具体 figure (e.g. `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png`)，
  把 y-axis 范围跟 Outline §4.4 表的范围 (peak math 3.22, code 2.55, ...) 比
- [ ] 如果 figure 跟表不一致，标记 BLOCKER (需重画)

## Coverage Gap 3: Llama 4round 5/10 重 ingest 的 csv 用哪个 convention

5/10 跑 `tools/ingest_event_log.py --run-prefix phase7_llama_4round_seed42` 重新
生成 `frozen_eval_trajectory_phase7_llama_4round.csv` (1200 rows, 完整 120 ckpts)。

需要 verify:
- [ ] CSV 里的 AL_mean 是 raw 还是 `-1`?  
  `ingest_event_log.py:57` 写 `mean(als)`，应 raw。Cluster cross-check:
  随机抽 1 个 (iter, eval_domain) row 跟原始 bench JSON 对比 raw `accept_length`
- [ ] 如果是 raw → Outline §5.3 已 +1.0 是对的
- [ ] 如果 csv 已经 `-1`'d (assumption broken)，需重 fix

## Coverage Gap 4: 还有没有其他 file/位置在做 `-1.0` 而我们没发现

第一轮发现了 3 个 -1 source：
- `aggregate_mos_bench.py:73`
- `frozen_eval_trajectory.py` (`--subtract-bonus` default 1.0)
- 其他 references in `plot_AL_vs_requests.py:391-392` (axhline at y=1.0 hardcoded)

需要 verify（codex 用 grep）:
- [ ] `grep -rn "subtract.bonus\|- 1\.0\|+ 1\.0\|accept_length.*-\|al_mean.*-\|simulated_acc_len.*+\|axhline.*1\.0\|baseline.*1\.0\|floor=1" experiments/ analysis/ tools/ benchmarks/`
- [ ] 对每个 hit 判断是 over-correction 还是 legit usage
- [ ] 任何 "+1" 添加的地方也要查（可能修补别处的 -1）
- [ ] specifically：`forgetting_metrics.py` / `forgetting_metrics_4round.py` /
  `compare_replay_3way.py` / `plot_phase8_replay_trajectory.py` 等过去 Phase 8
  脚本是否引用过 SGLang AL

## Coverage Gap 5: 已修正的 Outline 数字是否还有遗漏

第一轮修了 4 个表：
- §6.2 MoS-Oracle 主表
- §4.4 codetwice frozen-eval matrix
- §4.5 4round frozen-eval R1-R4 表
- §5.3 Llama frozen-eval R1-R4 表

需要 verify Outline / README 是否还有遗漏：
- [ ] §1.2 Contributions 表是否引用 frozen-eval 数字？(应纯 live-AL)
- [ ] §3 / §4.1 Offline matrix 是否用 SGLang bench? (应在 draft-demo2)
- [ ] §4.6 Fig 15 isolation drop 是否用 SGLang AL? (应纯 live-AL 同 §4.2 R2)
- [ ] §5.4 Llama 2.5× 是否纯 live-AL?
- [ ] §6 任何 prose 是否还引用旧 1.83 / 1.27 / 1.29 (math 3.04 / code 1.71 / etc.) 数字
- [ ] §8 Findings Summary 是否提到 frozen-eval 具体数字
- [ ] README §12.4 Headline numbers 是否还有 frozen-eval 的旧值
- [ ] Figure 标题 / annotations 是否还用旧 scale

specifically grep Outline + README for hardcoded values 1.547 / 2.217 / 1.825
/ 1.71 / 1.29 / 1.27 / 1.81 / 1.83 等可能未更新的旧 frozen-eval 数字。

---

## Cluster Sanity Check Commands (强制执行)

```bash
# Gap 2 - verify static_refs vs frozen_eval csv convention same draft
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && conda run -n specforge python -c "
import csv, json
# Inspect first 3 rows of each
for f in [\"experiments/Aurora-demo1/results/static_refs/static_refs.csv\",
          \"experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_codetwice.csv\"]:
    print(f, \"head:\")
    for r in list(csv.DictReader(open(f)))[:3]:
        print(\" \", {k:v for k,v in r.items() if k in [\"model\", \"run_tag\", \"iter\", \"eval\", \"AL_mean\", \"mean_AL\"]})
"'

# Gap 3 - Llama 4round csv convention
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && conda run -n specforge python -c "
import csv
rows = list(csv.DictReader(open(\"experiments/Aurora-demo1/results/frozen_eval_trajectory_phase7_llama_4round.csv\")))
# Random sample: math eval at iter_30001
match = [r for r in rows if r[\"eval\"]==\"math\" and int(r[\"iter\"])==30001]
for r in match[:2]:
    print(f\"iter {r[\"iter\"]} math {r[\"rep\"]}: AL_mean={r[\"AL_mean\"]}\")
"'
# Then verify raw JSON for same cell at iter_30001 eval-math
ssh gpupcy2 'ls /data/home/chuyi2024/rw/speculative-decoding/SpecForge/experiments/Aurora-demo1/results/phase7_llama_4round_seed42/iter_0030001__eval-math__rep1/*.jsonl'
# Read raw accept_length from that JSON, compare to csv AL_mean

# Gap 4 - grep all potential -1 sources
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && grep -rn "subtract.bonus\|accept_length.*-.*1\|al0 = .*- 1\|mean_AL.*-.*1\|axhline.*1\.0" experiments/Aurora-demo1/ analysis/ tools/ benchmarks/ | head -30'

# Gap 5 - check old numbers still in Outline / README
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && grep -nE "1\.547|2\.217|1\.825|1\.711|1\.288|1\.273|1\.814" experiments/Aurora-demo1/Outline.md experiments/Aurora-demo1/README.md | head'
```

---

## 输出格式 (`REVIEW_REPORT_MOS_V2.md`)

```markdown
# MoS Pipeline 二次 Audit Report (V2)

## Verdict
（一句话：还有 X 个 BLOCKER / Y 个 MAJOR 没在第一轮修，详见下）

## BLOCKER (must fix before paper submission)
1. **Where**: file:line / Outline §X
   **Issue**: 具体
   **Evidence**: cluster 实测 + 引用第一轮报告
   **Fix**: 推荐方案

## MAJOR
...

## MINOR
...

## CLEAR (已 verify 没问题，跟第一轮一致)
...

## Cluster Sanity Check Results
（贴每个命令的输出）
```

## 工作约束

- 不改任何 source 文件，只读 + 写 `REVIEW_REPORT_MOS_V2.md`
- 用 cluster ssh `gpupcy2`, repo `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`,
  branch `claude/phase8-replay-mitigation`, HEAD `4da4f17` 或更新
- 引 commit hash，empirical 数字优先于推理
- 不重做第一轮 audit 已 cover 的部分（数据 overlap / 路由 / 训练数据路径 /
  customjsonl loading / config 一致性 / prompt OOD / SGLang spec params）—
  那些已 clear，详 `REVIEW_REPORT_MOS.md` N1-N7

## Time budget

~1-1.5h（这是 second-pass，scope 比第一轮小）。
