# MoS Pipeline 三审 Audit — V2 修复验证 (Codex)

## Context

第二轮 audit（`REVIEW_REPORT_MOS_V2.md`）发现 **3 BLOCKER + 4 MAJOR + 3 MINOR**。
本仓库已在 commits **`4632274`** 和 **`5598c44`** 中完成修复。Cluster (`gpupcy2`)
已 sync 到 `5598c44`。

第三轮 audit 的目标：**逐项验证 V2 findings 是否真的修好了**，不重复 V2 已 clear
的部分。

最终交付：`REVIEW_REPORT_MOS_V3.md`（仓库根），按
**RESOLVED / STILL_BROKEN / REGRESSION / NEW_ISSUE** 分类。

---

## V2 Findings 清单（逐条验证）

### BLOCKER 1 (V2): Frozen-eval PNG/CSV 仍 `-1` scale

**Fix claim** (commit 5598c44): 4 个 figure + 4 个 csv 用 `--subtract-bonus 0.0`
显式重生成。

**验证步骤**：

```bash
# 这 4 个 CSV 应是 raw scale（无 -1）
for f in figures/phase6_codetwice_seed42/frozen_eval_trajectory.csv \
         figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv \
         figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.csv \
         figures/phase7_llama_4round_seed42/frozen_eval_trajectory.csv ; do
    echo "=== $f ==="
    head -3 "$f"
    echo "--- math eval at iter ~501 ---"
    awk -F, '$0 ~ /,math,/ && $1 ~ /^50[0-9]$/ {print}' "$f" | head -3
done
```

**期望**：
- `phase6_codetwice/frozen_eval_trajectory.csv` iter=501 code 域 `AL_mean` ≈ **1.4793** (raw)
  - V2 audit 时是 0.4793 (减了 1)
- `phase6_4round` math 域 peak `AL_mean` ≈ **3.2** range (raw)
- `phase7_llama_codetwice` math peak ≈ **2.x** range
- `phase7_llama_4round` 值应跟 Outline §5.3 一致 (after +1.0)

**还要 grep**：
```bash
grep -l "subtract.*1\.0\|--subtract-bonus 1" \
  experiments/Aurora-demo1/figures/*/frozen_eval_trajectory.png.cmd 2>/dev/null
# 应该 EMPTY (没 .cmd 文件) 或者全是 0.0
```

### BLOCKER 2 (V2): Outline §5.2 Llama codetwice frozen-eval 表

**Fix claim**: Outline §5.2 表所有数值 +1.0。

**验证**：
```bash
grep -A30 "## 5.2" experiments/Aurora-demo1/Outline.md | head -45
```
找 Llama codetwice frozen-eval 表，cells 应是 raw scale (peak ~2.x 而不是 ~1.x)。

具体期望（前任 audit 提到的几个 cell）：
- math eval iter=501 应 ≈ 1.66 (前是 0.66)
- 任何 cell < 1.0 → STILL_BROKEN
- 表 caption 应说明 raw SGLang scale

### BLOCKER 3 (V2): §8 Findings Summary 旧值未更新

**Fix claim**: `1.547 → 2.547`, `1.480 → 2.480` 在 Outline 行 990-1002 区间。

**验证**：
```bash
grep -n "1\.547\|1\.480\|2\.547\|2\.480" experiments/Aurora-demo1/Outline.md
```

期望：1.547 / 1.480 已不存在；2.547 / 2.480 应在 §8。

**还要 sweep 其他可能遗漏的旧 frozen-eval 数字**：
```bash
grep -nE "\b(1\.547|1\.480|1\.825|1\.711|1\.288|1\.273|1\.814|1\.827)\b" \
  experiments/Aurora-demo1/Outline.md experiments/Aurora-demo1/README.md
```
任何 hit 都是 STILL_BROKEN（数字应已 +1.0）。

### MAJOR 1 (V2): README §0 status row MoS-Oracle 仍旧 -0.55

**Fix claim**: 已改成 `+0.45 outperform`, OVERALL = 2.83。

**验证**：
```bash
grep -A2 -B2 "MoS-Oracle\|MoS Oracle" experiments/Aurora-demo1/README.md
```
应：`+0.45 win` (no `-0.55 underperform`)、`OVERALL 2.83` 或类似。

### MAJOR 2 (V2): Cluster 落后于 local

**Fix claim**: Cluster 已 hard reset 到 origin 最新 (5598c44)。

**验证**：
```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git log -1 --format=%H && git status'
```
应：HEAD = `5598c44` 或更新；working tree clean。

### MAJOR 3 (V2): `forgetting_metrics*.py` + `frozen_eval_trajectory.py` defaults

**Fix claim**: 3 个 script 的 `--subtract-bonus` default 从 `1.0` 改成 `0.0`。

**验证**：
```bash
grep -nE "default.*subtract.bonus|subtract.bonus.*default" \
  experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py \
  experiments/Aurora-demo1/analysis/forgetting_metrics.py \
  experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py
```
3 个 hit 都应 `default=0.0`。

**Trap check**: `aggregate_mos_bench.py` 仍 `-1`（用于 finalize chain 自动 rerun
时的 deterministic re-aggregation；display-layer 由 `plot_mos_comparison.py` +1）。
确认 `aggregate_mos_bench.py:73` 仍是 `-1.0` 是 acceptable，因为
`plot_mos_comparison.py:read_aggregate` 加 `+1.0` 还原。

```bash
grep -n "subtract_bonus\|al - 1\.0\|al + 1\.0" \
  experiments/Aurora-demo1/tools/aggregate_mos_bench.py \
  experiments/Aurora-demo1/analysis/plot_mos_comparison.py
```
期望：aggregate 减 1.0；plot 加 1.0。两端 cancel → comparison 表 raw scale。

### MAJOR 4 (V2): Convention 文档过时

**Fix claim**: README §7 + Outline §1.4 + Appendix A header 改成 post-incident
table，明确说明 SGLang `accept_length` = trainer `simulated_acc_len`，**不需要**
减 1.0；过去的 `-1.0` 是 over-correction。

**验证**：
```bash
grep -n "post-incident\|over-correction\|2026-05-11\|+1\.0" \
  experiments/Aurora-demo1/Outline.md \
  experiments/Aurora-demo1/README.md | head -20
```
应有 cross-reference 解释 bonus token 不需要扣，empirical 3.042 ≈ 3.075 cross-check。

### MINOR 1 (V2): Fig 37 缺 Appendix A index

**Fix claim**: 已加 entry。

**验证**：
```bash
grep -n "Fig 37\|Figure 37\|figure 37" experiments/Aurora-demo1/Outline.md
```
应至少 2 hit (正文 + Appendix A)。

### MINOR 2 (V2): REVIEW_PROMPT_MOS.md static_refs path bug

**Fix claim**: 改成 `static_refs/static_refs.csv`。

**验证**：
```bash
grep -n "static_refs" REVIEW_PROMPT_MOS.md
```
应 `static_refs/static_refs.csv` (中间一层 dir)。

### MINOR 3 (V2): Llama 4round CSV lineage mixed

**Status**: V2 标记 won't-fix (1120 rows `.bak` + 80 rows current)，已 documented。

**验证**: 不需 verify（accepted as-is）。

---

## Coverage Gap (V3 新增)

### Gap A: 第三方 Outline cell 是否还有 stale 旧值

V2 修了 §5.2 / §8，但 §4.4 / §4.5 / §5.3 / §6.2 早在 V1/V2 之前已 +1.0。
V3 必须 verify **每一个引用 SGLang frozen-eval AL 的 table 数字都跟最新 CSV 一致**。

具体 cross-check：
```bash
# Outline §4.4 codetwice frozen matrix → CSV phase6_codetwice
# Outline §4.5 4round R1-R4 → CSV phase6_4round_codereuse
# Outline §5.2 Llama codetwice → CSV phase7_llama_codetwice
# Outline §5.3 Llama 4round → CSV phase7_llama_4round
```

对每个表抽 ≥3 个 cell 跟 CSV row 对比。任何不对就是 STILL_BROKEN。

### Gap B: 94641 b2_mix bench 完成后 finalize chain 是否会正确产出

```bash
ssh gpupcy2 'squeue -u chuyi2024 -h -o "%i %T %j %M"'
# 应有 94641 RUNNING b2_mix 和 94781 PENDING mos_finalize
# 后者 dependency 应是 afterany:94640:94641 (V2 已 confirm; V3 仅 sanity check)
```

并 grep `finalize_mos_bench.sh` 确认 `plot_mos_comparison.py` 调用没改坏。

### Gap C: V2 audit 时不在 sub agent 的最新 commit log

```bash
git log --oneline 8ec1074..5598c44
```
列出 V2 之后的所有 commit；每个 commit 简述。
如果有 commit 不在 V2 fix scope 内（意外引入新东西）→ NEW_ISSUE。

---

## Cluster Sanity Check Commands

```bash
# 1. Cluster HEAD
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && git log -1 --format="%H %ci %s"'

# 2. Verify regenerated frozen-eval CSV scale (BLOCKER 1)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && for f in \
    experiments/Aurora-demo1/figures/phase6_codetwice_seed42/frozen_eval_trajectory.csv \
    experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv \
    experiments/Aurora-demo1/figures/phase7_llama_codetwice_seed42/frozen_eval_trajectory.csv \
    experiments/Aurora-demo1/figures/phase7_llama_4round_seed42/frozen_eval_trajectory.csv ; do \
        echo "=== $f ==="; head -3 "$f"; \
        echo "--- math iter ~501 ---"; awk -F, "/,math,/ && \$0 ~ /,50[0-9],/" "$f" | head -2 ; \
    done'

# 3. b2_mix + finalize chain (Gap B)
ssh gpupcy2 'squeue -u chuyi2024'
ssh gpupcy2 'sacct -u chuyi2024 -S 2026-05-10 -X -o JobID,JobName,State,Elapsed,End'

# 4. forgetting_metrics defaults (MAJOR 3)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "default.*subtract.bonus|subtract.bonus.*default" \
        experiments/Aurora-demo1/analysis/*.py | head'

# 5. Outline §5.2 cells (BLOCKER 2)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    awk "/## 5\\.2/,/## 5\\.3/" experiments/Aurora-demo1/Outline.md | head -60'

# 6. Stale numbers sweep (BLOCKER 3 + Gap A)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "\\b(1\\.547|1\\.480|1\\.825|1\\.711|1\\.288|1\\.273|1\\.814|1\\.827)\\b" \
        experiments/Aurora-demo1/Outline.md \
        experiments/Aurora-demo1/README.md'

# 7. README §0 status row MoS-Oracle (MAJOR 1)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -B1 -A3 "MoS-Oracle\\|MoS Oracle" experiments/Aurora-demo1/README.md | head'

# 8. Convention doc cross-ref (MAJOR 4)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -n "post-incident\\|over-correction\\|3\\.042\\|3\\.075" \
        experiments/Aurora-demo1/Outline.md \
        experiments/Aurora-demo1/README.md | head'

# 9. Commit log V2→V3 (Gap C)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    git log 8ec1074..HEAD --oneline'
```

---

## 输出格式 (`REVIEW_REPORT_MOS_V3.md`)

```markdown
# MoS Pipeline 三审 Audit Report (V3)

Auditor: Codex third-pass reviewer
Audit date: 2026-05-11
Cluster HEAD: <hash>
Scope: verify V2 findings resolution at commits 4632274 + 5598c44

## Verdict
（一句话：V2 的 X/3 BLOCKER + Y/4 MAJOR resolved; Z new issue 发现/未发现）

## RESOLVED (V2 finding 已修)
- **V2-BLOCKER-1** (frozen_eval CSV/PNG raw scale): RESOLVED — evidence: iter=501 code AL_mean = 1.4793 (was 0.4793 -1 applied)
- ...

## STILL_BROKEN (V2 finding 没修好 / 修得不对)
- 任何 V2 finding 还存在 → 这里详述 evidence + 提议 fix

## REGRESSION (V2 之后 4632274/5598c44 改了什么意外的东西)
- ...

## NEW_ISSUE (V3 新发现的问题，V2 没 cover)
- ...

## Cluster Sanity Check Results
（贴每个命令的输出）
```

---

## 工作约束

- 不改任何 source 文件，只读 + 写 `REVIEW_REPORT_MOS_V3.md`
- 用 cluster ssh `gpupcy2`, repo `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`,
  branch `claude/phase8-replay-mitigation`, HEAD 应是 `5598c44` 或更新
- 引 commit hash + line number；empirical 数字优先于推理
- **不重复**第一轮第二轮已 cover 的部分（数据 overlap / 路由 / 训练数据路径 /
  customjsonl loading / config 一致性 / prompt OOD / SGLang spec params / static_refs
  convention etc.）— 那些已 clear，详 `REVIEW_REPORT_MOS.md` + `REVIEW_REPORT_MOS_V2.md`
- 只 focus on：
  - V2 各 finding 是否真的修好（最重要）
  - V2 修复时是否引入 regression
  - V2 没 cover 的新角度

## Time budget

~45 min（第三轮，scope 比第二轮还小，主要是 verification 不是 discovery）。
