# Codex Review — AL convention cleanup commit `c3f1888`

## Context

经过 3 轮 audit (V1/V2/V3 reports，已删) 后，决定在 commit
**`c3f1888`** 把原本两端 cancel 的 `-1.0 / +1.0` AL convention 彻底去掉，
让整个 pipeline **raw → raw 单向**。

### 实测前提（已确立）

| Source | Value |
|---|---:|
| Live trainer `simulated_acc_len` (phase6_codetwice math seg0 last 50% bins) | **3.042** |
| 同 draft frozen SGLang raw `accept_length` (math iter_17501) | **3.075** |

两者在本仓库 essentially equal（diff 0.033，~1.1%）。结论：raw SGLang AL ≈
trainer simulated_acc_len，**任何 `±1.0` 转换都是噪声放大**。

### 这次 cleanup 做了什么

1. **Pipeline 单向化**：
   - `aggregate_mos_bench.py`：drop `mean(accept_lens) - 1.0` → 写 raw
   - `plot_mos_comparison.py:read_aggregate`：drop `+1.0` → 直接 passthrough
   - `frozen_eval_trajectory.py` / `forgetting_metrics{,_4round}.py`：default
     `--subtract-bonus=0.0`（V2 已改，V4 简化 help text，去掉 audit 引用）

2. **Outline / README 清理**：
   - Outline §1.4：删 "REVIEW_REPORT_MOS.md / _V2.md" reference
   - Outline §4.4 / §4.5 / §5.2 / §5.3 / §6.2 / §8 / Appendix A / Appendix B：
     删 "已修正 +1.0"、"详 §6.2 convention 说明" 等措辞，统一为
     "raw SGLang accept_length（详 §1.4 / Appendix B）"
   - Outline Appendix B：从旧 floor=0/1 dual convention 表，改写为
     "本仓库实测两者已同 scale，统一 raw"
   - README §0：MoS-Oracle row 删 audit references
   - README §7 AL Convention：从 post-incident dual-table 改为 single clean
     table（所有 source → raw scale）

3. **删除历史审计文件**：
   ```
   REVIEW_PROMPT.md (旧)
   REVIEW_PROMPT_AL_CONVENTION.md
   REVIEW_PROMPT_MOS.md
   REVIEW_PROMPT_MOS_V3.md
   REVIEW_REPORT_MOS.md
   REVIEW_REPORT_MOS_V2.md
   REVIEW_REPORT_MOS_V3.md
   AL_CONVENTION_AUDIT.md
   ```

4. **Cluster 重生成**（commit 不变，但确认 raw → raw 行为正确）：
   - 跑了 `aggregate_mos_bench.py --variant mos_oracle` 写 raw aggregate.csv
   - 跑了 `plot_mos_comparison.py` 输出 raw scale comparison_summary.csv +
     comparison_3way.png
   - 数字与 cleanup 前完全相同（OVERALL 2.83, +0.45）→ cancel 是真 cancel，
     此次 cleanup 数学上等价

5. **澄清误判**：上轮 audit 报告里"mixed-lineage CSV"是错误描述。实际
   `frozen_eval_trajectory_phase7_llama_4round.csv` 1201 行（header + 1200
   data）= 120 ckpt × 5 eval × 2 rep，全部 coherent。cluster 上的
   `.bak.1778213123/` 是 5/8 job 93894 失败后的 archived dir，CSV 不引用它。

## 你的任务

作为 codex 独立第四方审查者，**verify commit `c3f1888` 的 cleanup 没引入
regression，pipeline 现在确实是 raw → raw 单向**。

最终交付：`REVIEW_REPORT.md`（仓库根），按 **CLEAN / STILL_DIRTY / REGRESSION /
NEW_ISSUE** 分类。

---

## 验证清单

### A. 代码确实只写/读 raw

```bash
# aggregate_mos_bench.py 不再 -1
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "subtract|al0|\\- 1\\.0|\\+ 1\\.0" \
        experiments/Aurora-demo1/tools/aggregate_mos_bench.py'

# plot_mos_comparison.py 不再 +1
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "\\+ 1\\.0|al \\+ |restore raw" \
        experiments/Aurora-demo1/analysis/plot_mos_comparison.py'

# frozen_eval_trajectory.py / forgetting_metrics*.py default 0.0
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "default.*subtract.bonus|subtract.bonus.*default" \
        experiments/Aurora-demo1/analysis/*.py'
```

期望：
- `aggregate_mos_bench.py` 只剩 raw `mean(accept_lens)` 一行，docstring/comment
  不再提 `-1.0` / floor 转换
- `plot_mos_comparison.py:read_aggregate` 不加 `+1.0`，docstring 简洁
- 3 个 script default 都 `0.0`

### B. cluster 上 aggregate.csv 是 raw scale

```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    cat experiments/Aurora-demo1/results/mos_bench_mos_oracle/aggregate.csv | head -5'
```

期望：mean_AL 列值在 raw scale (math ~4.04, code ~2.71, cs ~2.81, fin ~2.29,
chat ~2.27)，而不是 ~3.04 / ~1.71 / ~1.81 等 -1 scale。

### C. comparison_summary.csv + Outline §6.2 + README §0 三处数字一致

```bash
# CSV
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    cat experiments/Aurora-demo1/figures/mos_bench/comparison_summary.csv'

# Outline §6.2
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    sed -n "725,750p" experiments/Aurora-demo1/Outline.md'

# README §0 status row
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -B1 -A2 "MoS-Oracle" experiments/Aurora-demo1/README.md | head'
```

三处都应有 math=4.04 / code=2.71 / cs=2.81 / fin=2.29 / chat=2.27 / OVERALL=2.83 /
gap=+0.45。任何不一致 → STILL_DIRTY 或 REGRESSION。

### D. Outline / README 没有 audit reference / +1.0 修正 残留

```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -nE "REVIEW_REPORT|REVIEW_PROMPT|已修正 \\+1\\.0|--subtract-bonus 1\\.0|over-correction" \
        experiments/Aurora-demo1/Outline.md \
        experiments/Aurora-demo1/README.md'
```

期望：empty（无匹配）。

### E. Convention 解释一致性

Outline §1.4 / Outline Appendix B / README §7 三处都应说同一件事：
"raw SGLang ≈ trainer simulated_acc_len，本文统一 raw scale，
不做任何 floor 转换"。

跨三处读，如果有任何一处仍说 "SGLang floor=1 → trainer floor=0" 这种历史
convention 而没标注为 deprecated → STILL_DIRTY。

### F. 历史审计文件确实删了

```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    ls REVIEW_*.md AL_CONVENTION_AUDIT.md 2>&1 | head'
```

期望：8 个文件都 "No such file or directory"。

### G. 删除文件没在别处留 dangling reference

```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    grep -rnE "REVIEW_REPORT_MOS|REVIEW_PROMPT_MOS|REVIEW_PROMPT_AL|AL_CONVENTION_AUDIT" \
        experiments/ analysis/ tools/ benchmarks/ --include="*.md" \
        --include="*.py" --include="*.sh" 2>&1 | grep -v "^Binary" | head'
```

期望：empty（PLAN_MoS.md 里若仍有 "REVIEW_PROMPT.md 第二轮 audit" 是历史文档
不影响 runtime，可标 MINOR）。

### H. finalize_mos_bench.sh 仍能正确处理 94641 b2_mix 完成后的 chain

```bash
ssh gpupcy2 'squeue -u chuyi2024 -h -o "%i %T %j %M %L"'
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    cat experiments/Aurora-demo1/finalize_mos_bench.sh | tail -30'
```

期望：
- 94641 b2_mix RUNNING（or COMPLETED if you read late）
- 94781 mos_finalize PENDING with `Dependency` reason
- finalize 脚本仍 call `aggregate_mos_bench.py` + `plot_mos_comparison.py`
  no env override needed → 两端都 raw → 输出 raw

trap check：如果 finalize chain 已经 fired（94641 done），verify
`comparison_summary.csv` 里 B2 列填好且也是 raw scale (~2.x range, not ~1.x)。

### I. 其他 paper 数字未受影响

cleanup 影响的是 MoS pipeline + frozen-eval display layer。其他实验（live-AL §4.2、
codetwice/4round live drops、Fig 15 isolation comparison、Fig 36 engineering
ablation、§7.1 per-layer Frobenius、§7.2 throughput cost）**不应**受影响。

抽 3 个 cell cross-check：
```bash
# §4.4 codetwice frozen-eval seg 2 code (Outline says 2.547)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    awk -F, "/,code,/ && \$1 ~ /^85[0-9][0-9]$/" \
        experiments/Aurora-demo1/figures/phase6_codetwice_seed42/frozen_eval_trajectory.csv | head -3'

# §4.5 4round seg 5 round2/math start (Outline §4.5 anchor table says ~3.65)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    awk -F, "/,math,/ && \$2==\"5\"" \
        experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv | head -3'

# §5.3 Llama 4round R1 code seg end (Outline says 2.71)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    awk -F, "/,code,/ && \$1 ~ /^55[0-9][0-9]$/ && \$2==\"1\"" \
        experiments/Aurora-demo1/figures/phase7_llama_4round_seed42/frozen_eval_trajectory.csv | head'
```

期望：CSV 值与 Outline 引用值一致（rounded 2 dp）。

---

## Cluster Sanity Check

```bash
# Cluster HEAD should be c3f1888 (cleanup) or later
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    git log --oneline -5'

# Working tree clean
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && \
    git status --short | head'

# b2_mix + finalize chain
ssh gpupcy2 'squeue -u chuyi2024'
```

---

## 输出格式 (`REVIEW_REPORT.md`)

```markdown
# Codex Review — c3f1888 cleanup verification

Auditor: Codex independent reviewer
Audit date: 2026-05-11/12
Cluster HEAD: <hash>
Scope: commit c3f1888 cleanup (removal of ±1.0 dance + audit file deletion)

## Verdict
（一句话：cleanup 完成度 X/9 check 通过；发现 Y 个 STILL_DIRTY / Z 个 REGRESSION /
W 个 NEW_ISSUE）

## CLEAN (cleanup 验证通过的 check)
- **Check A** (script no ±1)：PASS — evidence ...
- ...

## STILL_DIRTY (cleanup 没做干净)
- ...

## REGRESSION (cleanup 引入新问题)
- ...

## NEW_ISSUE (V3 没 cover 的新发现)
- ...

## Cluster Sanity Check Results
（贴每个命令输出）
```

---

## 工作约束

- 不改任何 source file，只读 + 写 `REVIEW_REPORT.md`
- cluster ssh `gpupcy2`, repo `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`,
  branch `claude/phase8-replay-mitigation`, HEAD = `c3f1888` 或更新
- 引 commit hash + line number；empirical 数字优先于推理
- **scope = commit c3f1888 cleanup verification only**。不重新跑 V1/V2/V3
  已 close 的 finding（数据 overlap / 训练数据路径 / customjsonl loading /
  config 一致性 / prompt OOD / SGLang spec params / static_refs convention 等）
- 重点：
  - cleanup 数学上是否 equivalent (raw=raw_pre)
  - cleanup 是否在某些地方漏改（残留 -1 / +1）
  - 删文件是否漏 dangling reference
  - finalize chain 自动跑完 b2 后是否仍 OK

## Time budget

~30-45 min（focused verification）
