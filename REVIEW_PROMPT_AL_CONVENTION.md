# Codex Audit: AL Convention Bug — `−1.0` Bonus-Token Over-Subtraction

## 你的任务

你是一名 senior code auditor，专门追踪一个跨多个 script + 多个 Outline 表格
出现的 systematic measurement bug。本次审计目标：**找出所有受 SGLang
`accept_length` 与 trainer `simulated_acc_len` convention 不一致影响的代码
路径、CSV、figure、Outline / README 数字**，给一份按严重度分类的清单 +
推荐修复方案。

最终交付：`AL_CONVENTION_AUDIT.md`（仓库根），含 BLOCKER / MAJOR / MINOR /
CLEAR sections，每条配 file:line + 实测数据证据。

---

## Bug 背景（必读，empirical 已 verified）

### 已知事实

1. **Aurora 在线 trainer 的 `simulated_acc_len`** 定义在
   `vendor/aurora/aurora/training/eagle3_trainer.py:305-309`：

   ```python
   cumulative = 1.0
   simulated_acc_len = 0.0
   for i in range(avg_acces.shape[0]):
       cumulative *= avg_acces[i].item()
       simulated_acc_len += cumulative
   ```

   理论上 range = [0, K]（K = ttt_length = 5），**floor=0，不含 bonus token**。
   写到 `acc_len_per_step.tsv` → 被 `al_segment_bins.py` 聚合成
   `al_segment_bins.csv` → 被 §4.2 / §4.5 / §7.3 等表用。

2. **SGLang `accept_length`** 定义在
   `benchmarks/benchmarker/utils.py:71-74`：

   ```python
   accept_length = num_output_tokens / num_verify_tokens
   ```

   理论上 = avg tokens per verify call ∈ [1, K+1]，**floor=1，含 bonus
   token**。bench_eagle3.py 把这个写到 `<name>_results_<ts>.jsonl`。

3. **理论上**：`SGLang_AL ≈ trainer_simulated_acc_len + 1`。所以下游 script
   做 `−1.0` 把 SGLang 减到 trainer scale 是"正确"的。

### 但实测发现理论不成立

直接对照 **同一个 draft** 在 phase6_codetwice 上的两次测量（cluster verify
2026-05-11）：

| 测量方式 | 数值 | 来源 |
|---|---:|---|
| Live trainer `simulated_acc_len` math 段 steady-state (pct_1 bins 50-99 of seg 0) | **3.042** | `phase6_codetwice_seed42/al_segment_bins.csv` |
| 同 draft，frozen SGLang bench raw `accept_length` (iter_17501 math eval rep1) | **3.075** | `phase6_codetwice_seed42/iter_0017501__eval-math__rep1/*_results_*.jsonl` |

→ 两者 essentially equal (diff 0.033)，**没有 +1 关系**。

→ 在本项目的 SGLang fork 里，raw `accept_length` 已经跟 trainer
`simulated_acc_len` 同 scale。任何下游做 `−1.0` 都是 **over-correction ~1.0**。

### 已发现的 over-subtraction 源头（部分）

1. `experiments/Aurora-demo1/tools/aggregate_mos_bench.py:73`  
   → `al0 = mean(accept_lens) - 1.0`  
   → 影响 §6.2 MoS-Oracle 表 + comparison_3way.png
2. `experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py` default
   `--subtract-bonus 1.0`  
   → 影响 §4.4 codetwice frozen-eval matrix、§4.5 4round frozen-eval、§5.3
   Llama frozen-eval 所有表

### 已修正策略（已应用）

- `analysis/plot_mos_comparison.py:read_aggregate` 加 `+1.0` 还原到 raw
  SGLang 同 scale
- Outline §6.2 / §4.4 / §5.3 frozen-eval 表手动 `+1.0` 更新每个 cell

### 仍需 codex 审计的部分

1. 是否还有其他 script 在某处偷偷 `-1.0` 或 `--subtract-bonus 1.0`？
2. 受影响的 CSV / 图 / readme 表格还有没有被遗漏？
3. 已经修正的地方有没有 incident 化（例如 plot 跟 outline 不一致）？
4. paper-wide 数字一致性：是否还有任何地方混用 raw vs `-1` 的两种 scale？

---

## 审计 Checklist

### Section A — 找出所有 `-1.0` / `--subtract-bonus` / 类似 offset

**Methodology**：

1. `grep -rn "subtract.bonus\|accept_length.*-.*1\|al0 = .*- 1\|AL.*- 1\.0\|simulated_acc_len.*+ 1" experiments/ analysis/ tools/ benchmarks/`
2. 对每个 hit 判断：
   - 是 over-subtraction (要标记 BLOCKER) 还是 legitimate use (CLEAR)
   - 输出去到哪里 (CSV / plot / printed log)
   - 这个输出被哪些 downstream 文件 (Outline / README / 其他 script) 引用

**预期输出**：表格列出每个 `-1.0` 出现位置 + 是否 affected。

### Section B — 找出所有 SGLang bench 数字最终落到 Outline / README 的链路

**Methodology**：

1. 列出所有 `bench_eagle3.py` 调用（找所有 `*.sh` sbatch 脚本）
2. 列出每个 bench output 走哪个 aggregator (`ingest_event_log.py` /
   `aggregate_mos_bench.py` / `frozen_eval_trajectory.py` /
   `aggregate_static_refs.py` 等)
3. 列出每个 aggregator 是否做 `-1.0`
4. 列出每个 aggregator 的输出 CSV 路径
5. grep Outline.md + README.md 看哪些段落引用这些 CSV 的数字

**预期输出**：从 raw JSON → Outline 表格的完整 lineage 图。每个表标注 "raw
SGLang scale" / "trainer floor=0 scale" / "其他"。

### Section C — Outline / README 中的所有 frozen-eval 表是否都被正确修正

已知应该 `+1.0` 的位置：
- §4.4 codetwice frozen-eval 5x6 matrix (`Outline.md` 附近 line 256-264) ✅ done
- §4.5 4round frozen-eval R1-R4 表 (line ~369-374) ✅ done
- §5.3 Llama frozen-eval R1-R4 表 (line ~577-583) ✅ done
- §6.2 MoS-Oracle 表 (line ~705-720) ✅ done

需要 verify:
- [ ] §4.4 / §4.5 / §5.3 中除主表外，**正文 prose 是否还在引用旧值**
  （例如 "peak 1.547" → 应该是 "peak 2.547"）
- [ ] §1.2 contributions table 是否引用 frozen-eval 数字
- [ ] §4.6 / §5.4 headline 是否纯 live-AL（应该是，但要 verify）
- [ ] §7.1 / §7.2 / §7.3 是否完全不用 SGLang bench 数字
- [ ] README §12 是否引用 frozen-eval
- [ ] `figures/*/frozen_eval_trajectory.png` 是哪个 scale 画的（如果 axis y
  range 错了也是 bug）

### Section D — Drops, ratios, differences 是否仍然有效

理论上 `drop = AL_after - AL_before` 两边同时 over-subtract 1.0，差不变。
所以：
- §4.4 code drop 0.149 (peak 1.547 → seg 5 1.398，2.547 → 2.398 同) — 不变 ✓
- §4.5 code R1→R2 increments +0.235 ... — 不变 ✓

需要 verify:
- [ ] 所有 "drop" / "diff" / "delta" / "ratio" 计算的 numerator/denominator
  都是 same-scale。**特别注意**：ratio = drop / R1_end，分子分母不同 scale
  会出 bug。§5.1 / §5.3 的 ratio 列 (Qwen/Llama drop ratios) 是否分子分母
  同 scale？

### Section E — frozen_eval_trajectory_*.csv 文件本身的状态

`tools/ingest_event_log.py:57` 写 `"AL_mean": round(mean(als), 4)`，
**不减**。所以 `frozen_eval_trajectory_phase6_*.csv` 的 AL_mean 是 raw
SGLang。  
但 `frozen_eval_trajectory.py` 在画图时默认 `--subtract-bonus 1.0`。

需要 verify:
- [ ] 所有 `frozen_eval_trajectory_*.csv` 在 disk 上的 AL_mean 数字到底是
  raw 还是 `-1`？随机抽 3 个 ckpt 跟原 bench JSON 对比。
- [ ] 所有 `figures/*/frozen_eval_trajectory.png` 是否用了 `-1` 模式？
  （看图 axis y 数值）

### Section F — aggregator 间一致性

REVIEW_REPORT_MOS.md `m3` 指出：

- `aggregate_static_refs.py:32` 写 raw `mean(accept_lens)`，**无 `-1`**
- `aggregate_mos_bench.py:73` 写 `mean - 1.0`，**有 `-1`**
- `frozen_eval_trajectory.py` 默认 `-1` (via `--subtract-bonus 1.0`)

需要 verify:
- [ ] 这 3 个 aggregator 在 docstring / column-name 是否清楚标注它们用哪种
  scale？
- [ ] 是否存在第 4 个 aggregator 我们没注意到？
- [ ] 如果有 callers 比较 static_refs.csv 和 frozen_eval_trajectory.csv 的
  数字，会不会因 scale 不一致而出错？

### Section G — Llama 4round 重新刷过的 trajectory (5/10 patched 8 ckpts)

5/10 跑了 `tools/ingest_event_log.py --run-prefix phase7_llama_4round_seed42`
重新生成 `frozen_eval_trajectory_phase7_llama_4round.csv`。

需要 verify:
- [ ] 新的 CSV 跟旧 (5/2 first wave 跑出的) 是否同 convention？
- [ ] §5.3 Llama frozen-eval 表 +1.0 修正后跟新 CSV 数值一致吗？

### Section H — 实测验证 (mandatory, cluster commands)

请在 cluster 实跑这些 sanity check，把结果贴进报告：

```bash
# 1. 直接看 raw JSON
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && conda run -n specforge python -c "
import json
samples = [
    \"experiments/Aurora-demo1/results/phase6_codetwice_seed42/iter_0017501__eval-math__rep1/phase6_codetwice_seed42__iter_0017501__math__rep1_results_20260502_054913.jsonl\",
    \"experiments/Aurora-demo1/results/mos_bench_mos_oracle/math__round1__rep1/mos_oracle__math__round1__rep1_results_20260510_144157.jsonl\",
]
for f in samples:
    d = json.load(open(f))
    for k, v in d.items():
        if isinstance(v, list):
            for entry in v:
                for m in entry.get(\"metrics\", []):
                    print(f.split(chr(47))[-1][:60], \"raw=\", m[\"accept_length\"])
"'

# 2. 各 aggregator 输出对照
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && head -5 \
    experiments/Aurora-demo1/results/static_refs.csv \
    experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_codetwice.csv \
    experiments/Aurora-demo1/results/mos_bench_mos_oracle/aggregate.csv'

# 3. 跟 al_segment_bins 比 (这是 trainer 真 floor=0 reference)
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && conda run -n specforge python -c "
import csv
rows = list(csv.DictReader(open(\"experiments/Aurora-demo1/results/phase6_codetwice_seed42/al_segment_bins.csv\")))
math_steady = [float(r[\"mean_AL\"]) for r in rows if r[\"bin_kind\"]==\"pct_1\" and int(r[\"seg_idx\"])==0 and int(r[\"bin_idx\"])>=50]
print(\"trainer math seg0 last 50% mean:\", sum(math_steady)/len(math_steady))
"'
```

---

## 输出格式

写到 `AL_CONVENTION_AUDIT.md`：

```markdown
# AL Convention Audit Report

## Verdict
（一句话：bug 已被多大范围地处理完？还有哪些 location 漏掉？）

## BLOCKER (paper 数字有错，必须 fix)
1. **Where**: file:line / Outline §X
   **Issue**: 具体
   **Evidence**: cluster 实测数字
   **Fix**: 一句话

## MAJOR (downstream impact 高，建议 fix)
...

## MINOR (presentation polish)
...

## CLEAR (已 verify 没问题)
...

## 完整 lineage 图 (Section B 输出)
| Aggregator script | Default `-1`? | Output CSV | Used in (Outline §X / README §Y) | Scale Convention |
|---|---|---|---|---|
| ... | ... | ... | ... | raw SGLang / trainer-floor0 / mixed |

## Cluster sanity check 实测结果
（Section H 命令的输出）
```

---

## 工作约束

- **不要改任何 source 文件**（只 read + write `AL_CONVENTION_AUDIT.md`）。
- 用 cluster ssh alias `gpupcy2`，repo
  `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`，branch
  `claude/phase8-replay-mitigation`，HEAD 应为 `4da4f17` 或更新。
- 用 commit hash 引用。
- 实测数据比文字推理优先。如果某个 location 你不能实测决定 raw vs `-1`，
  标记为 NEEDS-VERIFICATION 而不是猜。

## Time budget

~1.5-2h。结果直接交付到仓库根的 `AL_CONVENTION_AUDIT.md`。
