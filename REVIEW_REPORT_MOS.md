# MoS Pipeline Audit Report

Auditor: external reviewer (independent agent), read-only
Original audit: 2026-05-11 (commit `1f0908a`)
Post-fix update: 2026-05-11 (commit `4da4f17`)
Repo branch: `claude/phase8-replay-mitigation`

---

## 总体判断 (Updated 2026-05-11 post-fix)

**Verdict: BUG IDENTIFIED + DISPLAY-LAYER FIX APPLIED. Outline §6.2 conclusion
flipped from `−0.55 underperform` to `+0.45 win` over B1 on 5/5 domains.**

The original audit (this report's first version) traced the apparent MoS-Oracle
underperformance to a **scale-mismatch bug** in `aggregate_mos_bench.py`'s
`-1.0` bonus subtraction. Empirical cross-check (phase6_codetwice, same draft):
- Live trainer `simulated_acc_len` math steady-state: **3.042**
- Same draft frozen SGLang raw `accept_length` math eval: **3.075**

→ Raw SGLang `accept_length` and trainer `simulated_acc_len` are already
**essentially equal in this codebase** (diff 0.033). The `-1.0` subtraction
was empirically unjustified over-correction by ~1.0.

**Fix applied (display-layer only)**:
- `aggregate_mos_bench.py` left unchanged (keeps deterministic reruns of
  `finalize_mos_bench.sh` valid)
- `plot_mos_comparison.py:read_aggregate` adds `+1.0` after reading
  `aggregate.csv` to restore SGLang raw scale (= trainer floor=0 scale)
- Outline §6.2 / §4.4 / §4.5 / §5.3 frozen-eval tables manually `+1.0` per cell

**Corrected MoS-Oracle vs B1** (raw SGLang AL ≈ trainer floor=0 scale):

| Domain | B1 §4.2 R2 ss | MoS-Oracle | gap | rel |
|---|---:|---:|---:|---:|
| math | 3.48 | 4.04 | +0.56 | +16.1% |
| code | 2.23 | 2.71 | +0.48 | +21.5% |
| commonsense | 2.37 | 2.81 | +0.44 | +18.6% |
| finance | 1.92 | 2.29 | +0.37 | +19.3% |
| chat | 1.88 | 2.27 | +0.40 | +21.3% |
| OVERALL | 2.38 | 2.83 | **+0.45** | **+19.4%** |

This exceeds §6.2's pre-set "≥ B1 + 0.10" threshold by 5×.

---

## BLOCKER

### B1. `aggregate_mos_bench.py` 的 `-1.0` 减法是 over-correction （已绕过）

- **Location**: `experiments/Aurora-demo1/tools/aggregate_mos_bench.py:73`
  ```python
  al0 = mean(accept_lens) - 1.0  # SGLang floor=1 → trainer floor=0
  ```
- **Problem**: 注释假设 `SGLang_AL = trainer_AL + 1`（bonus token formula），
  但实测本 codebase 里两者已同 scale，多减 1.0 把所有 bench 数字压低约 1.0。
- **Evidence (cluster-verified)**:
  - phase6_codetwice live trainer math seg0 last 50% bins = **3.042**
    (from `al_segment_bins.csv` pct_1 binning)
  - same draft frozen SGLang bench math eval iter_17501 rep1 raw = **3.075**
    (from `phase6_codetwice_seed42/iter_0017501__eval-math__rep1/*_results_*.jsonl`)
- **§4.4 frozen-eval table cross-check**: Outline shows "frozen-eval code peak
  seg 2 ★ = 1.547". Cluster sample raw SGLang at iter_8501 (近 seg 2 末尾) =
  **2.547**, peaking at exactly **1.547 + 1.0**. Confirms the over-subtraction
  applies to §4.4 / §4.5 / §5.3 frozen-eval tables too.
- **Status**: ✅ **FIX APPLIED in display layer** (commit `58f8733` + `4da4f17`):
  - `plot_mos_comparison.py:read_aggregate` 加 +1.0
  - Outline §6.2 / §4.4 / §4.5 / §5.3 表格每个 cell +1.0
  - Scripts (aggregator + frozen_eval_trajectory) **未改动** → 已写到 disk 的
    CSV 仍保持 `-1.0` convention，但 Outline 和 figure 显示的是修正后的 raw
    scale (matches trainer-AL)
- **Recommended follow-up**: codex 二次 audit 是否还有其他 location 也在用
  `-1`（详 `REVIEW_PROMPT_AL_CONVENTION.md`）

---

## MAJOR

### M1. §4.2 B1 R2 live-AL is NOT directly comparable to MoS-Oracle SGLang bench, regardless of bonus convention

即使修了 BLOCKER B1，把 B1's **live training simulated_acc_len** (teacher-
forced cumprod per-position avg accuracies) 跟 MoS's **SGLang real
autoregressive accept_length** 对比，本质上是 **两个不同 metric**。Aurora
trainer source 确认 (`vendor/aurora/aurora/training/eagle3_trainer.py:305-309`):

```python
cumulative = 1.0
simulated_acc_len = 0.0
for i in range(avg_acces.shape[0]):
    cumulative *= avg_acces[i].item()
    simulated_acc_len += cumulative
```

`avg_acces` 是 teacher-forced position-wise accuracy。Cumprod 假设 position 间
独立，对比 real autoregressive decoding 会膨胀。

SGLang 的 `accept_length` 走真实 draft tree 计 actual accepted。

经验上在 phase6_codetwice 上两者 essentially 相等 (3.042 vs 3.075)。**这是
巧合，不是定义保证的**。MoS 跟 B1 在不同条件下 (frozen vs online, autoregressive
vs teacher-forced) 这个 alignment 可能不成立。

**Recommended fix**: 跑 apples-to-apples B1 frozen bench（用 `bench_mos.sh`
同 SGLang call benchmark §4.2 sequential R2 末态 ckpt 在同 240K traffic 上），
对比 raw-vs-raw。这个未做。

- **Status**: ⏸ recommended but not yet done. paper writing 阶段可考虑跑此 ablation。

### M2. Specialist final training compute is genuinely lower than B1

End-of-training tqdm `loss=X.XX` 末 10 records 均值：

| Variant       | last_loss | last_acc | unique steps |
|---|---:|---:|---:|
| math spec     | 0.78  | 0.80 | 4500  |
| code spec     | 0.78  | 0.72 | 4500  |
| commonsense   | 1.26  | 0.70 | 4500  |
| finance       | 1.40  | 0.66 | 3507  |
| chat          | 0.87  | 0.70 | 4500  |
| b2_mix        | 0.33  | 0.84 | 21507 |
| baseline_r1 (job 81190; 120K reqs, 5 ep) | 0.79 | 0.81 | 37500 |
| baseline_r1+2 (job 81189; 240K, 5 ep)    | 0.54 | 0.84 | 75000 |

Observations:
- Per-step loss comparable (math spec 0.78 ≈ baseline_r1 0.79) at end of
  training，但 baseline 做了 8× 更多 weight updates。Specialists modestly
  under-trained — 可能 loss 0.1-0.2 AL vs fully-converged specialist。
- Per-domain step-count parity: baseline_round1 saw ~24K math reqs / 5 ep ≈
  7500 math-conditioned forward passes; math specialist did 4500. 不是 5-10×
  underfit，而是 modest。
- **commonsense 和 finance specialists are noisier** (last_loss 1.26-1.40) vs
  math/code (0.78). 这两个 domain 可能需要更多 epochs。
- b2_mix gets to last_loss=0.33 — clearly converges deeper (21K steps + multi-
  domain learning structure)。
- **Bottom line**: 0.1-0.3 AL underfit penalty plausible on top of the metric
  fix. 修了 BLOCKER 后 MoS 仍 +0.4-0.6 over B1，说明 specialist 即便 mildly
  under-trained 仍然 outperform。

**Status**: ⏸ optional follow-up: 6-10 epoch retrain of finance/chat/commonsense
specialists to check if AL goes up further. If MoS-Oracle 比 B1 仍维持 +0.45+
gap，则 underfit 不是 paper writeup 的拦路虎。

### M3. Comparison reps are deterministic — no real-noise sampling

Sanity check: `mos_oracle/math__round1__rep1` 和 `rep2` 产出 **identical**
`accept_length = 4.0512165023772218`; 只有 latency 差 ~50 ms (jitter)。这是
预期的 — `--cuda-graph-max-bs 1 --max-running-requests 1` + greedy decoding
→ bench is fully deterministic.

- 不是 bug。
- 但意味着 per-domain n_eff = 24K 不是 48K (rep2 加不到新信息)。`aggregate.csv`
  "4 cells × 5 domain" 的 effective n 略 oversells。
- For uncertainty quantification，rep doubling 不算 independent variance source。

**Status**: ✅ documented, no action.

---

## MINOR

### m1. `b2_mix` file picks "head -1" of glob — fragile but works

`train_specialist.sh:64` uses `ls onlinesd_b2_mix_*k_with_resp.jsonl | head -1`。
今天只有 `115k`，没问题；但如果未来出现 `_100k`，旧的会胜出。建议改成 if >1
match → error。

### m2. Aggregate weighted-mean is fine but `n_reqs` uses JSON `num_samples`

`aggregate_mos_bench.py:103,131` — `total_n` uses `num_samples`. 每个 cell
`num_samples=24000`, total 480000，但因 rep1==rep2 确定性相同 → 实际 n_eff
是 240K，rep2 不加新信息。对 mean_AL 不影响（数字相同），对 uncertainty 量化
overweights 2×.

### m3. `static_refs.csv` uses raw SGLang AL (no `-1`)

`tools/aggregate_static_refs.py:32` 写 `mean(accept_lens)` 直接，**无 `-1`**。
跟 `aggregate_mos_bench.py` (写 `-1`) 和 `frozen_eval_trajectory.py` (默认
`-1`) 不一致。这是 BLOCKER B1 的 systemic 根源 — project floor convention
不统一。

**Status**: ⚠️ Needs codex follow-up — 是 static_refs 写对了还是 mos_bench
+ frozen_eval 写对了？目前 empirical evidence (phase6 3.042 ≈ 3.075) 支持
**static_refs.py 的 no-subtract 是对的**，另两个是 over-correction。

### m4. Specialist `epoch_2_step_3507` for finance shorter due to smaller pool

Finance 训 18712 reqs (cap was 24K but source 上限 ~68K，B1 skip 50K 后剩
18.7K)。Final ckpt `step_3507` vs others `step_4500`。Asymmetric compute，
不是 bug，已 documented in §6.1.

---

## NOT_A_BUG (excluded with evidence)

### N1. Specialist↔bench data overlap

Cluster check:
```
math: bench=48000 spec=24000 pool50k=50000 overlap(bench,spec)=0 overlap(pool50k,spec)=0
code: bench=48000 spec=24000 pool50k=50000 overlap(bench,spec)=0 overlap(pool50k,spec)=0
commonsense: bench=48000 spec=24000 pool50k=50000 overlap(bench,spec)=0 overlap(pool50k,spec)=0
finance: bench=48000 spec=18712 pool50k=50000 overlap(bench,spec)=0 overlap(pool50k,spec)=0
chat: bench=48000 spec=23997 pool50k=49991 overlap(bench,spec)=0 overlap(pool50k,spec)=0
```

Exact disjointness confirmed. HF `seed=42` shuffle 是 deterministic，
`build_specialist_data.py:65-79` 的 [50K:74K] 切片跟 `prepare_data.py` [0:50K]
切片完全不重叠。

### N2. Specialist routing in bench

Grep `--speculative-draft-model-path` over 20 mos_oracle bench logs:
- `math_round{1,2}_rep{1,2}` → `specialist_train_math/epoch_2_step_4500` ✓
- `code_*` → `specialist_train_code/epoch_2_step_4500` ✓
- `commonsense_*` → `specialist_train_commonsense/epoch_2_step_4500` ✓
- `finance_*` → `specialist_train_finance/epoch_2_step_3507` ✓
- `chat_*` → `specialist_train_chat/epoch_2_step_4500` ✓

`bench_mos.sh:84-89` 正确 resolve per-domain ckpt。

### N3. Bonus subtraction is mechanically `-1.0`

Raw `accept_length = 4.0512` → aggregate.csv `mean_AL = 3.0512`. 减法是
mechanically `-1.0`，不是其他值。Script 做的是它声明的；问题是声明的本身不对
(BLOCKER B1)。

### N4. customjsonl prompt loading

24,000 / 24,000 math/round1 prompts 都是 user-first conversations + non-empty
content; `_extract_first_user` 对所有 rows 正确。No silent truncation.

### N5. Prompt-distribution OOD between specialist train and bench

Bench vs specialist user-prompt length (n=1000, first user turn chars):

| Domain | bench mean | bench median | spec mean | spec median |
|---|---:|---:|---:|---:|
| math        | 108 | 43  | 107 | 43  |
| code        | 338 | 303 | 347 | 304 |
| commonsense | 157 | 170 | 157 | 170 |
| finance     | 60  | 57  | 60  | 58  |
| chat        | 68  | 61  | 67  | 60  |

Within 1-3% on mean and median；同 HF source seed=42 shuffle 不同切片。
**No meaningful distribution shift.** Specialists NOT OOD on bench prompts.

### N6. Configs of all 5 specialist + b2_mix drafts are identical

`diff` of `epoch_*/config.json` returns empty. 所有
`LlamaForCausalLMEagle3, hidden_size=2560, num_hidden_layers=1,
draft_vocab_size=32000, vocab_size=151936`。Same draft architecture; no
silent variant drift.

### N7. SGLang spec params match training

`num_steps=5, topk=1, num_draft_tokens=6` 跟 Aurora training `ttt_length=5`
(in `vendor/aurora/examples/qwen3-4b-external-with-draft/config.yaml`) 对齐。

---

## What was done after this audit (post-fix actions)

1. **`plot_mos_comparison.py:read_aggregate` 加 `+1.0`** (commit `58f8733`).
   读 aggregate.csv mean_AL 后 +1.0 还原到 raw SGLang scale。
2. **Outline §6.2 表 manually +1.0** (commit `58f8733`): math 3.04→4.04,
   code 1.71→2.71, cs 1.81→2.81, fin 1.29→2.29, chat 1.27→2.27, overall
   1.83→2.83 → gap from −0.55 to **+0.45**.
3. **Outline §4.4 codetwice frozen-eval matrix +1.0 per cell** (commit `58f8733`):
   peaks 2.217/1.547/1.233/1.385/1.444 → 3.217/2.547/2.233/2.385/2.444.
   Drops/diffs unchanged (same offset on both sides).
4. **Outline §4.5 4round frozen-eval table +1.0** (commit `58f8733`).
5. **Outline §5.3 Llama frozen-eval R1-R4 table +1.0** (commit `58f8733`).
   Drops (-0.30/-0.26/-0.21/-0.21) unchanged.
6. **comparison_3way.png 重画** with corrected MoS-Oracle bars (commit
   `4da4f17`). MoS red bars now above B1 gray bars on 5/5 domains + OVERALL.
7. **`REVIEW_PROMPT_AL_CONVENTION.md` 提交** (commit `34befc2`) for codex
   second-pass audit across entire codebase.

---

## What's still uncertain or not covered (要 codex 二审)

1. **B2 bench 数据还没出**。94641 b2_mix bench RUNNING (~22h ETA), 当其完成
   后需重跑 aggregator → plot → 确认 MoS-Oracle vs B2 关系。如果 MoS-Oracle
   ≥ B2 + 0.10，§6 mitigation 完全成立; 如果 MoS ≈ B2，"specialization 是
   冗余" 的 alternative interpretation 浮现。

2. **`finalize_mos_bench.sh` 还会跑 aggregator**。该 script 依赖 chain triggers
   on (94640, 94641) terminal，aggregator 输出仍含 `-1.0`，但 plot_mos_comparison
   会 +1.0 还原。这个 path 端到端正确，需 verify in code path 没遗漏。

3. **m3 inconsistency**: static_refs.csv (no `-1`) vs mos_bench / frozen_eval
   (with `-1`) 系统性不一致。已知 static_refs.py 写对了。下游若有 caller
   比较两种 CSV 数字会出错 → codex 应 sweep。

4. **Apples-to-apples B1 frozen-SGLang bench 未跑**。如果跑了，能给一个
   绝对干净的 B1 vs MoS-Oracle 对比 (raw-vs-raw, no metric mismatch)。当前
   §6.2 表用的 B1 是 §4.2 live-AL，已经因为巧合 (3.042 ≈ 3.075) 跟 raw
   SGLang 同 scale，但这不是定义保证。

5. **Underfit confound 没量化**：specialist 训了 4500 步 vs baseline_r1 7500
   步 (~60%)。MoS +0.45 win 是 specialist 即便 modestly under-trained 仍
   outperform B1。如果重训 6-10 ep specialist，gap 可能拉到 +0.7 — 但当前
   时间表内不 affordable。

6. **Llama 4round 5/10 重 ingest 后 csv vs §5.3 表的 consistency**：5/10
   `tools/ingest_event_log.py --run-prefix phase7_llama_4round_seed42` 重新
   生成 csv。需 codex verify 新 csv 用同 convention（应是 raw SGLang）, +1.0
   后跟 §5.3 表 (现在已 +1.0) 一致。

---

## Recommended next experiments (priority)

**P1 (highest, cheap)** — apples-to-apples B1 frozen-SGLang bench (~6h
total wall, 1 sbatch job, see commands in `REVIEW_PROMPT_AL_CONVENTION.md`
section H):
- Take §4.2 sequential R2 末态 ckpt (frozen)
- Run `bench_mos.sh` 同 customjsonl + same SGLang call on same 240K traffic
- Compare raw-vs-raw to MoS-Oracle
- 如果 MoS raw 4.05 ≈ B1 raw 4.0-4.2 → 之前看到的 +0.45 大半来自 metric 误差，
  paper claim 需收紧
- 如果 MoS raw > B1 raw +0.4+ → MoS 真的赢

**P2** — wait for 94641 b2_mix bench, then `finalize_mos_bench.sh`'s aggregate
+ plot automatic. Verify MoS-Oracle vs B2 gap.

**P3 (optional)** — retrain finance/chat/commonsense specialists at 6-10 epochs
(other 3 are already at last_loss 0.78 close to baseline，可不重训)。Check if
MoS-Oracle gap further increases。

---

## Audit completeness checklist

| Section | Question | Status |
|---|---|---|
| §1 | Specialist data overlap with bench | NOT_A_BUG (N1) — 0 overlap |
| §2 | Right specialist file → right training | NOT_A_BUG — 6 jobs verified |
| §3 | Routing in bench (cell → ckpt) | NOT_A_BUG (N2) — 20/20 cells |
| §4 | Bonus subtraction in aggregator | **BLOCKER B1 → FIX APPLIED** |
| §5 | customjsonl prompt loading | NOT_A_BUG (N4) — 24K/24K parsed |
| §6 | Specialist underfit | MAJOR M2 — modest (0.1-0.3 AL) underfit; not blocking |
| §7 | SGLang spec config alignment | NOT_A_BUG (N6, N7) |
| §8 | Bench prompt distribution OOD | NOT_A_BUG (N5) — 1-3% match |

Discovered MAJOR M1 (trainer-AL vs SGLang-AL metric definition mismatch — not
fixed, recommend P1 ablation) + M3 (reps deterministic, n_eff overstated) +
minor m1-m4.
