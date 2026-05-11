# MoS Pipeline 二次 Audit Report (V2) — Post-Fix Status

Auditor: Codex second-pass reviewer
Audit date: 2026-05-11
Local HEAD (post-fix): `5598c44` (was `8ec1074` at audit time)
Cluster HEAD (post-fix): `5598c44` (was `58f8733` at audit time)
Scope: only the 5 coverage gaps in `REVIEW_PROMPT_MOS.md`

---

## Post-V2 Fix Summary (2026-05-11 evening, commits 4632274 + 5598c44)

All 3 BLOCKERs and 4 MAJORs from V2 addressed:

| Issue | Status |
|---|---|
| **BLOCKER 1** frozen-eval PNG/CSV still −1 scale | ✅ Regen'd 4 PNG + 4 CSV with `--subtract-bonus 0.0`; verified iter=501 code = 1.4793 (raw, matches source) |
| **BLOCKER 2** §5.2 Llama codetwice frozen-eval table | ✅ Outline §5.2 + README §10.4.2 +1.0 per cell |
| **BLOCKER 3** §8 Findings Summary stale values | ✅ Outline 990-1002 +1.0 (1.547→2.547, 1.480-chain→2.480-chain) |
| **MAJOR 1** README MoS-Oracle row | ✅ Updated to raw scale, conclusion flipped −0.55→+0.45 |
| **MAJOR 2** cluster sync | ✅ Cluster reset to latest origin HEAD (5598c44) |
| **MAJOR 3** forgetting_metrics script defaults | ✅ All 3 scripts default −subtract-bonus 1.0 → 0.0 |
| **MAJOR 4** convention docs | ✅ Outline §1.4 / Appendix A header + README §7 rewritten as post-incident table |

Minor / other:
- ✅ Fig 37 added to Outline Appendix A figure index
- ✅ REVIEW_PROMPT_MOS.md static_refs path bug fixed
- ⚠️ static_refs/static_refs.csv (raw, correct) — not changed; future callers must read accordingly
- Llama 4round CSV mixed lineage (`.bak.*` 1120 rows + current 80 rows) — accepted as documented

Pending (next round of monitoring):
- 94641 b2_mix bench still RUNNING → 94781 mos_finalize will run automatically after → end-to-end finalize chain verifies in production

## Verdict

There are **3 BLOCKERs and 4 MAJORs** still open after the display-layer MoS
fix. The `plot_mos_comparison.py` +1.0 patch makes the future
`finalize_mos_bench.sh` plot path logically correct, but the full finalize
chain has **not run yet** because B2 job `94641` is still running and
`94781 mos_finalize` is still dependency-pending. The largest remaining issue
is that frozen-eval PNG/CSV artifacts are still old `-1.0` scale while the
Outline tables have been manually moved to raw scale.

## BLOCKER (must fix before paper submission)

1. **Where**: `experiments/Aurora-demo1/figures/*/frozen_eval_trajectory.{png,csv}`;
   `experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py:97-123`;
   `experiments/Aurora-demo1/Outline.md:281,396,513,591`

   **Issue**: The frozen-eval tables in `Outline.md` were manually corrected
   to raw scale, but the generated frozen-eval figure CSVs and PNGs were not
   regenerated. They still show `raw - 1.0`.

   **Evidence**:
   - Cluster raw ingest CSV: `results/frozen_eval_trajectory_phase6_codetwice.csv`
     has `iter=501, eval=code, AL_mean=1.4793`.
   - Generated figure CSV:
     `figures/phase6_codetwice_seed42/frozen_eval_trajectory.csv` has the same
     cell as `0.4793`.
   - Visual check of `figures/phase6_codetwice_seed42/frozen_eval_trajectory.png`
     shows y-axis top around `2.25`, while the corrected Outline §4.4 table has
     math peak `3.217` and code peak `2.547`.

   **Fix**: Regenerate all frozen-eval trajectory PNG/CSV files with
   `--subtract-bonus 0.0`, or change the default to `0.0` first. Then verify the
   plotted y-axis reaches the corrected table ranges.

2. **Where**: `experiments/Aurora-demo1/Outline.md:498-510` and
   `experiments/Aurora-demo1/README.md:659-672`

   **Issue**: The Llama codetwice frozen-eval table still contains old
   over-subtracted values (`0.66 / 1.43 / 1.55 ...` for Qwen code AL, and
   `0.37 / 1.79 / 2.01 ...` for Llama code AL). This section was not among the
   four tables fixed in the first pass.

   **Evidence**: Current paired CSVs imply raw-scale values by adding back 1.0:

   | seg | Qwen code raw | Llama code raw | current Outline/README |
   |---:|---:|---:|---|
   | 0 | 1.66 | 1.37 | 0.66 / 0.37 |
   | 1 | 2.43 | 2.79 | 1.43 / 1.79 |
   | 2 | 2.55 | 3.01 | 1.55 / 2.01 |
   | 3 | 2.36 | 2.63 | 1.36 / 1.63 |
   | 4 | 2.43 | 2.85 | 1.43 / 1.85 |
   | 5 | 2.40 | 2.75 | 1.40 / 1.75 |

   **Fix**: Add `+1.0` to this table and its prose. Deltas such as the
   Llama-Qwen gap remain unchanged, but absolute peak/ceiling statements must
   be raw scale.

3. **Where**: `experiments/Aurora-demo1/Outline.md:990-1002`

   **Issue**: Findings Summary still quotes old frozen-eval values:
   `1.547 -> 1.364` and `1.480 -> 1.715 -> 1.803 -> 1.839`.

   **Evidence**: The corrected §4.4/§4.5 tables in the same `Outline.md` already
   use raw values: code peak `2.547`, post-cs `2.364`, and 4round code ends
   `2.480 -> 2.715 -> 2.803 -> 2.839`.

   **Fix**: Update summary prose to the corrected raw-scale numbers. Keep the
   drops/increments unchanged.

## MAJOR

1. **Where**: `experiments/Aurora-demo1/README.md:44`

   **Issue**: The top status table still says MoS-Oracle `OVERALL mean AL =
   1.825` and underperforms B1 by `0.55`. This is the pre-fix conclusion and
   directly contradicts `Outline.md:722-734`.

   **Evidence**: Remote corrected `figures/mos_bench/comparison_summary.csv`
   says `OVERALL MoS_Oracle=2.8251` and `MoS_minus_B1=+0.4489`. The README line
   still lists `math 3.04 / code 1.71 / cs 1.81 / fin 1.29 / chat 1.27`, which
   are exactly the old `aggregate.csv` `raw - 1.0` values.

   **Fix**: Update README status row to the corrected raw-scale MoS values, or
   explicitly label the old row as pre-audit/obsolete.

2. **Where**: cluster worktree, `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`;
   `finalize_mos_bench.sh`

   **Issue**: The cluster checkout has not pulled commits `4da4f17`, `34befc2`,
   or `8ec1074`. It is still at `58f8733`. For the current finalize code path
   this is not fatal, because `58f8733` already contains the `+1.0`
   `plot_mos_comparison.py` fix, but it means cluster docs/fig inventory is not
   synchronized with the reviewed local state.

   **Evidence**:
   - Local: `8ec1074 (HEAD, origin/claude/phase8-replay-mitigation)`.
   - Cluster: `58f8733 (HEAD, origin/claude/phase8-replay-mitigation)`.
   - Cluster `git status` also has modified `figures/mos_bench/comparison_3way.png`
     and `comparison_summary.csv`.

   **Fix**: After the running B2 bench is no longer sensitive to repo changes,
   pull fast-forward on the cluster or at least commit/push the regenerated MoS
   figure artifacts and pull locally. Do not interrupt the running bench just to
   sync docs.

3. **Where**: `experiments/Aurora-demo1/analysis/forgetting_metrics.py:81-147`,
   `experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py:118-182`,
   `experiments/Aurora-demo1/README.md:301-305`

   **Issue**: The forgetting-metrics scripts still default to `--subtract-bonus
   1.0`, and README call sites do not pass `--subtract-bonus 0.0`. Any future
   regenerated metric markdown from raw `frozen_eval_trajectory_*.csv` will
   silently go back to the wrong scale.

   **Evidence**: `git grep` finds both scripts subtract `args.subtract_bonus`
   from raw `AL_mean`; `README.md:301-305` invokes
   `forgetting_metrics_4round.py` without overriding the default.

   **Fix**: Change defaults to `0.0` or update every call site to pass
   `--subtract-bonus 0.0`; add an output header recording the convention used.

4. **Where**: `experiments/Aurora-demo1/Outline.md:87-90,121-122,1037-1038,1089-1102`;
   `experiments/Aurora-demo1/README.md:93-94,486-508`

   **Issue**: The convention documentation still presents the old theoretical
   floor=1/floor=0 split and says frozen-eval should subtract 1.0. This is now
   contradicted by the project-specific empirical check and the corrected
   §6.2 text.

   **Evidence**: V2 cluster check confirms trainer math steady-state `3.042`
   vs raw SGLang `3.075` from the first audit; current prompt/report use that
   empirical fact to justify no subtraction.

   **Fix**: Rewrite Appendix B and README §7 as a post-incident convention note:
   theoretical SGLang may include a bonus, but this repo's bench JSON
   `accept_length` is treated as raw comparable AL; old `-1.0` conversions are
   deprecated.

## MINOR

1. **Where**: `experiments/Aurora-demo1/results/frozen_eval_trajectory_phase7_llama_4round.csv`
   on cluster

   **Issue**: The 1200-row Llama 4round CSV is raw and complete, but its source
   lineage is mixed: 1120 rows come from
   `phase7_llama_4round_seed42.bak.1778213123`, and 80 rows come from
   `phase7_llama_4round_seed42`. This matches the "112 ckpts original + 8 ckpts
   patched" story, but the `.bak` run tag is easy to misread as stale data.

   **Evidence**:
   - `Counter({'phase7_llama_4round_seed42.bak.1778213123': 1120,
     'phase7_llama_4round_seed42': 80})`.
   - Sample row `iter=30001, eval=math, rep=1` has CSV `AL_mean=3.3279`; the
     referenced raw JSON has `accept_length=3.327874768800469`, confirming raw
     convention.

   **Fix**: Add a README/report note that the final CSV intentionally merges
   archived 112-ckpt results plus 8 refreshed ckpts, or normalize the run tag in
   a post-processing CSV if this will confuse readers.

2. **Where**: `REVIEW_PROMPT_MOS.md` cluster command for Gap 2

   **Issue**: The prompt command references
   `experiments/Aurora-demo1/results/static_refs.csv`, but the actual file is
   `experiments/Aurora-demo1/results/static_refs/static_refs.csv`.

   **Evidence**: The exact prompt command fails with `FileNotFoundError`; the
   corrected path prints raw static-ref values.

   **Fix**: Update future prompts/docs to the nested path.

3. **Where**: `experiments/Aurora-demo1/Outline.md:1035-1076`

   **Issue**: Appendix A still omits Fig 37
   `figures/mos_bench/comparison_3way.png`.

   **Fix**: Add Fig 37 once the MoS figure artifacts are synchronized.

## CLEAR

1. **Gap 1 code path**: `finalize_mos_bench.sh` will aggregate both variants
   with `aggregate_mos_bench.py` (`raw - 1.0`) and then call
   `plot_mos_comparison.py`, whose `read_aggregate()` adds `+1.0` for both B2
   and MoS. `read_b1_per_domain()` reads trainer `al_segment_bins.csv` directly
   and does not add `+1.0`. Therefore the future B2/MoS/B1 comparison plot is
   same-scale if `plot_mos_comparison.py` runs.

2. **Gap 1 runtime state**: end-to-end finalize output cannot yet be verified.
   On cluster, `94641 mos_bench` is still `RUNNING`, `94781 mos_finalize` is
   still `PENDING (Dependency)`, and
   `results/mos_bench_b2_mix/aggregate.csv` does not exist yet.

3. **Gap 2 raw CSV convention**: `aggregate_static_refs.py` and
   `ingest_event_log.py` both write raw SGLang `accept_length` to their CSVs.
   Static refs and raw frozen-eval trajectory CSVs are same-scale.

4. **Gap 3 Llama 4round ingest convention**: The final
   `results/frozen_eval_trajectory_phase7_llama_4round.csv` is raw, not
   `-1.0`. Sample `iter=30001, eval=math, rep=1` exactly matches its raw JSON
   (`3.3279`).

5. **Gap 4 Phase 8 replay scripts**: `compare_replay_3way.py` and
   `plot_phase8_replay_trajectory.py` only show `axhline(y=1.0)` references in
   the grep sweep; they do not parse SGLang frozen-eval `AL_mean` or subtract
   `accept_length`. The line is presentation-only for live trainer trajectories.

6. **Gap 5 non-frozen sections**: `Outline.md` §1.2 contributions, §4.1
   offline matrix, §4.6 Fig 15 isolation drop, and §5.4 Llama 2.5x headline are
   not affected by the SGLang `-1.0` bug. They use live AL, draft-demo2 offline
   matrices, or drop ratios/differences.

## Cluster Sanity Check Results

```text
Cluster git state:
## claude/phase8-replay-mitigation...origin/claude/phase8-replay-mitigation
 M experiments/Aurora-demo1/figures/mos_bench/comparison_3way.png
 M experiments/Aurora-demo1/figures/mos_bench/comparison_summary.csv
HEAD 58f873383f87be5bc194b2bcd02fd4ea502f2755

Prompt Gap 2 command:
FileNotFoundError: experiments/Aurora-demo1/results/static_refs.csv

Corrected Gap 2 path:
experiments/Aurora-demo1/results/static_refs/static_refs.csv head:
  baseline_round1_2 chat AL_mean=2.2746
  baseline_round1_2 code AL_mean=2.6121
  baseline_round1_2 commonsense AL_mean=2.3286
  baseline_round1_2 finance AL_mean=2.2521
  baseline_round1_2 math AL_mean=3.5196

experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_codetwice.csv head:
  iter=501 chat AL_mean=1.2953
  iter=501 code AL_mean=1.4793
  iter=501 commonsense AL_mean=1.3552
```

```text
Gap 3 Llama 4round convention:
rows 1200
csv iter 30001 math rep 1: AL_mean=3.3279
csv iter 30001 math rep 2: AL_mean=3.3279
source_jsonl for rep1:
experiments/Aurora-demo1/results/phase7_llama_4round_seed42.bak.1778213123/...
raw_accept_lengths [3.327874768800469]

run_tag counts:
phase7_llama_4round_seed42.bak.1778213123: 1120 rows
phase7_llama_4round_seed42: 80 rows
```

```text
Gap 4 grep sweep, high-signal hits:
aggregate_mos_bench.py: al0 = mean(accept_lens) - 1.0
plot_mos_comparison.py: al + 1.0 restore raw SGLang scale
frozen_eval_trajectory.py: --subtract-bonus default, r["AL_mean"] - args.subtract_bonus
forgetting_metrics.py: r["AL_mean"] - args.subtract_bonus
forgetting_metrics_4round.py: r["AL_mean"] - args.subtract_bonus
compare_replay_3way.py / plot_phase8_replay_trajectory.py: axhline(y=1.0) only
Outline.md / README.md: stale floor=1 and subtract-bonus documentation
```

```text
Gap 1 finalize/B2 state:
results/mos_bench_mos_oracle/aggregate.csv exists; values are raw - 1:
  math round1 rep1 mean_AL=3.0512165023772218

results/mos_bench_b2_mix/aggregate.csv does not exist yet.
figures/mos_bench/comparison_summary.csv exists and is corrected for MoS only:
  math=4.0394
  OVERALL=2.8251
  MoS_minus_B1=+0.4489

squeue/sacct:
94640 mos_bench COMPLETED 19:39:09 exit 0:0
94641 mos_bench RUNNING
94781 mos_finalize PENDING (Dependency)
```

```text
Gap 5 stale number grep:
Outline.md:502-509 still has old Llama codetwice frozen-eval values
Outline.md:990 still has 1.547 -> 1.364
Outline.md:1002 still has 1.480 -> 1.715 -> 1.803 -> 1.839
README.md:44 still has MoS OVERALL 1.825 and negative-gap conclusion
README.md:665-670 still has old Llama codetwice frozen-eval values
README.md:93-94 and 486-508 still document subtract-bonus convention
```
