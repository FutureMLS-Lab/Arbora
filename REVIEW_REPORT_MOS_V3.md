# REVIEW_REPORT_MOS_V3

V3 verification of `REVIEW_PROMPT_MOS_V3.md`.

Scope: verify V2 findings resolution at commits `4632274` + `5598c44`, with
local HEAD at `eb7c145` (`review: V3 audit prompt + V2 report post-fix status`).
This pass is verification-oriented, not a full rediscovery audit.

## Verdict

**Mostly fixed, but not fully clean.**

The main V2 display-layer convention bug is fixed for the regenerated
frozen-eval CSVs/PNGs, Outline §5.2, Outline §8, README status text, script
defaults, static-ref prompt path, and convention docs.

Two residual issues remain:

1. `experiments/Aurora-demo1/figures/mos_bench/comparison_summary.csv` is still
   stale on the old `raw - 1.0` MoS scale and reports negative MoS-vs-B1 gaps,
   while Outline §6.2 / README / `plot_mos_comparison.py` now use restored raw
   scale.
2. Outline §5.3 has two Llama 4round frozen-eval table cells that do not match
   the current regenerated CSV after rounding.

## RESOLVED

### V2 BLOCKER 1: four frozen-eval CSVs regenerated on raw scale

Resolved.

Evidence: all four regenerated `frozen_eval_trajectory.csv` files now have
raw-scale first rows, not `-1.0` shifted rows:

- `phase6_codetwice_seed42`: line 2 has `501,...,math=2.6549, code=1.4793`
- `phase6_4round_codereuse_seed42`: line 2 has `501,...,math=2.6789, code=1.4661`
- `phase7_llama_codetwice_seed42`: line 2 has `501,...,math=1.9313, code=1.1696`
- `phase7_llama_4round_seed42`: line 2 has `501,...,math=1.9636, code=1.1761`

The explicit V3 sentinel `phase6_codetwice iter=501 code = 1.4793`, not
`0.4793`, passes.

### V2 BLOCKER 2: Outline §5.2 Llama codetwice +1.0

Resolved.

Outline §5.2 now labels the table as raw SGLang `accept_length` and reports
Llama code values around `1.37 / 2.79 / 3.01 / 2.63 / 2.85 / 2.75`. These match
`phase7_llama_codetwice_seed42/frozen_eval_trajectory.csv` after normal
two-decimal rounding.

### V2 BLOCKER 3: Outline §8 stale `1.547 / 1.480`

Resolved.

The stale summary was replaced with raw-scale values. Outline §8 now states
`code AL 从 2.547 跌到 2.364`, and grep over `Outline.md` / `README.md` for the
old frozen-eval sentinel values (`1.547`, `1.480`, `1.825`, `1.711`, `1.288`,
`1.273`, `0.4793`) found no source-text stale frozen-eval claims. Remaining
hits are inside historical review reports or unrelated live/drop contexts.

### V2 MAJOR 1: README §0 MoS-Oracle status row

Resolved for prose.

`experiments/Aurora-demo1/README.md:44` now reports `OVERALL mean AL = 2.83`,
raw SGLang scale, and `+0.45 on 5/5 domains`. This matches the intended
display-layer convention.

Important caveat: the generated CSV backing the MoS figure is still stale; see
`STILL_BROKEN`.

### V2 MAJOR 2: cluster sync

Resolved at the time checked.

Cluster sanity check showed:

- cluster branch HEAD: `eb7c14557336a6653dcd7b5bc8bb695e7bb95dc1`
- cluster working tree: clean
- this is newer than the V3 prompt's expected `5598c44`

The cluster regenerated frozen-eval CSV heads matched local raw-scale values,
including the `phase6_codetwice iter=501 code=1.4793` sentinel.

### V2 MAJOR 3: script defaults and aggregate/plot convention

Resolved for behavior.

The three frozen-eval/forgetting scripts now default to no subtraction:

- `experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py:99`:
  `default=0.0`
- `experiments/Aurora-demo1/analysis/forgetting_metrics.py:83`:
  `default=0.0`
- `experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py:120`:
  `default=0.0`

The MoS aggregate/plot pair implements the documented exception:

- `experiments/Aurora-demo1/tools/aggregate_mos_bench.py:79` still writes
  `mean(accept_lens) - 1.0`
- `experiments/Aurora-demo1/analysis/plot_mos_comparison.py:54` restores with
  `al + 1.0`

This is internally coherent for reruns of `finalize_mos_bench.sh`.

### V2 MAJOR 4: convention docs post-incident rewrite

Resolved.

`Outline.md:89-90` and `Outline.md:721` document the empirical convention check
`trainer 3.042 ≈ SGLang 3.075`. `README.md:498-512` gives the same evidence and
explicitly documents raw trainer logs, raw SGLang JSON, raw frozen-eval CSVs,
raw static refs, and the MoS aggregate/plot exception.

### V2 MINOR 1: Fig 37 appendix index

Resolved, with a prompt-command caveat.

The body image reference exists at `Outline.md:736`, and Appendix A now includes
the file at `Outline.md:1083`.

The V3 prompt command `grep "Fig 37"` only finds the body line because the
appendix row is formatted as `| **37** |`, not as literal `Fig 37`. The content
is present; the grep is too narrow.

### V2 MINOR 2: `REVIEW_PROMPT_MOS.md` static refs path

Resolved.

`REVIEW_PROMPT_MOS.md:136` now points to
`experiments/Aurora-demo1/results/static_refs/static_refs.csv`.

### V2 MINOR 3: accepted mixed-lineage CSV

Resolved as a documented choice.

V3 evidence confirms commit `5598c44` regenerated the four frozen-eval
figure CSVs with `--subtract-bonus 0.0`. The current source docs consistently
describe these as raw-scale generated artifacts.

## STILL_BROKEN

### 1. Generated MoS `comparison_summary.csv` is stale on `raw - 1.0`

Severity: **MAJOR generated-artifact inconsistency**

`experiments/Aurora-demo1/figures/mos_bench/comparison_summary.csv` still
contains old MoS values and negative gaps:

- line 2: `math,3.4810,,3.0394,-0.4416,`
- line 7: `OVERALL,2.3762,nan,1.8251,-0.5511,+nan`

But Outline §6.2 reports the restored raw-scale values:

- `Outline.md:727-734`: math `4.04`, code `2.71`, commonsense `2.81`,
  finance `2.29`, chat `2.27`, overall `2.83`, overall gap `+0.45`

The CSV is exactly one AL lower for MoS. If restored by the documented `+1.0`
plot-layer correction, it matches Outline:

- math: `3.0394 + 1.0 = 4.0394`, gap `+0.5584`
- code: `1.7113 + 1.0 = 2.7113`, gap `+0.4830`
- commonsense: `1.8136 + 1.0 = 2.8136`, gap `+0.4431`
- finance: `1.2879 + 1.0 = 2.2879`, gap `+0.3639`
- chat: `1.2732 + 1.0 = 2.2732`, gap `+0.3959`
- overall: `1.8251 + 1.0 = 2.8251`, gap `+0.4489`

So the prose/plot code convention is right, but the checked-in CSV was not
regenerated after the plot-layer fix. This directly violates the V3 "cells vs
CSV cross-check" gap for §6.2.

### 2. Outline §5.3 Llama 4round table has two stale/over-rounded cells

Severity: **MINOR numeric table inconsistency**

`experiments/Aurora-demo1/Outline.md:591-594` reports:

- R1 `(seg 1)` code seg AL = `2.77`
- R4 `(seg 16)` code seg AL = `3.30`

Current CSV endpoints are:

- `phase7_llama_4round_seed42/frozen_eval_trajectory.csv:12`:
  seg 1 final code = `2.7065`, which rounds to `2.71`, not `2.77`
- `phase7_llama_4round_seed42/frozen_eval_trajectory.csv:102`:
  seg 16 final code = `3.2846`, which rounds to `3.28` or `3.29`, not `3.30`

The same table's `drop after cs` values do match the CSV:

- seg1 to seg2: `2.4088 - 2.7065 = -0.2977` -> `-0.30`
- seg6 to seg7: `2.8579 - 3.1150 = -0.2571` -> `-0.26`
- seg11 to seg12: `3.0339 - 3.2375 = -0.2036` -> `-0.21`
- seg16 to seg17: `3.0803 - 3.2846 = -0.2043` -> `-0.21`

This does not affect the main +1.0 convention fix, but it is a remaining
cell-level mismatch in the new V3 cross-check scope.

## REGRESSION

No behavioral regression found in the V2 fix commits.

Commit range `8ec1074..5598c44` contains exactly the two expected fix commits:

- `4632274 fix: V2 audit BLOCKERs/MAJORs — script defaults, leftover Outline/README tables, convention docs`
- `5598c44 fig: regen 4 frozen_eval_trajectory PNG+CSV with raw SGLang scale (subtract-bonus 0.0)`

Commit `eb7c145` only adds the V3 prompt and prepends post-fix status to the V2
report. It does not change experiment source artifacts beyond review docs.

## NEW_ISSUE

### Stale inline comment in `frozen_eval_trajectory.py`

Severity: **MINOR documentation residue**

Behavior and CLI help are corrected, but `frozen_eval_trajectory.py:112-116`
still says the conversion standardizes SGLang floor=1 to trainer floor=0. That
comment is now misleading when read without the surrounding `if
args.subtract_bonus != 0.0` guard and the corrected help text.

This is not a runtime bug because the default is `0.0`, but it should be
updated to say the guarded block is only for legacy/manual subtraction.

## Cluster Sanity Check Results

Observed cluster state during V3 audit:

- branch HEAD: `eb7c14557336a6653dcd7b5bc8bb695e7bb95dc1`
- working tree: clean
- `94640 mos_bench`: `COMPLETED`, elapsed `19:39:09`
- `94641 mos_bench`: `RUNNING`, observed elapsed about `02:19:16`
- `94781 mos_finalize`: `PENDING (Dependency)`

The finalized chain is structurally ready: `finalize_mos_bench.sh` checks for
both B2 and MoS aggregate CSVs before plotting, then calls
`analysis/plot_mos_comparison.py` with both CSVs. Since `plot_mos_comparison.py`
restores `+1.0` while reading aggregate CSVs, the finalizer should produce
raw-scale MoS/B2 outputs once `94641` finishes.

One practical caveat: the currently checked-in
`figures/mos_bench/comparison_summary.csv` is stale despite the script fix. The
finalizer rerun should overwrite it, but until that happens the repo still
contains a contradictory generated summary CSV.

## Outline / CSV Cross-Check Summary

Checked tables:

- §4.4 phase6 codetwice frozen-eval: all 30 table cells match
  `phase6_codetwice_seed42/frozen_eval_trajectory.csv` within rounding.
- §4.5 phase6 4round frozen-eval: all 20 round-end cells and all 4 code-end
  cells match `phase6_4round_codereuse_seed42/frozen_eval_trajectory.csv`.
- §5.2 Qwen/Llama codetwice code column: all 12 cells match current Qwen/Llama
  codetwice CSVs within two-decimal rounding.
- §5.3 Llama 4round: 4 drop cells match, but 2 of 4 code-seg AL cells are stale
  or over-rounded.
- §6.2 MoS table: Outline values match `comparison_summary.csv` only after the
  documented `+1.0` restoration; the checked-in CSV itself is stale and still
  reports the old negative gaps.

## Recommended Next Fixes

1. Regenerate or manually update
   `experiments/Aurora-demo1/figures/mos_bench/comparison_summary.csv` so it
   matches the same raw-scale values as `comparison_3way.png`, Outline §6.2,
   and README §0.
2. Correct Outline §5.3 table cells:
   `R1 code seg AL 2.77 -> 2.71`, and `R4 code seg AL 3.30 -> 3.28/3.29`
   depending on desired rounding policy.
3. Update the guarded legacy-subtraction comment in
   `analysis/frozen_eval_trajectory.py`.
