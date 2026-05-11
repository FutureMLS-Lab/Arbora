#!/usr/bin/env python3
"""Quantify catastrophic-forgetting per domain across a 4-round Aurora run.

Generalizes ``forgetting_metrics.py`` (2-round) to N-round shapes by indexing
each segment by **occurrence**, not by the ``round{1,2}`` prefix in its
prompt-path string. In a 4-round-codereuse run a single domain (e.g. math)
appears in 4 segments:

  seg 0 :  round1/math   → synthetic occurrence R=1 for math
  seg 5 :  round2/math   → synthetic occurrence R=2 for math
  seg 10:  round1/math   → synthetic occurrence R=3 for math (replay of R1 prompts)
  seg 15:  round2/math   → synthetic occurrence R=4 for math (replay of R2 prompts)

For ``code`` (anchored), all 4 occurrences map to ``round1/code.jsonl``:

  seg 1, 6, 11, 16 :  round1/code  →  R=1, 2, 3, 4 for code

For each domain D and synthetic round R in {1..4}, the script computes:

  - peak_R[D]   : max AL on D's eval (frozen bench) during the R-th occurrence of D
  - end_R[D]    : AL at the LAST snapshot inside that segment
  - return_R[D] : AL at the FIRST snapshot of the R-th occurrence (R > 1)

Cross-round summaries (non-code domains by default):
  - forgetting_R1_to_Rr[D] = peak_R1[D] - return_Rr[D]      for r in {2,3,4}
  - recovery_Rr[D]         = peak_Rr[D] - return_Rr[D]      for r in {2,3,4}
  - cumulative_recovery[D] = peak_R4[D] - return_R2[D]      (long-horizon trend)

CODE CAVEAT
-----------
For the 4round_codereuse traffic shape, all 4 code occurrences read the same
``round1/code.jsonl``. Therefore ``peak_code_Rr`` for r > 1 reflects
saturation / over-fit on **identical prompts**, not generalization to fresh
code data. The aggregate bootstrap CI excludes ``code`` by default; the
markdown output reports code metrics in a separate section.

CLI matches ``forgetting_metrics.py``:
  --frozen-csv / --timeline-csv / --baseline-static-csv / --out
  --bootstrap / --domains
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def iter_step(name: str) -> int:
    m = re.search(r"(\d+)(?!.*\d)", name)
    return int(m.group(1)) if m else 0


def bootstrap_ci(
    values: list[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) == 1:
        return values[0], values[0], values[0]
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return (
        float(arr.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--frozen-csv",
        type=Path,
        required=True,
        help="ingest_event_log output (frozen-checkpoint AL × eval × snapshot)",
    )
    ap.add_argument("--timeline-csv", type=Path, required=True)
    ap.add_argument(
        "--baseline-static-csv",
        type=Path,
        default=None,
        help="optional offline-shuffle baselines (ckpt,eval,AL_mean)",
    )
    ap.add_argument("--out", type=Path, required=True, help="markdown summary path")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument(
        "--domains",
        nargs="*",
        default=["math", "code", "commonsense", "finance", "chat"],
    )
    ap.add_argument(
        "--anchor-domain",
        default="code",
        help="domain whose prompts repeat across rounds; excluded from aggregate CI",
    )
    ap.add_argument(
        "--max-rounds",
        type=int,
        default=4,
        help="number of synthetic rounds to compute peak/end/return for",
    )
    ap.add_argument(
        "--subtract-bonus",
        type=float,
        default=0.0,  # was 1.0 — see audit note
        help="Subtract this from raw SGLang AL_mean. Default 0.0 (audit "
        "2026-05-11): empirical cross-check shows raw SGLang accept_length ≈ "
        "trainer simulated_acc_len in this codebase, so no subtraction needed. "
        "Pass 1.0 to restore old (incorrect) behavior.",
    )
    args = ap.parse_args()

    timeline = load_csv(args.timeline_csv)
    frozen = load_csv(args.frozen_csv)

    if not timeline or not frozen:
        print("FATAL: empty timeline or frozen-eval csv", file=sys.stderr)
        return 1

    # iter_name → t_unix (one timestamp per snapshot, taken from the first
    # frozen-eval row that mentions it).
    iter_t_unix: dict[str, float] = {}
    for r in frozen:
        try:
            t = float(r["t_unix"])
        except (TypeError, ValueError, KeyError):
            continue
        iter_t_unix.setdefault(r["iter_name"], t)

    # Walk timeline in order, count occurrences per domain → synthetic round.
    # seg_window[(synthetic_round, domain)] = (t0, t1)
    # seg_src[(synthetic_round, domain)]    = "round1" / "round2"  (prompt-path origin)
    seg_window: dict[tuple[int, str], tuple[float, float]] = {}
    seg_src: dict[tuple[int, str], str] = {}
    occ_count: dict[str, int] = defaultdict(int)
    for row in timeline:
        try:
            seg = row["segment"]  # "round1/math"
            t0 = float(row["start_unix"])
            t1 = float(row["end_unix"])
        except (KeyError, ValueError):
            continue
        m = re.match(r"round(\d+)/(.+)", seg)
        if not m:
            continue
        src = f"round{m.group(1)}"
        dom = m.group(2)
        occ_count[dom] += 1
        r = occ_count[dom]
        seg_window[(r, dom)] = (t0, t1)
        seg_src[(r, dom)] = src

    # Group frozen-eval AL by (iter_name, eval_domain), averaging reps later.
    # Subtract --subtract-bonus so script always operates in trainer floor=0.
    frozen_iter_eval: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in frozen:
        try:
            al = float(r["AL_mean"]) - args.subtract_bonus
        except (TypeError, ValueError):
            continue
        frozen_iter_eval[(r["iter_name"], r["eval"])].append(al)

    # Static baselines (optional). Same subtract policy.
    baselines: dict[str, dict[str, float]] = defaultdict(dict)
    if args.baseline_static_csv and args.baseline_static_csv.exists():
        for r in load_csv(args.baseline_static_csv):
            ckpt = r.get("ckpt", "")
            try:
                baselines[ckpt][r["eval"]] = float(r["AL_mean"]) - args.subtract_bonus
            except (KeyError, ValueError):
                pass

    rounds = list(range(1, args.max_rounds + 1))

    def als_in(window: tuple[float, float], dom: str) -> list[tuple[str, float]]:
        t0, t1 = window
        out: list[tuple[str, float]] = []
        for it_name, t in iter_t_unix.items():
            if not (t0 <= t <= t1):
                continue
            vals = frozen_iter_eval.get((it_name, dom), [])
            if vals:
                out.append((it_name, mean(vals)))
        out.sort(key=lambda x: iter_step(x[0]))
        return out

    md: list[str] = [
        "# Forgetting metrics (4-round)",
        "",
        f"Source frozen csv: `{args.frozen_csv}`",
        f"Timeline: `{args.timeline_csv}`",
        f"Anchor domain (excluded from aggregate CI): `{args.anchor_domain}`",
        "",
    ]

    # Segment occurrence map (which prompt-path each slot pulled from).
    md += [
        "## Segment occurrence map",
        "",
        "Each cell shows which prompt-path file (`round1/` or `round2/`) the "
        "Rth occurrence of the domain pulled from. A domain whose row is "
        "constant across columns is **anchored** — same prompts every round.",
        "",
        "| domain | " + " | ".join(f"R{r} src" for r in rounds) + " |",
        "|---|" + "|".join(["---"] * len(rounds)) + "|",
    ]
    for d in args.domains:
        cells = [seg_src.get((r, d), "—") for r in rounds]
        md.append(f"| {d} | " + " | ".join(cells) + " |")
    md.append("")

    # Per-round peak/end/return table.
    summary: dict[str, dict[str, float]] = {}
    md += [
        "## Per-round peak / end / return (AL on each domain's own eval)",
        "",
        "| domain | "
        + " | ".join(
            sum(
                (
                    [f"peak_R{r}", f"end_R{r}"] + ([f"return_R{r}"] if r > 1 else [])
                    for r in rounds
                ),
                [],
            )
        )
        + " |",
    ]
    md.append(
        "|---|" + "|".join(["---:"] * sum(3 if r > 1 else 2 for r in rounds)) + "|"
    )

    for d in args.domains:
        per_round: dict[int, dict[str, float]] = {}
        any_data = False
        for r in rounds:
            win = seg_window.get((r, d))
            if not win:
                continue
            series = als_in(win, d)
            if not series:
                continue
            any_data = True
            peak_r = max(v for _, v in series)
            end_r = series[-1][1]
            return_r = series[0][1]
            per_round[r] = dict(peak=peak_r, end=end_r, ret=return_r)
        if not any_data:
            continue
        cells: list[str] = []
        for r in rounds:
            pr = per_round.get(r, {})
            cells.append(f"{pr.get('peak', float('nan')):.3f}")
            cells.append(f"{pr.get('end', float('nan')):.3f}")
            if r > 1:
                cells.append(f"{pr.get('ret', float('nan')):.3f}")
        md.append(f"| {d} | " + " | ".join(cells) + " |")
        flat: dict[str, float] = {}
        for r in rounds:
            pr = per_round.get(r)
            if not pr:
                continue
            flat[f"peak_R{r}"] = pr["peak"]
            flat[f"end_R{r}"] = pr["end"]
            if r > 1:
                flat[f"return_R{r}"] = pr["ret"]
        summary[d] = flat
    md.append("")

    # Cross-round forgetting + recovery.
    md += [
        "## Cross-round forgetting & recovery",
        "",
        "- `forgetting_R1→Rr` = peak_R1 − return_Rr (positive → AL on D dropped between rounds)",
        "- `recovery_Rr` = peak_Rr − return_Rr (positive → re-training climbed back up)",
        "- `cumulative_recovery` = peak_R4 − return_R2 (does the model keep climbing late?)",
        "",
        "| domain | "
        + " | ".join(
            [f"f_R1→R{r}" for r in rounds if r > 1]
            + [f"rec_R{r}" for r in rounds if r > 1]
            + ["cum_rec"]
        )
        + " |",
    ]
    md.append("|---|" + "|".join(["---:"] * (2 * (len(rounds) - 1) + 1)) + "|")

    cross: dict[str, dict[str, float]] = {}
    for d, flat in summary.items():
        peak_r1 = flat.get("peak_R1", float("nan"))
        cells: list[str] = []
        f_vals: dict[int, float] = {}
        rec_vals: dict[int, float] = {}
        for r in rounds:
            if r == 1:
                continue
            ret_r = flat.get(f"return_R{r}", float("nan"))
            peak_r = flat.get(f"peak_R{r}", float("nan"))
            f_r = peak_r1 - ret_r
            rec_r = peak_r - ret_r
            f_vals[r] = f_r
            rec_vals[r] = rec_r
        for r in rounds:
            if r == 1:
                continue
            cells.append(f"{f_vals.get(r, float('nan')):+.3f}")
        for r in rounds:
            if r == 1:
                continue
            cells.append(f"{rec_vals.get(r, float('nan')):+.3f}")
        peak_r4 = flat.get(f"peak_R{rounds[-1]}", float("nan"))
        ret_r2 = flat.get("return_R2", float("nan"))
        cum_rec = peak_r4 - ret_r2
        cells.append(f"{cum_rec:+.3f}")
        md.append(f"| {d} | " + " | ".join(cells) + " |")
        cross[d] = dict(
            forgetting=f_vals, recovery=rec_vals, cumulative_recovery=cum_rec
        )
    md.append("")

    # Aggregate bootstrap CI across non-anchor domains.
    md += [f"## Aggregate (across non-`{args.anchor_domain}` domains)", ""]
    non_anchor = [d for d in cross if d != args.anchor_domain]
    if not non_anchor:
        md.append("_no non-anchor domains with data; skipping aggregate CI_")
    else:
        for r in rounds:
            if r == 1:
                continue
            label = f"forgetting_R1→R{r}"
            vals = [cross[d]["forgetting"].get(r, float("nan")) for d in non_anchor]
            vals = [v for v in vals if v == v]  # drop NaN
            if not vals:
                continue
            m, lo, hi = bootstrap_ci(vals, n_boot=args.bootstrap)
            md.append(
                f"- **{label}**: mean={m:+.3f}  95% CI=[{lo:+.3f}, {hi:+.3f}]  (n={len(vals)})"
            )
        for r in rounds:
            if r == 1:
                continue
            label = f"recovery_R{r}"
            vals = [cross[d]["recovery"].get(r, float("nan")) for d in non_anchor]
            vals = [v for v in vals if v == v]
            if not vals:
                continue
            m, lo, hi = bootstrap_ci(vals, n_boot=args.bootstrap)
            md.append(
                f"- **{label}**: mean={m:+.3f}  95% CI=[{lo:+.3f}, {hi:+.3f}]  (n={len(vals)})"
            )
        cum_vals = [cross[d]["cumulative_recovery"] for d in non_anchor]
        cum_vals = [v for v in cum_vals if v == v]
        if cum_vals:
            m, lo, hi = bootstrap_ci(cum_vals, n_boot=args.bootstrap)
            md.append(
                f"- **cumulative_recovery (peak_R4 − return_R2)**: mean={m:+.3f}  "
                f"95% CI=[{lo:+.3f}, {hi:+.3f}]  (n={len(cum_vals)})"
            )
    md.append("")

    # Anchor-domain section (code).
    md += [
        f"## Anchor domain (`{args.anchor_domain}`) — saturation, not generalization",
        "",
        f"All 4 occurrences of `{args.anchor_domain}` in this run read the SAME prompt file. "
        f"`peak_{args.anchor_domain}_Rr` for r > 1 therefore measures how much AL the draft "
        "extracts from re-exposure to identical prompts — over-fit / saturation, **not** "
        "generalization to fresh code data. Compare to non-anchor domains' `recovery_Rr` "
        "for an apples-to-apples view of whether re-exposure to **the same domain with new "
        "prompts** yields a similar climb.",
        "",
    ]
    if args.anchor_domain in summary:
        flat = summary[args.anchor_domain]
        cur = cross.get(args.anchor_domain, {})
        rows = ["| metric | value |", "|---|---:|"]
        for r in rounds:
            v = flat.get(f"peak_R{r}")
            if v is not None:
                rows.append(f"| peak_R{r} | {v:.3f} |")
        for r in rounds:
            if r == 1:
                continue
            v = flat.get(f"return_R{r}")
            if v is not None:
                rows.append(f"| return_R{r} | {v:.3f} |")
        for r in rounds:
            if r == 1:
                continue
            v = cur.get("recovery", {}).get(r)
            if v is not None and v == v:
                rows.append(f"| recovery_R{r} (same prompts) | {v:+.3f} |")
        rows.append(
            f"| cumulative_recovery | {cur.get('cumulative_recovery', float('nan')):+.3f} |"
        )
        md += rows
    md.append("")

    # Optional baseline overlays.
    if baselines:
        md += ["## Baseline overlays", ""]
        for ckpt, evals in baselines.items():
            md.append(f"### {ckpt}")
            for d in args.domains:
                v = evals.get(d)
                if v is None:
                    continue
                md.append(f"- {d}: AL_mean={v:.3f}")
            md.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md))
    print(f"Wrote {args.out}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
