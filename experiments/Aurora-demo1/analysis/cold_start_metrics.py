#!/usr/bin/env python3
"""Compute the three pre-registered statistical judgments and emit cold_start_summary.md.

Judgments:
  1. T_catchup           — wall_clock_min when Exp-A first reaches mean(Exp-B[t<10min])
  2. ceiling_gap         — mean(Exp-B[t>180]) - mean(Exp-C[t>60]),  bootstrap 95% CI
  3. init_importance     — mean(Exp-B end) - mean(Exp-A end),       bootstrap 95% CI

Also emits the N=2 trigger flag: if init_importance |delta| < 0.15, recommend N=2 expansion.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

PRIMARY_EVAL = "math500"
END_WINDOW_MIN = 60   # for "end" we look at last 60 min of run
B_WARMUP_END_MIN = 10 # mean(Exp-B[t<10min]) defines the warm-start anchor


def load(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.open()))
    cleaned = []
    for r in rows:
        if r.get("eval") != PRIMARY_EVAL:
            continue
        try:
            r["wall_clock_min"] = float(r["wall_clock_min"])
            r["AL_mean"] = float(r["AL_mean"])
        except (TypeError, ValueError):
            continue
        cleaned.append(r)
    return cleaned


def filter_run(rows: list[dict], base: str) -> list[dict]:
    return [r for r in rows if r.get("base_run") == base]


def vals_in_window(rows: list[dict], t_lo: float | None, t_hi: float | None) -> list[float]:
    out = []
    for r in rows:
        t = r["wall_clock_min"]
        if t_lo is not None and t < t_lo:
            continue
        if t_hi is not None and t > t_hi:
            continue
        out.append(r["AL_mean"])
    return out


def bootstrap_diff_ci(a: list[float], b: list[float], n_boot: int, alpha: float) -> tuple[float, float, float]:
    """Returns (point_diff, lo, hi) for bootstrap of mean(a) - mean(b)."""
    rng = np.random.default_rng(42)
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    if a_arr.size == 0 or b_arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    boot = (
        rng.choice(a_arr, size=(n_boot, a_arr.size), replace=True).mean(axis=1)
        - rng.choice(b_arr, size=(n_boot, b_arr.size), replace=True).mean(axis=1)
    )
    point = float(a_arr.mean() - b_arr.mean())
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def t_catchup(unseen_rows: list[dict], target_al: float) -> float | None:
    """First wall_clock_min where Exp-A AL >= target."""
    sorted_rows = sorted(unseen_rows, key=lambda r: r["wall_clock_min"])
    for r in sorted_rows:
        if r["AL_mean"] >= target_al:
            return r["wall_clock_min"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--check-n2-trigger", action="store_true",
                    help="Emit machine-readable trigger flag at end of report")
    args = ap.parse_args()

    rows = load(args.csv)
    A = filter_run(rows, "unseen")
    B = filter_run(rows, "included")
    C = filter_run(rows, "oracle")

    md_lines: list[str] = []
    md_lines.append("# Cold-start summary")
    md_lines.append("")
    md_lines.append(f"Source: `{args.csv}`")
    md_lines.append(f"Primary eval: `{PRIMARY_EVAL}` @ spec config (1,5,1,6)")
    md_lines.append(f"Bootstrap iterations: {args.bootstrap}, alpha={args.alpha}")
    md_lines.append("")

    if not (A and B and C):
        md_lines.append("**WARN**: missing data for one or more runs; cannot compute all judgments.")
        md_lines.append(f"  unseen rows: {len(A)}  included rows: {len(B)}  oracle rows: {len(C)}")

    # 1. T_catchup
    target = mean(vals_in_window(B, None, B_WARMUP_END_MIN)) if B else float("nan")
    md_lines.append("## 1. T_catchup (cold-start speed)")
    md_lines.append(f"- Target AL = mean(Run-Included[t<{B_WARMUP_END_MIN}min]) = **{target:.3f}**")
    if A and not (target != target):  # NaN check
        tc = t_catchup(A, target)
        if tc is None:
            last_t = max(r["wall_clock_min"] for r in A)
            md_lines.append(f"- **Run-Unseen never reached target within {last_t:.1f} min.**")
        else:
            md_lines.append(f"- Run-Unseen reached target at wall_clock={tc:.1f} min")
    md_lines.append("")

    # 2. ceiling_gap
    md_lines.append("## 2. ceiling_gap (online ceiling vs specialist init)")
    if B and C:
        b_max = max(r["wall_clock_min"] for r in B)
        c_max = max(r["wall_clock_min"] for r in C)
        b_end = vals_in_window(B, b_max - END_WINDOW_MIN, None)
        c_end = vals_in_window(C, c_max - END_WINDOW_MIN, None)
        diff, lo, hi = bootstrap_diff_ci(b_end, c_end, args.bootstrap, args.alpha)
        md_lines.append(f"- mean(Run-Included end window [{b_max - END_WINDOW_MIN:.1f}-{b_max:.1f}min]) - "
                        f"mean(Run-Oracle end window [{c_max - END_WINDOW_MIN:.1f}-{c_max:.1f}min])")
        md_lines.append(f"- **diff = {diff:+.3f}** (95% CI = [{lo:+.3f}, {hi:+.3f}])")
        if lo > 0:
            md_lines.append("- CI > 0: Included end **above** Oracle end (online RL helped beyond specialist).")
        elif hi < 0:
            md_lines.append("- CI < 0: Included end **below** Oracle end (specialist init wins; online ceiling capped).")
        else:
            md_lines.append("- CI crosses 0: ceiling **indistinguishable** between online and specialist init.")
    md_lines.append("")

    # 3. init_importance
    md_lines.append("## 3. init_importance (does init still matter at end?)")
    init_diff = float("nan")
    if A and B:
        a_max = max(r["wall_clock_min"] for r in A)
        b_max = max(r["wall_clock_min"] for r in B)
        a_end = vals_in_window(A, a_max - END_WINDOW_MIN, None)
        b_end = vals_in_window(B, b_max - END_WINDOW_MIN, None)
        diff, lo, hi = bootstrap_diff_ci(b_end, a_end, args.bootstrap, args.alpha)
        init_diff = diff
        md_lines.append(f"- mean(Run-Included end) - mean(Run-Unseen end)")
        md_lines.append(f"- **diff = {diff:+.3f}** (95% CI = [{lo:+.3f}, {hi:+.3f}])")
        if lo > 0:
            md_lines.append("- CI > 0: init draft **still matters** at end-of-run; online RL did not erase the gap.")
        elif hi < 0:
            md_lines.append("- CI < 0: chat-init Aurora ended above mixed-init (surprising; investigate).")
        else:
            md_lines.append("- CI crosses 0: init effect **erased** by online RL.")
    md_lines.append("")

    # 4. N=2 trigger
    md_lines.append("## 4. N=2 trigger check")
    if init_diff != init_diff:
        md_lines.append("- N/A (insufficient data).")
        n2_flag = "UNKNOWN"
    elif abs(init_diff) < 0.15:
        md_lines.append(f"- |init_importance diff| = {abs(init_diff):.3f} < 0.15 → **TRIGGER N=2**.")
        md_lines.append("  Recommended: rerun unseen + included with seed=1337 to halve noise.")
        n2_flag = "TRIGGER"
    else:
        md_lines.append(f"- |init_importance diff| = {abs(init_diff):.3f} >= 0.15 → N=1 sufficient.")
        n2_flag = "N1_SUFFICIENT"

    md_lines.append("")
    md_lines.append(f"<!-- machine-readable: N2_TRIGGER={n2_flag} -->")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md_lines))
    print(f"Wrote {args.out}")
    print(f"N2 flag: {n2_flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
