#!/usr/bin/env python3
"""Phase 5: Scylla-style log-linear fit on the PER_SEGMENT axis.

Question: does the log-linear acceptance-rate scaling law from
"Scaling Laws for Speculative Decoding" (Liao/Yan et al., arxiv:2505.07858),
established in offline-shuffle pretraining, extend to online sequential
domain training? Or does forgetting/under-training break it at small
PER_SEGMENT?

Method:
  - For each PER_SEGMENT point (typically 1K, 8K, 24K), load the run's
    end-of-segment AL (R2 only — R1 is the "first exposure", R2 is the
    informative steady-state).
  - Fit a per-domain log-linear model: end_AL_R2 = a + b * log10(PER_SEGMENT).
  - Compute residuals; flag any point > 2σ off the line as a regime break.

Outputs (under <out>/):
  - 06_scylla_per_segment_fit.png: 5 panels (one per domain), each plotting
    the 3 points + fitted line + residual annotation.
  - 06_scylla_summary.txt: per-domain (a, b, R^2, residuals) + verdict.

Usage:
  python analysis/scylla_per_segment_fit.py \\
      --runs phase4_extreme_seed42_seed42=1000 \\
             phase4_mid_seed42_seed42=8000 \\
             sequential_seed42=24000 \\
      --out experiments/Aurora-demo1/figures/phase5_scylla_fit
"""

from __future__ import annotations

import argparse
import csv
import datetime
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#1f77b4",
    "code": "#ff7f0e",
    "commonsense": "#2ca02c",
    "finance": "#d62728",
    "chat": "#9467bd",
}


def setup_style():
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 9,
            "legend.frameon": False,
        }
    )


_TS_PATTERNS = [
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})[.,](\d+)\]?"),
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})()\]?"),
]


def _parse_line_ts(line):
    for pat in _TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        date_s, time_s, frac_s = m.group(1), m.group(2), m.group(3)
        try:
            dt = datetime.datetime.strptime(f"{date_s} {time_s}", "%Y-%m-%d %H:%M:%S")
            if frac_s:
                dt = dt + datetime.timedelta(milliseconds=int(frac_s.ljust(3, "0")[:3]))
            return dt.timestamp()
        except ValueError:
            continue
    return None


def find_backup(run_tag, exp_dir=Path("experiments/Aurora-demo1")):
    cands = sorted((exp_dir / "results").glob(f"{run_tag}_FINAL_*"))
    if not cands:
        sys.exit(f"FATAL: no backup dir for {run_tag} under {exp_dir}/results/")
    return cands[-1]


def parse_acc_len_with_ts(tsv_path):
    acc_lens, step_ts = [], []
    n_with_ts = 0
    with open(tsv_path) as f:
        for line in f:
            m = re.search(r"acc_len=([\d.]+)", line)
            if not m:
                continue
            acc_lens.append(float(m.group(1)))
            ts = _parse_line_ts(line)
            step_ts.append(ts if ts is not None else float("nan"))
            if ts is not None:
                n_with_ts += 1
    acc_lens = np.array(acc_lens)
    step_ts = np.array(step_ts, dtype=float)
    if n_with_ts < 0.95 * len(acc_lens):
        sys.exit(
            f"FATAL: timestamps missing on > 5% of lines in {tsv_path}; "
            "regenerate the TSV with `grep -E ... | nl` (no -o flag)"
        )
    if np.isnan(step_ts).any():
        last = step_ts[~np.isnan(step_ts)][0]
        for i in range(len(step_ts)):
            if np.isnan(step_ts[i]):
                step_ts[i] = last
            else:
                last = step_ts[i]
    # Dedupe rank-duplicated rows from DP=2.
    _, uniq_idx = np.unique(step_ts, return_index=True)
    uniq_idx.sort()
    return acc_lens[uniq_idx], step_ts[uniq_idx]


def load_segments(timeline_csv):
    """Filter exit_code != 0 to skip RESUME stale rows (Phase 7 codetwice 85091→85092)."""
    rows = list(csv.DictReader(open(timeline_csv)))
    return [
        (r["segment"], int(r["start_unix"]), int(r["end_unix"]))
        for r in rows
        if not (r.get("exit_code") or "").strip()
        or (r.get("exit_code") or "").strip() == "0"
    ]


def end_AL_R2_per_domain(bdir):
    """Mean end_AL of each round-2 domain segment (last 15% of segment time,
    skip last 5% transition margin).
    """
    acc_lens, step_ts = parse_acc_len_with_ts(bdir / "acc_len_per_step.tsv")
    segs = load_segments(bdir / "traffic_timeline.csv")
    out = {}
    for i, (seg, t0, t1) in enumerate(segs):
        if not seg.startswith("round2/"):
            continue
        domain = seg.split("/")[-1]
        dt = max(t1 - t0, 1)
        win_end_t = t1 - 0.05 * dt
        win_start_t = win_end_t - 0.15 * dt
        mask = (step_ts >= win_start_t) & (step_ts <= win_end_t)
        if mask.any():
            out[domain] = float(acc_lens[mask].mean())
        else:
            in_seg = (step_ts >= t0) & (step_ts <= t1)
            out[domain] = (
                float(acc_lens[in_seg].mean()) if in_seg.any() else float("nan")
            )
    return out


def loglinear_fit(xs, ys):
    """Fit y = a + b * log10(x); return (a, b, r2, predicted_ys, residuals)."""
    log_x = np.log10(xs)
    if len(xs) < 2:
        return None
    A = np.vstack([log_x, np.ones_like(log_x)]).T
    (b, a), *_ = np.linalg.lstsq(A, ys, rcond=None)
    pred = a + b * log_x
    ss_res = ((ys - pred) ** 2).sum()
    ss_tot = ((ys - ys.mean()) ** 2).sum() if len(ys) > 1 else 1.0
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return a, b, r2, pred, ys - pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="run_tag=PER_SEGMENT entries, e.g. "
        "phase4_extreme_seed42=1000 phase4_mid_seed42=8000 "
        "sequential_seed42=24000",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/Aurora-demo1/figures/phase5_scylla_fit"),
    )
    ap.add_argument(
        "--break-threshold-sigma",
        type=float,
        default=2.0,
        help="If a point's residual / RMS-residual > this, "
        "flag it as a regime break.",
    )
    args = ap.parse_args()

    runs = []
    for entry in args.runs:
        if "=" not in entry:
            sys.exit(f"FATAL: --runs entry must be 'tag=PER_SEGMENT', got: {entry}")
        tag, per_seg = entry.split("=", 1)
        runs.append((tag.strip(), int(per_seg.strip())))
    runs.sort(key=lambda r: r[1])
    if len(runs) < 2:
        sys.exit("FATAL: need >= 2 runs to fit a line")

    print("Loading runs:")
    end_R2 = {tag: end_AL_R2_per_domain(find_backup(tag)) for tag, _ in runs}
    for tag, per_seg in runs:
        domvals = ", ".join(
            f"{d}={end_R2[tag].get(d, float('nan')):.3f}" for d in DOMAINS
        )
        print(f"  PER_SEGMENT={per_seg:>6d}  {tag:35s}  {domvals}")

    setup_style()
    args.out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
    summary_lines = ["=== Phase 5: Scylla data-axis log-linear fit ===\n"]
    summary_lines.append(f"Runs (sorted by PER_SEGMENT): {[(t, p) for t, p in runs]}\n")
    summary_lines.append(f"Fit: end_AL_R2 = a + b * log10(PER_SEGMENT)\n\n")

    fit_table = [
        ["domain", "a", "b", "R^2"] + [f"resid@{p}" for _, p in runs] + ["verdict"]
    ]
    for ax, dom in zip(axes, DOMAINS):
        xs = np.array([per_seg for _, per_seg in runs], dtype=float)
        ys = np.array([end_R2[tag].get(dom, float("nan")) for tag, _ in runs])
        if np.isnan(ys).any():
            ax.set_title(f"{dom}\n(missing data)", color="gray")
            continue
        a, b, r2, pred, resid = loglinear_fit(xs, ys)
        rms = float(np.sqrt((resid**2).mean())) if len(resid) > 1 else 0.0

        # Plot
        color = DOMAIN_COLORS[dom]
        log_xs = np.log10(xs)
        # Smooth fit line across the x range
        log_xs_fit = np.linspace(log_xs.min() - 0.1, log_xs.max() + 0.1, 50)
        ys_fit = a + b * log_xs_fit
        ax.plot(
            10**log_xs_fit,
            ys_fit,
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=f"fit: y = {a:.2f} + {b:.2f}·log₁₀(x)",
        )
        ax.scatter(
            xs,
            ys,
            color=color,
            s=80,
            edgecolors="black",
            linewidth=1,
            zorder=5,
            label=f"data (R²={r2:.3f})",
        )
        for x, y, r in zip(xs, ys, resid):
            ax.annotate(
                f"  Δ={r:+.2f}",
                (x, y),
                fontsize=8,
                color="black" if abs(r) <= args.break_threshold_sigma * rms else "red",
            )
        ax.set_xscale("log")
        ax.set_xlabel("PER_SEGMENT (samples per segment, log scale)")
        if ax is axes[0]:
            ax.set_ylabel("end_AL_R2")
        ax.set_title(dom, color=color, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8)
        ax.axhline(y=1.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

        # Verdict per domain: any point > N*sigma off the line?
        broken = [
            (p, r)
            for (_, p), r in zip(runs, resid)
            if rms > 0 and abs(r) > args.break_threshold_sigma * rms
        ]
        verdict = (
            "LOG-LINEAR HOLDS"
            if not broken
            else f"BREAK at PER_SEGMENT={broken[0][0]} (resid={broken[0][1]:+.2f}, rms={rms:.2f})"
        )
        fit_table.append(
            [dom, f"{a:.3f}", f"{b:.3f}", f"{r2:.3f}"]
            + [f"{r:+.3f}" for r in resid]
            + [verdict]
        )

    fig.suptitle(
        "Phase 5 — Scylla data-axis: end_AL_R2 vs log₁₀(PER_SEGMENT)\n"
        "(does Scylla's offline-shuffle log-linear extend to online sequential?)",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    out_png = args.out / "06_scylla_per_segment_fit.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"\n  -> {out_png}")

    # Summary text
    summary_lines.append(
        "{:12s}  {:>7s}  {:>7s}  {:>7s}  ".format(*fit_table[0][:4])
        + "  ".join(f"{c:>10s}" for c in fit_table[0][4:-1])
        + f"  {fit_table[0][-1]}\n"
    )
    for row in fit_table[1:]:
        summary_lines.append(
            "{:12s}  {:>7s}  {:>7s}  {:>7s}  ".format(*row[:4])
            + "  ".join(f"{c:>10s}" for c in row[4:-1])
            + f"  {row[-1]}\n"
        )
    out_txt = args.out / "06_scylla_summary.txt"
    out_txt.write_text("".join(summary_lines))
    print(f"  -> {out_txt}")
    print("\n" + out_txt.read_text())


if __name__ == "__main__":
    raise SystemExit(main())
