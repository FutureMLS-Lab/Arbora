#!/usr/bin/env python3
"""Compare multiple Phase 3 sequential runs (e.g., sequential vs shuffled vs seed-replication).

Auto-locates each run's data:
  1. If `results/{run_name}_FINAL_*/acc_len_per_step.tsv` exists, use that backup.
  2. Otherwise, read raw acc_len from `logs/aurora_{run_name}_*.log` directly.
Timeline always comes from `results/{run_name}/traffic_timeline.csv`.

Step-to-segment mapping uses each step's TIMESTAMP from the trainer log when
available (TSV regenerated with `grep -E ... | nl`, NOT `grep -oE`). Falls
back to a global-rate mapping with a warning otherwise — that path is
APPROXIMATE because trainer step rate is non-uniform across domains.

Usage:
    python compare_runs.py
    python compare_runs.py --runs sequential_seed42 shuffled_seed42 sequential_seed43
"""
import argparse
import csv
import datetime
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
SEGMENTS = [f"round{r}/{d}" for r in (1, 2) for d in DOMAINS]


def setup_style():
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 11,
            "legend.frameon": False,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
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


def find_run_data(run_name, exp_dir=Path("experiments/Aurora-demo1")):
    """Returns (acc_len_source, timeline_csv) or (None, None) if missing.

    Search priority:
      1. _FINAL_<timestamp> backup dir tsv (preferred — frozen reproducible)
      2. Live results/<run>/acc_len_per_step.tsv (Phase 7 lesson: trainer log
         file is shared across run restarts and accumulates across runs sharing
         the same run_tag, so post-truncated tsv is the canonical source for
         single-run analysis. See README §10.5 bug 8.)
      3. Trainer log file (last fallback)
    """
    backups = sorted((exp_dir / "results").glob(f"{run_name}_FINAL_*"))
    if backups:
        bdir = backups[-1]
        tsv = bdir / "acc_len_per_step.tsv"
        tl = bdir / "traffic_timeline.csv"
        if tsv.exists() and tl.exists():
            return tsv, tl
    live = exp_dir / "results" / run_name
    tl_live = live / "traffic_timeline.csv"
    if not tl_live.exists():
        return None, None
    # Prefer live tsv if present — it's the canonical truncated/curated source.
    tsv_live = live / "acc_len_per_step.tsv"
    if tsv_live.exists():
        return tsv_live, tl_live
    log_pattern = f"aurora_{run_name}_*.log"
    logs = sorted((exp_dir / "logs").glob(log_pattern))
    if logs:
        return logs[-1], tl_live
    return None, None


def parse_acc_len(source):
    """Extract (acc, acc_len, step_ts_or_None) from .tsv or aurora trainer .log."""
    accs, acc_lens, step_ts = [], [], []
    n_with_ts = 0
    with open(source) as f:
        for line in f:
            m = re.search(r"acc=([\d.]+),\s*acc_len=([\d.]+)", line)
            if m:
                accs.append(float(m.group(1)))
                acc_lens.append(float(m.group(2)))
                ts = _parse_line_ts(line)
                step_ts.append(ts if ts is not None else float("nan"))
                if ts is not None:
                    n_with_ts += 1
    accs_arr = np.array(accs)
    acc_lens_arr = np.array(acc_lens)
    have_ts = len(acc_lens) > 0 and n_with_ts >= int(0.95 * len(acc_lens))
    if not have_ts:
        return accs_arr, acc_lens_arr, None
    step_ts_arr = np.array(step_ts, dtype=float)
    if np.isnan(step_ts_arr).any():
        last = step_ts_arr[~np.isnan(step_ts_arr)][0]
        for i in range(len(step_ts_arr)):
            if np.isnan(step_ts_arr[i]):
                step_ts_arr[i] = last
            else:
                last = step_ts_arr[i]
    # Dedupe rank-duplicated entries (DP=2 emits same step twice).
    _, uniq_idx = np.unique(step_ts_arr, return_index=True)
    uniq_idx.sort()
    if len(uniq_idx) < len(step_ts_arr):
        step_ts_arr = step_ts_arr[uniq_idx]
        acc_lens_arr = acc_lens_arr[uniq_idx]
        accs_arr = accs_arr[uniq_idx]
    return accs_arr, acc_lens_arr, step_ts_arr


def parse_seg_ranges(timeline_csv, total_steps, step_ts=None):
    """Map traffic segments to step index ranges.

    With step_ts: exact per-step timestamp lookup against [start_unix, end_unix].
    Without: legacy global-average step rate (APPROXIMATE; emits warning at
    call site).
    """
    rows = list(csv.DictReader(open(timeline_csv)))
    if not rows:
        return [], 0, []
    segs = [(r["segment"], int(r["start_unix"]), int(r["end_unix"])) for r in rows]
    total_s = segs[-1][2] - segs[0][1]
    if total_s <= 0:
        return [], 0, segs
    if step_ts is not None:
        ranges = []
        for _, t0, t1 in segs:
            in_seg = np.where((step_ts >= t0) & (step_ts <= t1))[0]
            if len(in_seg) == 0:
                ranges.append((0, 0))
            else:
                ranges.append((int(in_seg[0]), int(in_seg[-1]) + 1))
        return ranges, total_s, segs
    sec_per_step = total_s / max(total_steps, 1)
    ranges = []
    for _, st, et in segs:
        s0 = int((st - segs[0][1]) / sec_per_step)
        s1 = int((et - segs[0][1]) / sec_per_step)
        ranges.append((s0, min(s1, total_steps)))
    return ranges, total_s, segs


def end_of_segment(acc_lens, ranges, frac=0.10, step_ts=None, segs=None):
    """Mean acc_len in last `frac` of segment time (or last `frac` of steps if
    no timestamps). Skips a 5% trailing margin to avoid the buffer-drain
    transition into the next domain.
    """
    ends = []
    for i, (s0, s1) in enumerate(ranges):
        n = s1 - s0
        if n <= 0:
            ends.append(0.0)
            continue
        if step_ts is not None and segs is not None:
            t0, t1 = segs[i][1], segs[i][2]
            dt = max(t1 - t0, 1)
            win_end_t = t1 - 0.05 * dt
            win_start_t = win_end_t - max(frac, 0.05) * dt
            seg_ts = step_ts[s0:s1]
            mask = (seg_ts >= win_start_t) & (seg_ts <= win_end_t)
            tail = acc_lens[s0:s1][mask]
        else:
            tail = acc_lens[s1 - max(int(n * frac), 50) : s1]
        ends.append(tail.mean() if len(tail) else 0.0)
    return np.array(ends)


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def load_run(run_name):
    src, tl = find_run_data(run_name)
    if src is None:
        print(f"  [SKIP] {run_name}: no data found")
        return None
    print(f"  [LOAD] {run_name}  source={src.name}  timeline={tl.name}")
    accs, acc_lens, step_ts = parse_acc_len(src)
    if len(acc_lens) == 0:
        print(f"    no acc_len entries in {src}")
        return None
    if step_ts is None:
        print(f"    WARN: no timestamps in {src.name}; segment mapping is APPROXIMATE.")
    ranges, total_s, segs = parse_seg_ranges(tl, len(acc_lens), step_ts=step_ts)
    if not ranges:
        print(f"    timeline empty or invalid")
        return None
    end_AL = end_of_segment(acc_lens, ranges, step_ts=step_ts, segs=segs)
    return {
        "name": run_name,
        "acc_lens": acc_lens,
        "ranges": ranges,
        "end_AL": end_AL,
        "total_steps": len(acc_lens),
        "total_s": total_s,
        "have_ts": step_ts is not None,
    }


# ============== FIGURES ==============


def fig_endAL_grouped(runs, out):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    n = len(runs)
    w = 0.8 / n
    palette = ["#5f9ea0", "#d4a017", "#9b59b6", "#e74c3c"][:n]
    x = np.arange(10)
    for i, r in enumerate(runs):
        bars = ax.bar(
            x + (i - (n - 1) / 2) * w,
            r["end_AL"],
            w,
            label=r["name"],
            color=palette[i],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
        )
        for j, val in enumerate(r["end_AL"]):
            ax.text(
                x[j] + (i - (n - 1) / 2) * w,
                val + 0.03,
                f"{val:.2f}",
                ha="center",
                fontsize=8,
            )
    ax.axvline(4.5, color="#1a73e8", linestyle="-", alpha=0.40, linewidth=1.5)
    ax.text(
        4.5,
        ax.get_ylim()[1] * 0.96,
        "← Round 1 | Round 2 →",
        color="#1a73e8",
        fontsize=11,
        fontweight="bold",
        ha="center",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("/", "\n") for s in SEGMENTS], fontsize=9)
    ax.set_ylabel("End-of-segment acc_len (last 10% steps)")
    ax.set_title("End-of-Segment acc_len Across Runs (n=10 segments per run)")
    ax.legend(loc="upper right")
    plt.savefig(out / "01_endAL_per_segment_grouped.png")
    plt.close()


def fig_trajectories_overlay(runs, out):
    """Cross-seed trajectory overlay, using mean + min/max envelope per condition.

    Same rationale as fig_trajectories_with_shading: seed42/seed43 lines on
    the same condition overlap visually, so plotting them as 4 separate
    lines produces a legend that doesn't match the plot. Group by condition
    prefix; plot mean + envelope band.
    """
    fig, ax = plt.subplots(figsize=(15, 5.5))
    cond_color = {"sequential": "#c0392b", "shuffled": "#1f77b4"}
    cond_runs: dict[str, list[dict]] = {"sequential": [], "shuffled": []}
    other = []
    for r in runs:
        if r["name"].startswith("sequential"):
            cond_runs["sequential"].append(r)
        elif r["name"].startswith("shuffled"):
            cond_runs["shuffled"].append(r)
        else:
            other.append(r)
    for cond in ("sequential", "shuffled"):
        rs = cond_runs[cond]
        if not rs:
            continue
        x_grid = np.linspace(0.0, 1.0, 1000)
        ys_grid = []
        for r in rs:
            sm = smooth(r["acc_lens"], 200)
            x = np.arange(len(r["acc_lens"])) / r["total_steps"]
            x_sm = x[len(x) - len(sm):]
            ys_grid.append(np.interp(x_grid, x_sm, sm))
        ys_arr = np.vstack(ys_grid)
        seed_list = ", ".join(sorted(r["name"].split("_")[-1] for r in rs))
        n_seeds = len(rs)
        # x-axis here is "fraction of run" (we use normalized 0..1 because
        # different runs may have different total trainer steps).
        if n_seeds >= 2:
            ax.fill_between(x_grid, ys_arr.min(0), ys_arr.max(0),
                            color=cond_color[cond], alpha=0.18,
                            zorder=3, linewidth=0)
            label = f"{cond}  (mean of {n_seeds} seeds: {seed_list}; band = min–max)"
        else:
            label = f"{cond}  ({seed_list})"
        ax.plot(x_grid, ys_arr.mean(0), color=cond_color[cond],
                linewidth=2.2, alpha=0.95, label=label, zorder=5)
    for r in other:
        sm = smooth(r["acc_lens"], 200)
        x = np.arange(len(r["acc_lens"])) / r["total_steps"]
        x_sm = x[len(x) - len(sm):]
        ax.plot(x_sm, sm, color="#444444", linestyle=":",
                linewidth=1.8, alpha=0.8, label=r["name"], zorder=4)
    ax.set_xlabel("Normalized trainer-step progress (0 = run start, 1 = run end)")
    ax.set_ylabel("Smoothed acc_len (window=200)")
    ax.set_title("Learning Trajectory Comparison  (cross-seed mean ± envelope)")
    ax.legend(loc="upper left")
    ax.axhline(y=1.0, color="#888888", linestyle="--", alpha=0.5)
    plt.savefig(out / "02_trajectories_overlay.png")
    plt.close()


# Same-domain shared color for sequential domain shading (matches plot_AL_vs_requests)
DOMAIN_SHADE_COLORS = {
    "math": "#1f77b4",
    "code": "#ff7f0e",
    "commonsense": "#2ca02c",
    "finance": "#d62728",
    "chat": "#9467bd",
}
SEGMENT_ORDER = [
    f"round{r}/{d}"
    for r in (1, 2)
    for d in ("math", "code", "commonsense", "finance", "chat")
]


def fig_trajectories_with_shading(runs, out):
    """Both runs' AL trajectories overlaid on the sequential run's domain
    shading background. This is the figure that visually answers
    "what's actually different between sequential and shuffled" — sequential
    bounces with the domain pattern (peaks on math, dips at boundaries),
    while shuffled stays smooth/flat (all domains mixed every step).

    X-axis is normalized to [0, 1] (fraction of training run) so runs of
    different step counts align horizontally. Sequential's domain shading
    comes from its traffic_timeline.csv-derived ranges; shuffled's
    trajectory is plotted on the same X (no per-domain meaning to its
    background).
    """
    seq_runs = [r for r in runs if r["name"].startswith("sequential")]
    if not seq_runs:
        # No sequential run — fall back to plain overlay
        fig_trajectories_overlay(runs, out)
        return
    seq = seq_runs[0]

    fig, ax = plt.subplots(figsize=(16, 6.0))

    # Sequential domain shading: convert sequential's seg ranges (in step
    # space) to normalized [0,1] so the shading matches the X axis everyone
    # else is plotted on.
    seq_total = seq["total_steps"]
    for i, (s0, s1) in enumerate(seq["ranges"]):
        if s1 <= s0:
            continue
        x0 = s0 / seq_total
        x1 = s1 / seq_total
        domain = SEGMENT_ORDER[i].split("/")[-1]
        # R2 (i>=5) slightly darker so the eye sees the round split
        ax.axvspan(
            x0,
            x1,
            alpha=0.10 if i < 5 else 0.18,
            color=DOMAIN_SHADE_COLORS[domain],
            zorder=0,
        )

    # Round-2 divider
    if len(seq["ranges"]) >= 6:
        r2_x = seq["ranges"][5][0] / seq_total
        ax.axvline(
            r2_x, color="#1a73e8", linestyle="-", alpha=0.45, linewidth=1.6, zorder=1
        )
        ax.text(
            r2_x,
            0.05,
            "  Round 2 begins",
            color="#1a73e8",
            fontsize=10,
            fontweight="bold",
            va="bottom",
            transform=ax.get_xaxis_transform(),
            zorder=10,
        )

    # Cross-seed reproducibility means seed42/seed43 trajectories overlap
    # almost perfectly. Earlier attempt: 4 overlaid lines (one per seed-cond)
    # with palette + zorder halo — visually collapsed to 2 lines because the
    # dashed seed43 gaps got filled by the same-color thick seed42 underneath.
    # The legend claimed 4 entries but the plot only showed 2 distinct lines.
    #
    # Honest fix: collapse seeds into mean + min/max envelope per condition.
    # Plot has exactly 2 lines (sequential, shuffled) + 2 shaded bands
    # (cross-seed range). Legend matches the plot 1:1. The shaded band's
    # height directly visualizes cross-seed reproducibility — tight band
    # = good reproducibility, which is the intended message.
    cond_color = {"sequential": "#c0392b", "shuffled": "#1f77b4"}
    # Group runs by condition prefix.
    cond_runs: dict[str, list[dict]] = {"sequential": [], "shuffled": []}
    for r in runs:
        if r["name"].startswith("sequential"):
            cond_runs["sequential"].append(r)
        elif r["name"].startswith("shuffled"):
            cond_runs["shuffled"].append(r)
    for cond in ("sequential", "shuffled"):
        rs = cond_runs[cond]
        if not rs:
            continue
        # Resample each run's smoothed trajectory onto a common normalized
        # x-grid so per-run x-len differences (different total_steps) don't
        # corrupt the cross-seed mean.
        x_grid = np.linspace(0.0, 1.0, 1000)
        ys_grid = []
        for r in rs:
            sm = smooth(r["acc_lens"], 200)
            x = np.arange(len(r["acc_lens"])) / r["total_steps"]
            x_sm = x[len(x) - len(sm):]
            y_grid = np.interp(x_grid, x_sm, sm)
            ys_grid.append(y_grid)
        ys_arr = np.vstack(ys_grid)
        mean = ys_arr.mean(axis=0)
        lo = ys_arr.min(axis=0)
        hi = ys_arr.max(axis=0)
        seed_list = ", ".join(sorted(r["name"].split("_")[-1] for r in rs))
        n_seeds = len(rs)
        if n_seeds >= 2:
            ax.fill_between(x_grid, lo, hi, color=cond_color[cond],
                            alpha=0.18, zorder=3, linewidth=0)
            label = f"{cond}  (mean of {n_seeds} seeds: {seed_list}; band = min–max)"
        else:
            label = f"{cond}  ({seed_list})"
        ax.plot(x_grid, mean, color=cond_color[cond], linewidth=2.4,
                alpha=0.95, label=label, zorder=5)
    # Defensive: any non-canonical run (neither sequential nor shuffled)
    # plotted on its own.
    for r in runs:
        if not (r["name"].startswith("sequential") or r["name"].startswith("shuffled")):
            sm = smooth(r["acc_lens"], 200)
            x = np.arange(len(r["acc_lens"])) / r["total_steps"]
            x_sm = x[len(x) - len(sm):]
            ax.plot(x_sm, sm, color="#444444", linestyle=":",
                    linewidth=1.8, alpha=0.8, label=r["name"], zorder=4)

    # Domain labels at top (only sequential's pattern is meaningful)
    ymax = max(r["acc_lens"].max() * 1.10 for r in runs)
    ymax = max(ymax, 4.0)
    for i, (s0, s1) in enumerate(seq["ranges"]):
        if s1 <= s0:
            continue
        x_mid = (s0 + s1) / (2 * seq_total)
        domain = SEGMENT_ORDER[i].split("/")[-1]
        ax.text(
            x_mid,
            ymax * 0.97,
            domain,
            ha="center",
            va="top",
            fontsize=9,
            alpha=0.85,
            fontweight="bold" if i >= 5 else "normal",
            color=DOMAIN_SHADE_COLORS[domain],
        )

    ax.axhline(
        y=1.0,
        color="#888888",
        linestyle=":",
        alpha=0.6,
        linewidth=1,
        label="random init baseline (acc_len=1.0)",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, ymax)
    ax.set_xlabel("Normalized trainer-step progress (0 = run start, 1 = run end)")
    ax.set_ylabel("Smoothed acc_len (window=200)")
    ax.set_title(
        "Sequential vs Shuffled — same-image trajectory comparison\n"
        "(background colors = sequential's domain pattern; "
        "shuffled's traffic is uniform mix at every step)"
    )
    # Legend on the right margin so it never crashes into the curves.
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10, frameon=False)
    plt.savefig(out / "04_trajectories_with_seq_shading.png", bbox_inches="tight")
    plt.close()


def fig_forgetting_3way(runs, out):
    """R2 - R1 same-domain delta, grouped per run."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    n = len(runs)
    w = 0.8 / n
    palette = ["#5f9ea0", "#d4a017", "#9b59b6", "#e74c3c"][:n]
    x = np.arange(5)
    for i, r in enumerate(runs):
        delta = r["end_AL"][5:] - r["end_AL"][:5]
        bars = ax.bar(
            x + (i - (n - 1) / 2) * w,
            delta,
            w,
            label=r["name"],
            color=palette[i],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
        )
        for j, d in enumerate(delta):
            ax.text(
                x[j] + (i - (n - 1) / 2) * w,
                d + (0.05 if d > 0 else -0.10),
                f"{d:+.2f}",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("Δ end-of-segment acc_len (R2 − R1)")
    ax.set_title(
        "Catastrophic Forgetting Per Domain Across Runs\n"
        "(positive = retained+improved, negative = forgot)"
    )
    ax.legend(loc="best")
    plt.savefig(out / "03_forgetting_delta_per_run.png")
    plt.close()


def write_summary(runs, out):
    summary_path = out / "comparison_summary.txt"
    with open(summary_path, "w") as f:
        f.write("=== Multi-Run Comparison Summary ===\n\n")
        for r in runs:
            f.write(f"--- {r['name']} ---\n")
            f.write(f"  trainer steps: {r['total_steps']}\n")
            f.write(f"  wall time: {r['total_s']/3600:.2f}h\n")
            f.write(f"  end-of-segment AL:\n")
            for seg, e in zip(SEGMENTS, r["end_AL"]):
                f.write(f"    {seg:25s}: {e:.3f}\n")
            r1 = r["end_AL"][:5]
            r2 = r["end_AL"][5:]
            d = r2 - r1
            f.write(
                f"  R1 mean: {r1.mean():.3f},  R2 mean: {r2.mean():.3f},  ΔR2-R1 mean: {d.mean():+.3f}\n\n"
            )
        # Cross-run highlights
        f.write("=== Cross-Run Forgetting Comparison (R2-R1 per domain) ===\n")
        f.write(f"{'domain':15s}")
        for r in runs:
            f.write(f"  {r['name'][:20]:>20s}")
        f.write("\n")
        for j, dom in enumerate(DOMAINS):
            f.write(f"{dom:15s}")
            for r in runs:
                d = r["end_AL"][j + 5] - r["end_AL"][j]
                f.write(f"  {d:+20.3f}")
            f.write("\n")
    print(f"Summary -> {summary_path}")
    print(open(summary_path).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["sequential_seed42", "shuffled_seed42", "sequential_seed43"],
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/Aurora-demo1/figures/comparison_runs"),
    )
    args = ap.parse_args()

    setup_style()
    print("Loading runs...")
    runs = [r for r in (load_run(name) for name in args.runs) if r is not None]
    if len(runs) < 2:
        print(f"FATAL: need at least 2 runs with data, got {len(runs)}")
        return 1

    args.out.mkdir(exist_ok=True, parents=True)
    fig_endAL_grouped(runs, args.out)
    print(f"  -> 01_endAL_per_segment_grouped.png")
    fig_trajectories_overlay(runs, args.out)
    print(f"  -> 02_trajectories_overlay.png")
    fig_forgetting_3way(runs, args.out)
    print(f"  -> 03_forgetting_delta_per_run.png")
    fig_trajectories_with_shading(runs, args.out)
    print(f"  -> 04_trajectories_with_seq_shading.png")
    write_summary(runs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
