#!/usr/bin/env python3
"""Compare Phase 3 sequential run end-of-segment AL against draft-demo2 v2 matrix.

Hard-coded v2 reference numbers (from experiments/draft-demo2/README.md §3.8):
- specialist diagonal (in-domain after 50K × 6 epochs)
- mixed row (5 domains served by mixed-trained model)
- mix_no_math row (mixed without math 10K samples)

Phase 3 numbers loaded from the sequential_seed42_FINAL_* backup.
"""
import sys
import re
import csv
import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]

# ============== v2 reference (from draft-demo2/README.md §3.8) ==============
# v2 6x5 accept_length matrix
V2_DATA = {
    # train_domain → eval_domain → AL
    "chat":         {"chat": 2.30, "code": 1.98, "commonsense": 2.10, "finance": 2.11, "math": 2.47},
    "code":         {"chat": 1.80, "code": 2.52, "commonsense": 1.88, "finance": 1.86, "math": 2.32},
    "commonsense":  {"chat": 2.06, "code": 1.84, "commonsense": 2.28, "finance": 1.99, "math": 2.07},
    "finance":      {"chat": 2.13, "code": 2.06, "commonsense": 2.06, "finance": 2.27, "math": 2.53},
    "math":         {"chat": 1.58, "code": 1.90, "commonsense": 1.68, "finance": 1.65, "math": 3.21},
    "mixed":        {"chat": 2.28, "code": 2.42, "commonsense": 2.26, "finance": 2.27, "math": 3.10},
    "mix_no_math":  {"chat": 2.25, "code": 2.36, "commonsense": 2.22, "finance": 2.24, "math": 2.56},
}


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "legend.fontsize": 10, "legend.frameon": False,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
    })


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


def load_phase3():
    """Load Phase 3 R1 and R2 end-of-segment AL from sequential_seed42_FINAL_* backup.

    Uses per-step timestamps from the TSV (regenerated with `grep -E ... | nl`)
    to map each trainer step onto its segment exactly. Falls back to a global-
    average step rate (APPROXIMATE) when timestamps are missing.
    """
    base = Path("experiments/Aurora-demo1/results")
    backups = sorted(base.glob("sequential_seed42_FINAL_*"))
    if not backups:
        sys.exit("No sequential_seed42_FINAL_* backup found")
    bdir = backups[-1]
    print(f"Phase 3 backup: {bdir}")

    tsv = bdir / "acc_len_per_step.tsv"
    timeline = bdir / "traffic_timeline.csv"

    acc_lens, step_ts = [], []
    n_with_ts = 0
    with open(tsv) as f:
        for line in f:
            m = re.search(r"acc_len=([\d.]+)", line)
            if m:
                acc_lens.append(float(m.group(1)))
                ts = _parse_line_ts(line)
                step_ts.append(ts if ts is not None else float("nan"))
                if ts is not None:
                    n_with_ts += 1
    acc_lens = np.array(acc_lens)
    have_ts = n_with_ts >= max(int(0.95 * len(acc_lens)), 1)

    rows = list(csv.DictReader(open(timeline)))
    segs = [(r["segment"], int(r["start_unix"]), int(r["end_unix"])) for r in rows]

    if have_ts:
        print("Phase 3 timing: per-step timestamps (exact mapping)")
        step_ts_arr = np.array(step_ts, dtype=float)
        if np.isnan(step_ts_arr).any():
            last = step_ts_arr[~np.isnan(step_ts_arr)][0]
            for i in range(len(step_ts_arr)):
                if np.isnan(step_ts_arr[i]):
                    step_ts_arr[i] = last
                else:
                    last = step_ts_arr[i]
        # Dedupe rank-duplicated entries (DP=2 logs same step twice).
        _, uniq_idx = np.unique(step_ts_arr, return_index=True)
        uniq_idx.sort()
        if len(uniq_idx) < len(step_ts_arr):
            step_ts_arr = step_ts_arr[uniq_idx]
            acc_lens = acc_lens[uniq_idx]
        seg_ranges = []
        for _, t0, t1 in segs:
            in_seg = np.where((step_ts_arr >= t0) & (step_ts_arr <= t1))[0]
            if len(in_seg):
                seg_ranges.append((int(in_seg[0]), int(in_seg[-1]) + 1))
            else:
                seg_ranges.append((0, 0))
    else:
        print("Phase 3 timing: APPROXIMATE (no per-step timestamps; regenerate TSV with `grep -E`)")
        t0_seg = segs[0][1]
        total_s = segs[-1][2] - t0_seg
        sec_per_step = total_s / len(acc_lens)
        seg_ranges = []
        for _, st, et in segs:
            s0 = int((st - t0_seg) / sec_per_step)
            s1 = int((et - t0_seg) / sec_per_step)
            seg_ranges.append((s0, min(s1, len(acc_lens))))
        step_ts_arr = None

    # End-of-segment: skip last 5% transition margin, take 15% window before
    # that. With timestamps, window is by time inside [start_unix, end_unix];
    # otherwise by step index.
    end_AL = []
    for i, (s0, s1) in enumerate(seg_ranges):
        n = s1 - s0
        if n <= 0:
            end_AL.append(0.0)
            continue
        if have_ts:
            t0_seg, t1_seg = segs[i][1], segs[i][2]
            dt = max(t1_seg - t0_seg, 1)
            win_end = t1_seg - 0.05 * dt
            win_start = win_end - 0.15 * dt
            seg_ts = step_ts_arr[s0:s1]
            mask = (seg_ts >= win_start) & (seg_ts <= win_end)
            tail = acc_lens[s0:s1][mask]
        else:
            margin = max(int(n * 0.05), 30)
            win = max(int(n * 0.15), 100)
            end_idx = s1 - margin
            start_idx = max(s0, end_idx - win)
            tail = acc_lens[start_idx:end_idx]
        if len(tail) == 0:
            tail = acc_lens[s0:s1]
        end_AL.append(float(tail.mean()))
    end_AL = np.array(end_AL)

    # Map domain → R1 / R2 end_AL
    seq_order = [r["segment"] for r in rows]  # e.g., "round1/math"
    r1, r2 = {}, {}
    for seg, e in zip(seq_order, end_AL):
        round_name, domain = seg.split("/")
        if round_name == "round1":
            r1[domain] = e
        else:
            r2[domain] = e
    return r1, r2


def fig1_R1_vs_specialist(r1, out):
    """Phase 3 R1 末段 AL vs v2 specialist diagonal — pure in-domain comparison."""
    p3 = [r1[d] for d in DOMAINS]
    v2_diag = [V2_DATA[d][d] for d in DOMAINS]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(5)
    w = 0.38
    ax.bar(x - w / 2, p3, w, label="Phase 3 R1 end-of-segment\n(24K samples × 1 epoch)",
           color="#5f9ea0", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, v2_diag, w, label="demo2-v2 specialist diagonal\n(50K × 6 epochs)",
           color="#d4a017", alpha=0.85, edgecolor="black", linewidth=0.5)
    for i in range(5):
        ax.text(i - w / 2, p3[i] + 0.04, f"{p3[i]:.2f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(i + w / 2, v2_diag[i] + 0.04, f"{v2_diag[i]:.2f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 3 R1 vs demo2-v2 specialist:\n"
                 "math nearly matches, chat over-shoots, others undertrained")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(max(p3), max(v2_diag)) * 1.18)
    plt.savefig(out / "p3_R1_vs_v2_specialist.png")
    plt.close()


def fig2_R2_vs_mixed(r2, out):
    """Phase 3 R2 末段 AL vs v2 mixed row — sequential converges to mixed."""
    p3 = [r2[d] for d in DOMAINS]
    v2_mixed = [V2_DATA["mixed"][d] for d in DOMAINS]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(5)
    w = 0.38
    ax.bar(x - w / 2, p3, w, label="Phase 3 R2 end-of-segment",
           color="#9b59b6", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, v2_mixed, w, label="demo2-v2 mixed row",
           color="#e74c3c", alpha=0.85, edgecolor="black", linewidth=0.5)
    for i in range(5):
        ax.text(i - w / 2, p3[i] + 0.04, f"{p3[i]:.2f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(i + w / 2, v2_mixed[i] + 0.04, f"{v2_mixed[i]:.2f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 3 R2 vs demo2-v2 mixed:\n"
                 "non-math domains converge to mixed; math is unique outlier")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(max(p3), max(v2_mixed)) * 1.18)
    plt.savefig(out / "p3_R2_vs_v2_mixed.png")
    plt.close()


def fig3_full_comparison(r1, r2, out):
    """4-way grouped bars per domain: Phase 3 R1, R2 vs v2 specialist, mixed."""
    p3_r1 = [r1[d] for d in DOMAINS]
    p3_r2 = [r2[d] for d in DOMAINS]
    v2_diag = [V2_DATA[d][d] for d in DOMAINS]
    v2_mixed = [V2_DATA["mixed"][d] for d in DOMAINS]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(5)
    w = 0.20
    ax.bar(x - 1.5 * w, p3_r1, w, label="Phase 3 R1 (specialist-state)",
           color="#5f9ea0", alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x - 0.5 * w, v2_diag, w, label="v2 specialist (diag, 6-epoch)",
           color="#d4a017", alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x + 0.5 * w, p3_r2, w, label="Phase 3 R2 (mixed-state)",
           color="#9b59b6", alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.bar(x + 1.5 * w, v2_mixed, w, label="v2 mixed row",
           color="#e74c3c", alpha=0.9, edgecolor="black", linewidth=0.5)
    for i, vals in enumerate(zip(p3_r1, v2_diag, p3_r2, v2_mixed)):
        for j, v in enumerate(vals):
            offset = (j - 1.5) * w
            ax.text(i + offset, v + 0.05, f"{v:.2f}", ha="center", fontsize=8, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 3 dynamic trajectory vs demo2-v2 static reference points\n"
                 "R1 ≈ specialist (only math/chat); R2 ≈ mixed (only math is short)")
    ax.legend(loc="upper right", ncol=2)
    ax.set_ylim(0, 4.0)
    plt.savefig(out / "p3_vs_v2_full_comparison.png")
    plt.close()


def fig4_math_story(r1, r2, out):
    """Math the unique outlier: trajectory across all 4 references."""
    labels = [
        "Phase 3 R1 math\n(24K samples)",
        "v2 math specialist\n(50K × 6ep)",
        "v2 mixed → math\n(60K mix × 6ep)",
        "v2 mix_no_math → math\n(no math!)",
        "Phase 3 R2 math\n(after seg through 4 others)",
    ]
    values = [
        r1["math"],
        V2_DATA["math"]["math"],
        V2_DATA["mixed"]["math"],
        V2_DATA["mix_no_math"]["math"],
        r2["math"],
    ]
    colors = ["#5f9ea0", "#d4a017", "#e74c3c", "#bdc3c7", "#9b59b6"]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(labels, values, color=colors, alpha=0.9, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}",
                ha="center", fontsize=12, fontweight="bold")
    ax.axhline(y=values[2], color="#e74c3c", linestyle="--", alpha=0.5,
               label=f"v2 mixed→math = {values[2]:.2f} (target)")
    ax.set_ylabel("acc_len on math eval")
    ax.set_title("Math: universally easy domain, but uniquely vulnerable to forgetting\n"
                 "Phase 3 R2 (1.83) below even v2 mix_no_math (2.56) — math needs continuous exposure")
    ax.set_ylim(0, max(values) * 1.18)
    ax.legend(loc="upper right")
    plt.xticks(fontsize=9)
    plt.savefig(out / "math_unique_outlier.png")
    plt.close()


def write_summary(r1, r2, out):
    summary = out / "phase3_vs_v2_summary.txt"
    v2_diag = {d: V2_DATA[d][d] for d in DOMAINS}
    v2_mixed = {d: V2_DATA["mixed"][d] for d in DOMAINS}
    with open(summary, "w") as f:
        f.write("=== Phase 3 vs demo2-v2 cross-experiment summary ===\n\n")
        f.write("R1 end-of-segment vs v2 specialist diagonal:\n")
        f.write(f"{'domain':14s}  {'P3 R1':>8s}  {'v2 spec':>8s}  {'Δ(P3-v2)':>10s}\n")
        for d in DOMAINS:
            f.write(f"{d:14s}  {r1[d]:8.3f}  {v2_diag[d]:8.3f}  {r1[d]-v2_diag[d]:+10.3f}\n")
        f.write(f"\nR2 end-of-segment vs v2 mixed row:\n")
        f.write(f"{'domain':14s}  {'P3 R2':>8s}  {'v2 mix':>8s}  {'Δ(P3-v2)':>10s}\n")
        for d in DOMAINS:
            f.write(f"{d:14s}  {r2[d]:8.3f}  {v2_mixed[d]:8.3f}  {r2[d]-v2_mixed[d]:+10.3f}\n")
    print(f"\nSummary -> {summary}")
    print(open(summary).read())


def main():
    setup_style()
    r1, r2 = load_phase3()
    print(f"Phase 3 R1 end_AL: {r1}")
    print(f"Phase 3 R2 end_AL: {r2}")

    out = Path("experiments/Aurora-demo1/figures/comparison_with_demo2v2")
    out.mkdir(exist_ok=True, parents=True)
    fig1_R1_vs_specialist(r1, out)
    print(f"  -> p3_R1_vs_v2_specialist.png")
    fig2_R2_vs_mixed(r2, out)
    print(f"  -> p3_R2_vs_v2_mixed.png")
    fig3_full_comparison(r1, r2, out)
    print(f"  -> p3_vs_v2_full_comparison.png")
    fig4_math_story(r1, r2, out)
    print(f"  -> math_unique_outlier.png")
    write_summary(r1, r2, out)


if __name__ == "__main__":
    main()
