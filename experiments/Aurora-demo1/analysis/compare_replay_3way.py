#!/usr/bin/env python3
"""3-way replay drop comparison: sequential vs Variant A vs Variant B'.

For each domain X in (math, code, commonsense, finance, chat):
  drop_X = end_R1_AL[X] - start_R2_AL[X]
where end_R1_AL = mean AL over LAST 1% of round1/X segment,
      start_R2_AL = mean AL over FIRST 1% of round2/X segment.

Then drop_reduction% = (1 - drop_variant / drop_sequential) * 100.
Positive = replay reduces forgetting drop. Phase 8 RQ3 mitigation result if
any domain shows >= 30% reduction (paper §5.7 algorithmic mitigation claim).

Inputs (al_segment_bins.csv from analysis/al_segment_bins.py):
  - sequential_seed42               (Qwen 4B sequential baseline, no replay)
  - phase8_replay_seed42            (Variant A: stratified per-domain held-out)
  - phase8_replay_reservoir_seed42  (Variant B': 1% reservoir cumulative)

Usage:
  python analysis/compare_replay_3way.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
# Phase 8 was trained on Qwen3-4B (verified via run_meta.json target_model_path).
# The proper sequential baseline is therefore the Qwen sequential run, NOT the
# Llama-3.1-8B cross-target reproduction (Phase 7 was Qwen vs Llama comparison
# at the SEQUENTIAL setting; Phase 8 mitigation is Qwen + replay variants).
RUNS = {
    "Qwen3-4B sequential (no replay, baseline)":
        "experiments/Aurora-demo1/results/sequential_seed42/al_segment_bins.csv",
    "Qwen3-4B + stratified per-domain replay (6K reqs from held-out [48K:50K])":
        "experiments/Aurora-demo1/results/phase8_replay_seed42/al_segment_bins.csv",
    "Qwen3-4B + 1% reservoir cumulative replay (3.6K reqs random shuffle of seen)":
        "experiments/Aurora-demo1/results/phase8_replay_reservoir_seed42/al_segment_bins.csv",
}
# Short keys for table headers (descriptive but compact)
RUN_SHORT = {
    "Qwen3-4B sequential (no replay, baseline)": "sequential",
    "Qwen3-4B + stratified per-domain replay (6K reqs from held-out [48K:50K])": "stratified replay",
    "Qwen3-4B + 1% reservoir cumulative replay (3.6K reqs random shuffle of seen)": "1% reservoir replay",
}


def parse_run(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    seg_first, seg_last = {}, {}
    seg_min_idx, seg_max_idx = {}, {}
    for r in rows:
        if r["bin_kind"] != "pct_1":
            continue
        if float(r["mean_AL"]) <= 0.0:
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        if s not in seg_min_idx or idx < seg_min_idx[s]:
            seg_min_idx[s] = idx
        if s not in seg_max_idx or idx > seg_max_idx[s]:
            seg_max_idx[s] = idx
    for r in rows:
        if r["bin_kind"] != "pct_1":
            continue
        ml = float(r["mean_AL"])
        if ml <= 0.0:
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        if idx == seg_min_idx.get(s):
            seg_first[s] = (r["segment"], ml)
        if idx == seg_max_idx.get(s):
            seg_last[s] = (r["segment"], ml)
    seg_by_dom_round = {}
    for s, (segname, _) in seg_first.items():
        parts = segname.split("/")
        if len(parts) == 2 and parts[1] in DOMAINS:
            seg_by_dom_round[(parts[1], parts[0])] = s
    out = {}
    for d in DOMAINS:
        s_r1 = seg_by_dom_round.get((d, "round1"))
        s_r2 = seg_by_dom_round.get((d, "round2"))
        if s_r1 is None or s_r2 is None:
            out[d] = (None, None)
            continue
        endR1 = seg_last.get(s_r1, (None, float("nan")))[1]
        startR2 = seg_first.get(s_r2, (None, float("nan")))[1]
        out[d] = (endR1, startR2)
    return out


RUN_COLORS = {
    "Qwen3-4B sequential (no replay, baseline)": "#7f8c8d",
    "Qwen3-4B + stratified per-domain replay (6K reqs from held-out [48K:50K])": "#1f77b4",
    "Qwen3-4B + 1% reservoir cumulative replay (3.6K reqs random shuffle of seen)": "#2ca02c",
}
DOMAIN_COLORS = {
    "math": "#1f77b4",
    "code": "#ff7f0e",
    "commonsense": "#2ca02c",
    "finance": "#d62728",
    "chat": "#9467bd",
}


RUN_KEYS_ORDERED = list(RUNS.keys())  # 0=baseline, 1=stratified, 2=reservoir


def _plot_bar_only(ax, run_data):
    n_dom = len(DOMAINS)
    x = np.arange(n_dom)
    bar_w = 0.27
    for i, run in enumerate(RUN_KEYS_ORDERED):
        vals = []
        for d in DOMAINS:
            data = run_data.get(run, {}).get(d, (None, None))
            vals.append(0.0 if data[0] is None else data[0] - data[1])
        offsets = x + (i - 1) * bar_w
        ax.bar(offsets, vals, bar_w, label=run, color=RUN_COLORS[run],
               edgecolor="white", linewidth=0.7, alpha=0.92)
        for off, v in zip(offsets, vals):
            ax.text(off, v + 0.015, f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9, alpha=0.9)
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=10)
    ax.set_xlabel("domain")
    ax.set_ylabel("AL forgetting drop  (end_R1 − start_R2)")
    ax.set_title("R1→R2 forgetting drop per domain  (positive = forgetting)")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax.grid(axis="y", linestyle=":", alpha=0.35)


def _plot_trajectory_with_markers(ax, run_specs, run_data):
    """Left panel: smoothed AL trajectory per run on common normalized x,
    with markers at the (end_R1, start_R2) data points used in the bar
    chart for each domain. Domain shading from sequential's segment layout."""
    seq_run = "sequential_seed42"  # Qwen 4B sequential — matches Phase 8 target
    base = Path("experiments/Aurora-demo1/results") / seq_run
    if not (base / "acc_len_per_step.tsv").exists():
        ax.text(0.5, 0.5, "(missing sequential baseline)", ha="center", va="center",
                transform=ax.transAxes)
        return
    import csv as _csv
    seq_segs = list(_csv.DictReader(open(base / "traffic_timeline.csv")))
    seq_segs_t = [(r["segment"], int(r["start_unix"]), int(r["end_unix"]))
                  for r in seq_segs]
    seq_acc, seq_ts = _parse_tsv(base / "acc_len_per_step.tsv")
    if seq_ts is None or len(seq_acc) == 0:
        ax.text(0.5, 0.5, "(no timestamps)", ha="center", va="center",
                transform=ax.transAxes)
        return
    seq_total = len(seq_acc)
    seq_ranges = []
    for _, t0, t1 in seq_segs_t:
        ins = np.where((seq_ts >= t0) & (seq_ts <= t1))[0]
        seq_ranges.append((int(ins[0]), int(ins[-1]) + 1) if len(ins) else (0, 0))

    # Domain shading + labels
    for (segname, _, _), (s0, s1) in zip(seq_segs_t, seq_ranges):
        if s1 <= s0:
            continue
        domain = segname.split("/")[-1]
        is_r2 = "round2" in segname
        x0, x1 = s0 / seq_total, s1 / seq_total
        ax.axvspan(x0, x1, alpha=0.10 if not is_r2 else 0.20,
                   color=DOMAIN_COLORS.get(domain, "#999"), zorder=0)
        x_mid = (x0 + x1) / 2
        ax.text(x_mid, 1.005, domain, ha="center", va="bottom",
                fontsize=8, color=DOMAIN_COLORS.get(domain, "#444"),
                fontweight="bold" if is_r2 else "normal",
                transform=ax.get_xaxis_transform())

    # Round 2 begins divider
    r2_idx = next((i for i, (s, _, _) in enumerate(seq_segs_t)
                   if s.startswith("round2/")), None)
    if r2_idx is not None:
        r2_x = seq_ranges[r2_idx][0] / seq_total
        ax.axvline(r2_x, color="#1a73e8", linestyle="-", alpha=0.45,
                   linewidth=1.4, zorder=2)
        ax.text(r2_x + 0.005, 0.04, "  R2 begins", color="#1a73e8",
                fontsize=9, fontweight="bold", va="bottom",
                transform=ax.get_xaxis_transform(), zorder=10)

    # Plot each run's smoothed AL on normalized x + markers at (end_R1, start_R2)
    for run_key, color, run_name in run_specs:
        base = Path("experiments/Aurora-demo1/results") / run_name
        if not (base / "acc_len_per_step.tsv").exists():
            continue
        acc, ts = _parse_tsv(base / "acc_len_per_step.tsv")
        if len(acc) == 0:
            continue
        sm = _smooth(acc, 200)
        x = np.arange(len(acc)) / len(acc)
        x_sm = x[len(x) - len(sm):]
        ax.plot(x_sm, sm, color=color, linewidth=1.7, alpha=0.85,
                label=run_key, zorder=4)

        # Markers at (end_R1, start_R2) for each domain
        run_segs = list(_csv.DictReader(open(base / "traffic_timeline.csv")))
        run_segs_t = [(r["segment"], int(r["start_unix"]), int(r["end_unix"]))
                      for r in run_segs]
        run_ranges = []
        for _, t0, t1 in run_segs_t:
            ins = np.where((ts >= t0) & (ts <= t1))[0]
            run_ranges.append((int(ins[0]), int(ins[-1]) + 1)
                              if len(ins) else (0, 0))
        for d in DOMAINS:
            data = run_data.get(run_key, {}).get(d, (None, None))
            if data[0] is None:
                continue
            endR1, startR2 = data
            r1_seg_idx = next((i for i, (s, _, _) in enumerate(run_segs_t)
                               if s == f"round1/{d}"), None)
            r2_seg_idx = next((i for i, (s, _, _) in enumerate(run_segs_t)
                               if s == f"round2/{d}"), None)
            if r1_seg_idx is None or r2_seg_idx is None:
                continue
            r1_end_x = run_ranges[r1_seg_idx][1] / len(acc)
            r2_start_x = run_ranges[r2_seg_idx][0] / len(acc)
            # Marker at end_R1
            ax.plot(r1_end_x, endR1, marker="v", color=color,
                    markersize=7, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=8)
            # Marker at start_R2
            ax.plot(r2_start_x, startR2, marker="^", color=color,
                    markersize=7, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=8)

    ax.axhline(y=1.0, color="#888", linestyle=":", alpha=0.6, linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.3, 4.2)
    ax.set_xlabel("Normalized trainer-step progress (per run)")
    ax.set_ylabel("Smoothed acc_len (window=200)")
    ax.set_title("Live-AL trajectory  (▼ = end_R1 data point;  ▲ = start_R2 data point;  drop = ▼−▲)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.3)


def _parse_tsv(tsv_path):
    """Returns (acc_lens_array, step_ts_array_or_None)."""
    import datetime as _dt
    import re as _re
    acc_lens, step_ts = [], []
    n_with_ts = 0
    ts_pat = _re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})[.,]?(\d+)?\]?")
    al_pat = _re.compile(r"acc=([\d.]+),\s*acc_len=([\d.]+)")
    with open(tsv_path) as f:
        for line in f:
            m = al_pat.search(line)
            if not m:
                continue
            acc_lens.append(float(m.group(2)))
            ts_m = ts_pat.search(line)
            if ts_m:
                try:
                    dt = _dt.datetime.strptime(
                        f"{ts_m.group(1)} {ts_m.group(2)}", "%Y-%m-%d %H:%M:%S")
                    if ts_m.group(3):
                        dt += _dt.timedelta(milliseconds=int(ts_m.group(3).ljust(3, "0")[:3]))
                    step_ts.append(dt.timestamp())
                    n_with_ts += 1
                except ValueError:
                    step_ts.append(float("nan"))
            else:
                step_ts.append(float("nan"))
    if not acc_lens:
        return np.array([]), None
    acc_lens = np.array(acc_lens)
    if n_with_ts < 0.95 * len(acc_lens):
        return acc_lens, None
    step_ts = np.array(step_ts, dtype=float)
    if np.isnan(step_ts).any():
        last = step_ts[~np.isnan(step_ts)][0]
        for i in range(len(step_ts)):
            if np.isnan(step_ts[i]):
                step_ts[i] = last
            else:
                last = step_ts[i]
    _, uniq = np.unique(step_ts, return_index=True)
    uniq.sort()
    if len(uniq) < len(step_ts):
        step_ts = step_ts[uniq]
        acc_lens = acc_lens[uniq]
    return acc_lens, step_ts


def _smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def plot_drop_3way(run_data, out_path):
    """Combined trajectory + bar layout: LEFT = live AL trajectory with
    end_R1/start_R2 data-point markers per domain per variant; RIGHT = the
    grouped per-domain forgetting drop bars. Same color = same variant.

    User-requested layout (2026-05-07): bar chart alone is insufficient to
    interpret — pair with trajectory and visually mark which trajectory
    points feed each bar."""
    fig = plt.figure(figsize=(20, 6.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.18)
    ax_traj = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])

    run_keys = RUN_KEYS_ORDERED
    run_paths = ["sequential_seed42", "phase8_replay_seed42",
                 "phase8_replay_reservoir_seed42"]
    run_specs = [(k, RUN_COLORS[k], path) for k, path in zip(run_keys, run_paths)]
    _plot_trajectory_with_markers(ax_traj, run_specs, run_data)
    _plot_bar_only(ax_bar, run_data)

    fig.suptitle("Qwen3-4B replay-shape mitigation: replay reduces R1→R2 forgetting drop\n"
                 "Left = live-AL trajectory with markers at (end_R1, start_R2);  "
                 "Right = drop = ▼ − ▲ per domain per variant",
                 fontsize=12, fontweight="bold", y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-fig", type=Path,
                    default=Path("experiments/Aurora-demo1/figures/phase8_qwen_replay_mitigation/03_replay_mitigation_combined.png"))
    args = ap.parse_args()

    run_data = {n: parse_run(p) for n, p in RUNS.items() if Path(p).exists()}
    missing = [n for n in RUNS if n not in run_data]
    if missing:
        print(f"WARN: missing al_segment_bins.csv for: {missing}")

    keys = RUN_KEYS_ORDERED
    short = [RUN_SHORT[k] for k in keys]
    print()
    print("=== Per-domain R1→R2 forgetting drop on Qwen3-4B (live AL pct_1) ===")
    print("end_R1 = last 1% of round1/X segment;  start_R2 = first 1% of round2/X segment")
    for k in keys:
        print(f"  • {k}")
    print()
    h = "{:<12} | ".format("domain") + " | ".join(
        f"{s+'_eR1':>10} {s+'_sR2':>10} {s+'_drop':>9}" for s in short
    )
    print(h)
    print("-" * len(h))
    for d in DOMAINS:
        cells = ["{:<12}".format(d)]
        for k in keys:
            data = run_data.get(k, {}).get(d, (None, None))
            if data[0] is None:
                cells.append("{:>32}".format("N/A"))
                continue
            e, s_ = data
            cells.append("{:>10.3f} {:>10.3f} {:>+9.3f}".format(e, s_, e - s_))
        print(" | ".join(cells))

    print()
    print("=== Drop reduction vs Qwen3-4B sequential baseline (positive = replay reduces forgetting) ===")
    print()
    h2 = "{:<12} | {:>11} | ".format("domain", "sequential drop") + " | ".join(
        f"{s+' drop':>11} {s+' red%':>10}" for s in short[1:]
    )
    print(h2)
    print("-" * len(h2))
    for d in DOMAINS:
        seq_data = run_data.get(keys[0], {}).get(d, (None, None))
        if seq_data[0] is None:
            continue
        seqDrop = seq_data[0] - seq_data[1]
        cells = ["{:<12}".format(d), "{:>+11.3f}".format(seqDrop)]
        for k in keys[1:]:
            v = run_data.get(k, {}).get(d, (None, None))
            if v[0] is None:
                cells.append("{:>23}".format("N/A"))
                continue
            vDrop = v[0] - v[1]
            red = (1 - vDrop / seqDrop) * 100 if seqDrop != 0 else float("nan")
            cells.append("{:>+11.3f} {:>+9.1f}%".format(vDrop, red))
        print(" | ".join(cells))

    print()
    print("=== Absolute start_R2 AL lift vs sequential baseline ===")
    print("Robust to commonsense-style artifact where seq drop is near zero.")
    print()
    h3 = "{:<12} | {:>11} | ".format("domain", "seq start_R2") + " | ".join(
        f"{s+' start':>11} {s+' lift':>10}" for s in short[1:]
    )
    print(h3)
    print("-" * len(h3))
    for d in DOMAINS:
        seq_data = run_data.get(keys[0], {}).get(d, (None, None))
        if seq_data[0] is None:
            continue
        seqStart = seq_data[1]
        cells = ["{:<12}".format(d), "{:>11.3f}".format(seqStart)]
        for k in keys[1:]:
            v = run_data.get(k, {}).get(d, (None, None))
            if v[0] is None:
                cells.append("{:>22}".format("N/A"))
                continue
            cells.append("{:>11.3f} {:>+10.3f}".format(v[1], v[1] - seqStart))
        print(" | ".join(cells))
    print()
    plot_drop_3way(run_data, args.out_fig)


if __name__ == "__main__":
    main()
