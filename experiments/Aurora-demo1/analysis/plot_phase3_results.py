#!/usr/bin/env python3
"""Phase 3 sequential run analysis — publication-quality figures.

Focus: catastrophic forgetting at domain shifts.

Key metric: end-of-segment acc_len (mean of last 10% trainer steps in each segment).
This is more meaningful than per-segment mean: it captures "what the model knows
AFTER training on this domain", not "what the model knew on average during it".

Step-to-segment mapping uses each step's TIMESTAMP from the trainer log when
available (regenerate the TSV with `grep -E ... | nl` — no -o flag — to keep
timestamps). The trainer's per-step rate is non-uniform (different domain
sequence lengths and SGLang serving rates change buffer-fill speed), so a
global average rate misassigns steps near segment boundaries. Falls back to
the legacy global-rate mapping with a warning if timestamps aren't present.

Usage:
    python plot_phase3_results.py [BACKUP_DIR]

Outputs PNGs into <BACKUP_DIR>/figures/.
"""

import csv
import datetime
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SEGMENTS = [
    "round1/math",
    "round1/code",
    "round1/commonsense",
    "round1/finance",
    "round1/chat",
    "round2/math",
    "round2/code",
    "round2/commonsense",
    "round2/finance",
    "round2/chat",
]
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


def find_backup_dir(arg=None):
    if arg:
        return Path(arg)
    base = Path("experiments/Aurora-demo1/results")
    candidates = sorted(base.glob("sequential_seed42_FINAL_*"))
    if not candidates:
        sys.exit("No backup dir found. Pass it as argv[1].")
    return candidates[-1]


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


def parse_acc_len(tsv_path):
    """Return (steps, accs, acc_lens, step_ts_or_None).

    step_ts_or_None is a numpy array of unix seconds when the TSV preserves
    trainer log timestamps on each line (regenerate with `grep -E ... | nl`,
    not `grep -oE`). When the legacy `-o`-stripped TSV is encountered,
    timestamps are unavailable and step_ts_or_None is None.
    """
    steps, accs, acc_lens, step_ts = [], [], [], []
    n_with_ts = 0
    with open(tsv_path) as f:
        for i, line in enumerate(f, 1):
            m = re.search(r"acc=([\d.]+),\s*acc_len=([\d.]+)", line)
            if m:
                steps.append(i)
                accs.append(float(m.group(1)))
                acc_lens.append(float(m.group(2)))
                ts = _parse_line_ts(line)
                step_ts.append(ts if ts is not None else float("nan"))
                if ts is not None:
                    n_with_ts += 1
    acc_lens_arr = np.array(acc_lens)
    have_ts = n_with_ts >= max(int(0.95 * len(acc_lens)), 1)
    if not have_ts:
        return np.array(steps), np.array(accs), acc_lens_arr, None
    step_ts_arr = np.array(step_ts, dtype=float)
    if np.isnan(step_ts_arr).any():
        last = step_ts_arr[~np.isnan(step_ts_arr)][0]
        for i in range(len(step_ts_arr)):
            if np.isnan(step_ts_arr[i]):
                step_ts_arr[i] = last
            else:
                last = step_ts_arr[i]
    # Dedupe rank-duplicated lines: trainer DP=2 emits the same acc_len twice
    # (rank 0 + rank 1) at every step with the same timestamp. Keep one per
    # unique timestamp.
    accs_arr = np.array(accs)
    _, uniq_idx = np.unique(step_ts_arr, return_index=True)
    uniq_idx.sort()
    if len(uniq_idx) < len(step_ts_arr):
        step_ts_arr = step_ts_arr[uniq_idx]
        acc_lens_arr = acc_lens_arr[uniq_idx]
        accs_arr = accs_arr[uniq_idx]
    return np.arange(1, len(acc_lens_arr) + 1), accs_arr, acc_lens_arr, step_ts_arr


def load_segments(timeline_csv):
    """Filter exit_code != 0 to skip RESUME stale rows (Phase 7 codetwice 85091→85092)."""
    rows = list(csv.DictReader(open(timeline_csv)))
    return [
        (r["segment"], int(r["start_unix"]), int(r["end_unix"]))
        for r in rows
        if not (r.get("exit_code") or "").strip()
        or (r.get("exit_code") or "").strip() == "0"
    ]


def parse_segment_step_ranges_legacy(segs, total_steps):
    """Legacy: map segments to step ranges via uniform step rate (APPROXIMATE)."""
    t0 = segs[0][1]
    total_seconds = segs[-1][2] - t0
    sec_per_step = total_seconds / max(total_steps, 1)
    ranges = []
    for _, st, et in segs:
        s0 = int((st - t0) / sec_per_step)
        s1 = int((et - t0) / sec_per_step)
        ranges.append((s0, min(s1, total_steps)))
    return ranges, total_seconds


def parse_segment_step_ranges_ts(step_ts, segs):
    """Map segments to step index ranges by per-step timestamp lookup."""
    ranges = []
    for _, t0, t1 in segs:
        in_seg = np.where((step_ts >= t0) & (step_ts <= t1))[0]
        if len(in_seg) == 0:
            ranges.append((0, 0))
        else:
            ranges.append((int(in_seg[0]), int(in_seg[-1]) + 1))
    return ranges, segs[-1][2] - segs[0][1]


def end_of_segment_metrics(acc_lens, seg_ranges, tail_reqs=1000,
                           per_segment_reqs=24000, step_ts=None, segs=None):
    """Mean acc_len in the LAST `tail_reqs` requests of each segment. Default
    1000 reqs matches the W=1000 reqs window used in `live_al_round_progression_4round.py`
    and `start_al_round_progression_4round.py` so all paper measurements share
    a single end-of-segment tail definition.

    `tail_reqs / per_segment_reqs` is converted to a fraction of segment-time
    (when step_ts is available) or a fraction of segment-step-count (legacy
    fallback). Both modes match because trainer step rate is approximately
    constant within a segment (dispatch_batch_size fixed)."""
    tail_frac = float(tail_reqs) / float(per_segment_reqs)
    ends = []
    for i, (s0, s1) in enumerate(seg_ranges):
        n = s1 - s0
        if n <= 0:
            ends.append(float("nan"))
            continue
        if step_ts is not None and segs is not None:
            t0, t1 = segs[i][1], segs[i][2]
            dt = max(t1 - t0, 1)
            win_start_t = t1 - tail_frac * dt
            seg_ts = step_ts[s0:s1]
            mask = (seg_ts >= win_start_t) & (seg_ts <= t1)
            tail = acc_lens[s0:s1][mask]
        else:
            win = max(int(n * tail_frac), 30)
            tail = acc_lens[s1 - win:s1]
        if len(tail) == 0:
            tail = acc_lens[s0:s1]
        ends.append(float(tail.mean()))
    return np.array(ends)


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


# ================== FIGURES ==================


def is_shuffled_run(backup_dir):
    """Detect shuffled-mode run by directory name. In shuffled mode the
    segment names (round1/math, etc.) are POSITIONAL labels — the actual
    jsonl content at each segment is a uniform mix of all 5 domains
    (built by tools/build_shuffled_segments.py). So domain shading is
    misleading and must be replaced with neutral R1/R2 shading."""
    name = backup_dir.name.lower()
    return "shuffled" in name or "shuffle" in name


def fig1_full_trajectory(steps, acc_lens, seg_ranges, fig_dir, shuffled=False):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    n_segs = len(seg_ranges)
    half = n_segs // 2
    for i, (s0, s1) in enumerate(seg_ranges):
        if shuffled:
            # Uniform neutral shading: light gray for R1, slightly darker
            # for R2. NO per-domain colors (segments are positional only —
            # each "round1/math" segment file actually contains uniform
            # 5-domain mix; see build_shuffled_segments.py).
            ax.axvspan(s0, s1,
                       alpha=0.12 if i < half else 0.22,
                       color="#9aa0a6")
        else:
            d = SEGMENTS[i].split("/")[1]
            ax.axvspan(s0, s1, alpha=0.12 if i < half else 0.22,
                       color=DOMAIN_COLORS[d])
    ax.plot(
        steps,
        acc_lens,
        color="#9aa0a6",
        linewidth=0.4,
        alpha=0.55,
        label="raw (per step)",
    )
    sm = smooth(acc_lens, 200)
    ax.plot(
        steps[len(steps) - len(sm) :],
        sm,
        color="#c0392b",
        linewidth=2.0,
        label="smoothed (window=200)",
    )
    # Segment labels at top
    ymax = max(acc_lens.max() * 1.10, 4.2)
    for i, (s0, s1) in enumerate(seg_ranges):
        if shuffled:
            # Don't print misleading domain names — show segment-index labels
            # so user knows these are positional (e.g., "seg0", "seg1", ...).
            label_text = f"seg{i}"
            label_color = "#1a73e8" if i >= half else "#5f6368"
        else:
            label_text = SEGMENTS[i].split("/")[-1]
            label_color = "#1a73e8" if i >= half else "#5f6368"
        ax.text(
            (s0 + s1) / 2,
            ymax * 0.98,
            label_text,
            ha="center",
            va="top",
            fontsize=9,
            alpha=0.85,
            fontweight="bold" if i >= half else "normal",
            color=label_color,
        )
        if i > 0:
            ax.axvline(s0, color="black", linestyle=":", alpha=0.30, linewidth=0.7)
    # Round1 / Round2 divider — meaningful in BOTH modes (sequential = round1
    # uses round1/* prompts then round2 uses round2/* prompts; shuffled = R1
    # is first 120K of shuffled stream then R2 is next 120K, both same
    # uniform mix but disjoint slices, no prompt repeat — see B1 audit).
    if n_segs >= half + 1:
        r2_start = seg_ranges[half][0]
        ax.axvline(r2_start, color="#1a73e8", linestyle="-",
                   alpha=0.40, linewidth=1.5)
        if shuffled:
            r2_label = "  Round 2 begins\n  (next 120K of shuffled stream)"
        else:
            r2_label = "  Round 2 begins\n  (revisit each domain)"
        ax.text(r2_start, ymax * 0.05, r2_label,
                color="#1a73e8", fontsize=10, fontweight="bold", va="bottom")
    ax.set_xlabel("Trainer step")
    ax.set_ylabel("acc_len")
    if shuffled:
        ax.set_title(
            f"acc_len Trajectory — shuffled mode  ({n_segs} positional segments × 24K reqs)\n"
            f"Each 'segment' jsonl contains a uniform 5-domain mix; "
            f"R1 = first 120K of shuffle, R2 = next 120K (disjoint, no prompt repeat)"
        )
    else:
        ax.set_title(
            f"acc_len Trajectory Across {n_segs} Sequential Segments "
            f"({n_segs * 24}K Requests)"
        )
    ax.legend(loc="lower right")
    ax.set_ylim(0, ymax)
    # Clip x-axis to the last actually-segmented step (TSV may have extra
    # entries past the last segment's timestamp from rank-duplicated trainer
    # log lines; those carry no segment info so we don't visualize them).
    ax.set_xlim(0, seg_ranges[-1][1])
    plt.savefig(fig_dir / "01_acc_len_full_trajectory.png")
    plt.close()


def fig2_per_segment_box(acc_lens, seg_ranges, fig_dir, shuffled=False):
    seg_data = [acc_lens[s0:s1] for s0, s1 in seg_ranges]
    n_segs = len(seg_ranges)
    half = n_segs // 2
    fig, ax = plt.subplots(figsize=(13, 5.5))
    bp = ax.boxplot(
        seg_data,
        showfliers=False,
        patch_artist=True,
        widths=0.65,
        boxprops=dict(linewidth=1),
        medianprops=dict(color="black", linewidth=1.6),
        whiskerprops=dict(linewidth=1),
        capprops=dict(linewidth=1),
    )
    for patch, i in zip(bp["boxes"], range(n_segs)):
        if shuffled:
            # Neutral gray boxes — segs are positional, not per-domain.
            patch.set_facecolor("#9aa0a6")
            patch.set_alpha(0.40 if i < half else 0.65)
        else:
            d = SEGMENTS[i].split("/")[1]
            patch.set_facecolor(DOMAIN_COLORS[d])
            patch.set_alpha(0.45 if i < half else 0.75)
    if shuffled:
        labels = [f"seg{i}\n(R{1 if i < half else 2})" for i in range(n_segs)]
    else:
        labels = [s.replace("/", "\n") for s in SEGMENTS[:n_segs]]
    ax.set_xticklabels(labels, fontsize=10)
    # Round dividers
    ax.axvline(half + 0.5, color="#1a73e8", linestyle="-", alpha=0.40, linewidth=1.5)
    ax.text(
        half + 0.5,
        ax.get_ylim()[1] * 0.95,
        "  ← Round 1 | Round 2 →",
        color="#1a73e8",
        fontsize=11,
        fontweight="bold",
        ha="center",
    )
    ax.axhline(
        y=1.0,
        color="#c0392b",
        linestyle="--",
        alpha=0.6,
        linewidth=1,
        label="random init baseline (acc_len=1.0)",
    )
    ax.set_ylabel("acc_len")
    ax.set_title("Per-Segment acc_len Distribution: Domain Shifts Cause High Variance")
    ax.legend(loc="upper left")
    plt.savefig(fig_dir / "02_per_segment_distribution.png")
    plt.close()


def fig3_forgetting_comparison(end_al, fig_dir):
    """THE KEY FIGURE: End-of-segment AL, Round 1 vs Round 2 same domain."""
    r1 = end_al[:5]
    r2 = end_al[5:]
    delta = r2 - r1
    fig, (ax_bar, ax_delta) = plt.subplots(
        1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2.0, 1.0]}
    )
    # Left: paired bars
    x = np.arange(5)
    w = 0.38
    b1 = ax_bar.bar(
        x - w / 2,
        r1,
        w,
        label="Round 1 (first exposure)",
        color="#5f9ea0",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    b2 = ax_bar.bar(
        x + w / 2,
        r2,
        w,
        label="Round 2 (after seeing 4 other domains)",
        color="#d4a017",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    for i in range(5):
        ax_bar.text(i - w / 2, r1[i] + 0.05, f"{r1[i]:.2f}", ha="center", fontsize=10)
        ax_bar.text(
            i + w / 2,
            r2[i] + 0.05,
            f"{r2[i]:.2f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax_bar.set_xticks(x)
    # SEGMENTS at index i is "round1/X" / "round2/X". For shuffled mode the
    # X is just a positional name (uniform mix per file), so don't claim
    # per-domain meaning.
    seg_names = [SEGMENTS[i].split("/")[-1] for i in range(5)]
    looks_shuffled = (
        Path(fig_dir).name.lower().find("shuffled") >= 0
        or Path(fig_dir).name.lower().find("shuffle") >= 0
    )
    if looks_shuffled:
        ax_bar.set_xticklabels([f"seg{i}\nseg{i+5}" for i in range(5)], fontsize=10)
        ax_bar.set_xlabel("paired segment indices (R1 seg vs R2 seg at same position)")
    else:
        ax_bar.set_xticklabels(seg_names, fontsize=11)
    ax_bar.set_ylabel("End-of-segment acc_len (last 10% of steps)")
    if looks_shuffled:
        ax_bar.set_title("Same-position segment R1 vs R2  (shuffled mode: no domain meaning;\n"
                         "per-segment R2 should ≥ R1 because same uniform mix + more training)")
    else:
        ax_bar.set_title("Catastrophic Forgetting: End-of-Segment acc_len, R1 vs R2")
    ax_bar.legend(loc="upper right")
    ax_bar.set_ylim(0, max(r1.max(), r2.max()) * 1.20)
    # Right: delta bars
    colors = ["#2ca02c" if d > 0 else "#d62728" for d in delta]
    ax_delta.barh(
        DOMAINS, delta, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5
    )
    for i, d in enumerate(delta):
        ax_delta.text(
            d,
            i,
            f"  {d:+.2f}",
            va="center",
            ha="left" if d > 0 else "right",
            fontweight="bold",
            fontsize=11,
        )
    ax_delta.axvline(0, color="black", linewidth=0.8)
    ax_delta.set_xlabel("Δ acc_len (R2 − R1)")
    ax_delta.set_title("Δ: positive = retained\n+ continued learning")
    ax_delta.invert_yaxis()
    pad = max(abs(delta.min()), abs(delta.max())) * 1.4
    ax_delta.set_xlim(-pad, pad)
    plt.suptitle(
        "Forgetting Analysis (key result for paper)",
        fontsize=16,
        fontweight="bold",
        y=1.00,
    )
    plt.savefig(fig_dir / "03_forgetting_R1_vs_R2.png")
    plt.close()


def fig4_segment_durations(timeline_csv, fig_dir):
    rows = list(csv.DictReader(open(timeline_csv)))
    durations = [(int(r["end_unix"]) - int(r["start_unix"])) / 60 for r in rows]
    r1_dur = durations[:5]
    r2_dur = durations[5:]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(5)
    w = 0.38
    ax.bar(
        x - w / 2,
        r1_dur,
        w,
        label="Round 1",
        color="#5f9ea0",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        x + w / 2,
        r2_dur,
        w,
        label="Round 2",
        color="#d4a017",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    for i in range(5):
        ax.text(
            i - w / 2, r1_dur[i] + 0.5, f"{r1_dur[i]:.1f}m", ha="center", fontsize=9
        )
        ax.text(
            i + w / 2,
            r2_dur[i] + 0.5,
            f"{r2_dur[i]:.1f}m",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
        speedup = (r1_dur[i] - r2_dur[i]) / r1_dur[i] * 100
        if abs(speedup) > 1:
            ax.text(
                i,
                max(r1_dur[i], r2_dur[i]) + 4,
                f"{speedup:+.0f}%",
                ha="center",
                fontsize=10,
                fontweight="bold",
                color="#2ca02c" if speedup > 0 else "#d62728",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("Segment wall-clock duration (min)")
    ax.set_title(
        "Per-Domain Wall-Clock Duration: R2 ≤ R1 ⇒ Spec Decoding Helping at Inference"
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(durations) * 1.18)
    plt.savefig(fig_dir / "04_segment_durations.png")
    plt.close()


def fig5_recovery_dynamics(steps, acc_lens, seg_ranges, fig_dir):
    """How fast does R2 acc_len recover at the start of each round2 segment?"""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    palette = plt.cm.viridis(np.linspace(0.15, 0.85, 5))
    for i, dom in enumerate(DOMAINS):
        s0, s1 = seg_ranges[i + 5]  # round2 segment
        n = s1 - s0
        seg_x = np.arange(n) / n  # normalized 0..1 within segment
        seg_y = acc_lens[s0:s1]
        sm = smooth(seg_y, max(50, n // 30))
        ax.plot(
            seg_x[len(seg_x) - len(sm) :],
            sm,
            color=palette[i],
            linewidth=2.2,
            label=f"round2/{dom}",
            alpha=0.92,
        )
        # End-of-segment marker
        ax.plot(
            [1.0],
            [seg_y[-100:].mean()],
            "o",
            color=palette[i],
            markersize=10,
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=10,
        )
    ax.axhline(
        y=1.0, color="#c0392b", linestyle="--", alpha=0.5, label="random init baseline"
    )
    ax.set_xlabel("Normalized segment progress (0 = segment start, 1 = end)")
    ax.set_ylabel("Smoothed acc_len")
    ax.set_title("Round 2 Within-Segment Recovery: Same-Domain Reactivation Speed")
    ax.legend(loc="lower right", ncol=2)
    ax.set_xlim(0, 1.02)
    plt.savefig(fig_dir / "05_round2_recovery_dynamics.png")
    plt.close()


def write_summary(steps, acc_lens, seg_ranges, end_al, total_seconds, fig_dir):
    r1 = end_al[:5]
    r2 = end_al[5:]
    delta = r2 - r1
    summary_path = fig_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write("=== Phase 3 Sequential Run Summary ===\n\n")
        f.write(f"Total trainer steps: {len(steps)}\n")
        f.write(f"Wall time: {total_seconds/3600:.2f}h\n")
        f.write(f"Final 1000 steps mean acc_len: {acc_lens[-1000:].mean():.3f}\n")
        f.write(f"Peak smoothed acc_len: {smooth(acc_lens, 500).max():.3f}\n\n")
        f.write("Per-segment END acc_len (mean of last 10% steps):\n")
        for seg, e in zip(SEGMENTS, end_al):
            f.write(f"  {seg:25s}: {e:.3f}\n")
        f.write("\nForgetting analysis (R2 - R1 same-domain end-of-segment AL):\n")
        for dom, d, a, b in zip(DOMAINS, delta, r1, r2):
            sign = (
                "RETAINED+IMPROVED"
                if d > 0.05
                else "STABLE" if abs(d) <= 0.05 else "FORGOT"
            )
            f.write(f"  {dom:15s}: R1={a:.3f}  R2={b:.3f}  Δ={d:+.3f}  [{sign}]\n")
        f.write(f"\nMean R1 end AL: {r1.mean():.3f}\n")
        f.write(f"Mean R2 end AL: {r2.mean():.3f}\n")
        f.write(f"Mean R2-R1 delta: {delta.mean():+.3f}\n")
    print(f"Summary -> {summary_path}")
    print(open(summary_path).read())


def main():
    setup_style()
    backup_dir = find_backup_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Backup dir: {backup_dir}")
    # Unified output: experiments/Aurora-demo1/figures/<run_tag>/
    run_tag = backup_dir.name.split("_FINAL_")[0]
    fig_dir = Path("experiments/Aurora-demo1/figures") / run_tag
    fig_dir.mkdir(exist_ok=True)

    shuffled_mode = is_shuffled_run(backup_dir)
    if shuffled_mode:
        print(f"Detected shuffled-mode run — segment names are positional only "
              f"(actual jsonl content is uniform 5-domain mix per "
              f"build_shuffled_segments.py)")

    steps, accs, acc_lens, step_ts = parse_acc_len(backup_dir / "acc_len_per_step.tsv")
    segs = load_segments(backup_dir / "traffic_timeline.csv")
    # PER_SEGMENT from run_meta drives "last 1000 reqs" window — must match
    # build_traffic_segments default (24K) unless run overrode PER_SEGMENT.
    per_seg = 24000
    meta_p = backup_dir / "run_meta.json"
    if meta_p.exists():
        try:
            import json as _json
            with open(meta_p) as f:
                _m = _json.load(f)
            per_seg = int(_m.get("per_segment", per_seg))
        except Exception:
            pass
    if step_ts is not None:
        seg_ranges, total_seconds = parse_segment_step_ranges_ts(step_ts, segs)
        end_al = end_of_segment_metrics(
            acc_lens, seg_ranges, tail_reqs=1000, per_segment_reqs=per_seg,
            step_ts=step_ts, segs=segs
        )
        print(f"Timing: per-step timestamps from TSV (exact mapping)")
    else:
        print(
            "WARN: TSV missing timestamps; falling back to global-rate mapping. "
            "Re-extract with `grep -E ... | nl` (no -o).",
            file=sys.stderr,
        )
        seg_ranges, total_seconds = parse_segment_step_ranges_legacy(segs, steps[-1])
        end_al = end_of_segment_metrics(acc_lens, seg_ranges,
                                        tail_reqs=1000, per_segment_reqs=per_seg)
    print(f"Total: {steps[-1]} steps, {total_seconds}s. Segment step ranges:")
    for seg, (s0, s1), e in zip(SEGMENTS, seg_ranges, end_al):
        print(f"  {seg:25s}: steps [{s0:>6d}, {s1:>6d})  end_AL={e:.3f}")

    fig1_full_trajectory(steps, acc_lens, seg_ranges, fig_dir, shuffled=shuffled_mode)
    print(f"  -> 01_acc_len_full_trajectory.png")
    fig2_per_segment_box(acc_lens, seg_ranges, fig_dir, shuffled=shuffled_mode)
    print(f"  -> 02_per_segment_distribution.png")
    fig3_forgetting_comparison(end_al, fig_dir)
    print(f"  -> 03_forgetting_R1_vs_R2.png  ← KEY FIGURE")
    fig4_segment_durations(backup_dir / "traffic_timeline.csv", fig_dir)
    print(f"  -> 04_segment_durations.png")
    if shuffled_mode:
        # fig5 depicts per-domain re-entry recovery dynamics — meaningless
        # in shuffled mode (no domain re-entry, just continued shuffled stream).
        print(f"  -> 05_round2_recovery_dynamics.png  [SKIPPED for shuffled mode]")
    else:
        fig5_recovery_dynamics(steps, acc_lens, seg_ranges, fig_dir)
        print(f"  -> 05_round2_recovery_dynamics.png")

    write_summary(steps, acc_lens, seg_ranges, end_al, total_seconds, fig_dir)


if __name__ == "__main__":
    main()
