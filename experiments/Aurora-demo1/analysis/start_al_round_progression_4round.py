#!/usr/bin/env python3
"""5-domain × multi-window 4-round start-AL progression and inter-round Δ.

Generalisation of ``anchor_start_al_at_multiple_windows.py`` (which only
plots the ``code`` anchor): for each of the 5 domains and each window
size W ∈ {120, 240, 1000} reqs (default), compute

    start_AL_W[domain, round] = mean(acc_len for trainer steps falling in
                                      first W within-segment reqs of the
                                      domain's R-th occurrence)

The W=24 (n=1) panel from anchor_start_al_at_multiple_windows.py is
**deliberately omitted** — single-trainer-step values are unreliable
boundary artifacts (first batch crosses segment boundary, mixes prior-domain
acc_len into the new segment's first reported step).

Reads the **raw** ``acc_len_per_step.tsv`` directly (not the pre-binned
``al_segment_bins.csv`` intermediate), so window sizes are not constrained
to whatever was passed to ``al_segment_bins.py`` earlier.

Output:
- stdout: 3 tables (one per window) showing 5 domains × 4 round starts
- ``<prefix>__start.png``  : 1×3 grid, x=round, y=start_AL, 5 domain lines per panel
- ``<prefix>__delta.png``  : 1×3 grid, x=transition (R1→R2, R2→R3, R3→R4),
                              y=R(n+1) − R(n) increment, 5 domain lines per panel
- ``<prefix>__start.csv``  : 60 rows = 5 domains × 4 rounds × 3 windows
- ``<prefix>__delta.csv``  : 45 rows = 5 domains × 3 transitions × 3 windows

The code domain is the anchor — same round1/code.jsonl prompts every round;
the other 4 domains alternate round1/* and round2/* prompts, so their
within-round starts mix "epoch effect on r1 prompts" (R1, R3) and "epoch
effect on r2 prompts" (R2, R4). For pure same-prompts saturation comparison,
look at code only OR at R1↔R3 / R2↔R4 pairs of the non-anchors.

Usage:
    python analysis/start_al_round_progression_4round.py \
        --results-dir experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42 \
        --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/start_al_round_progression
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_AL_vs_requests import (  # noqa: E402
    PER_SEG_DEFAULT,
    load_segments,
    parse_acc_len_tsv,
    per_seg_requests_from_timeline,
    steps_to_cum_requests_ts,
)

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#3b7dd8",
    "code": "#e87c1f",
    "commonsense": "#5fab4a",
    "finance": "#c2453d",
    "chat": "#8c5fc4",
}
ANCHOR_DOMAIN = "code"
# 2026-05-10: dropped W=120/240 from default — trainer warmup means math R1
# has 0 logged trainer steps in those narrow windows (cold start from random
# init), so math R1 disappears from the panels. W=1000 (~4.2% of segment) is
# wide enough to capture math R1 (37 steps logged at start_AL=0.38).
DEFAULT_WINDOWS = [1000]
N_ROUNDS = 4
TRANSITIONS = [(0, 1), (1, 2), (2, 3)]
TRANSITION_LABELS = ["R1→R2", "R2→R3", "R3→R4"]


def compute_starts(
    acc_lens: np.ndarray,
    seg_idx: np.ndarray,
    within_reqs: np.ndarray,
    domain_segs: dict[str, list[int]],
    windows: list[int],
) -> dict[str, dict[int, list[tuple[float, int]]]]:
    """domain → W → [(mean_AL, n_steps) for each round occurrence]."""
    out: dict[str, dict[int, list[tuple[float, int]]]] = {}
    for domain in DOMAIN_ORDER:
        segs4 = domain_segs.get(domain, [])[:N_ROUNDS]
        if len(segs4) < N_ROUNDS:
            continue
        out[domain] = {}
        for W in windows:
            per_round = []
            for S in segs4:
                mask = (seg_idx == S) & (within_reqs >= 0) & (within_reqs < W)
                if mask.any():
                    per_round.append((float(acc_lens[mask].mean()), int(mask.sum())))
                else:
                    per_round.append((float("nan"), 0))
            out[domain][W] = per_round
    return out


def print_tables(
    data: dict[str, dict[int, list[tuple[float, int]]]],
    windows: list[int],
    per_seg: int,
) -> None:
    for W in windows:
        pct = W / per_seg * 100.0
        print(f"\n=== W = {W} reqs (~{pct:.2g}% of segment, PER_SEG={per_seg}) ===")
        print(
            f"{'domain':<12} | {'R1 (n)':>16} {'R2 (n)':>16} {'R3 (n)':>16} {'R4 (n)':>16}"
        )
        print("-" * 90)
        for domain in DOMAIN_ORDER:
            d = data.get(domain)
            if d is None:
                continue
            cells = []
            for m, n in d[W]:
                if np.isnan(m):
                    cells.append("N/A")
                else:
                    cells.append(f"{m:.3f} (n={n})")
            print(f"{domain:<12} | " + " ".join(c.rjust(16) for c in cells))


def write_csvs(
    data: dict[str, dict[int, list[tuple[float, int]]]],
    windows: list[int],
    per_seg: int,
    out_prefix: Path,
) -> None:
    start_csv = out_prefix.with_name(out_prefix.name + "__start.csv")
    delta_csv = out_prefix.with_name(out_prefix.name + "__delta.csv")
    start_csv.parent.mkdir(parents=True, exist_ok=True)

    with start_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["domain", "window_reqs", "window_pct", "round", "mean_AL", "n_steps"]
        )
        for domain in DOMAIN_ORDER:
            d = data.get(domain)
            if d is None:
                continue
            for W in windows:
                pct = W / per_seg * 100.0
                for r, (m, n) in enumerate(d[W], 1):
                    w.writerow(
                        [
                            domain,
                            W,
                            f"{pct:.2g}%",
                            f"R{r}",
                            "" if np.isnan(m) else f"{m:.4f}",
                            n,
                        ]
                    )
    print(f"\n  CSV: {start_csv}")

    with delta_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "window_reqs", "window_pct", "transition", "delta"])
        for domain in DOMAIN_ORDER:
            d = data.get(domain)
            if d is None:
                continue
            for W in windows:
                pct = W / per_seg * 100.0
                vals = [m for m, _ in d[W]]
                for (a, b), label in zip(TRANSITIONS, TRANSITION_LABELS):
                    delta = vals[b] - vals[a]
                    w.writerow(
                        [
                            domain,
                            W,
                            f"{pct:.2g}%",
                            label,
                            "" if np.isnan(delta) else f"{delta:+.4f}",
                        ]
                    )
    print(f"  CSV: {delta_csv}")


def _domain_style(domain: str) -> dict:
    is_anchor = domain == ANCHOR_DOMAIN
    return dict(
        color=DOMAIN_COLORS[domain],
        linewidth=3.0 if is_anchor else 1.7,
        markersize=9 if is_anchor else 6,
        label=f"{domain}" + (" (anchor)" if is_anchor else ""),
    )


def _smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def _draw_trajectory_panel(ax, acc_lens, seg_idx, segs, domain_segs,
                           data, W, mode="start"):
    """Top panel: full smoothed acc_len trajectory across all 20 segments
    with ▲ markers at the first-W-reqs window of each segment (for the
    "start AL" data points that feed the bottom round-progression panels).
    Domain-colored shading + R2/R3/R4 dividers.

    mode='start' marks the first-W bins; mode='delta' marks the same plus
    arrows between consecutive rounds within a domain showing the Δ."""
    sm = _smooth(acc_lens, 200)
    x_steps = np.arange(len(acc_lens))
    x_sm = x_steps[len(x_steps) - len(sm):]

    seg_step_ranges = []
    for s_i in range(len(segs)):
        s_mask = seg_idx == s_i
        if s_mask.any():
            seg_step_ranges.append((int(np.argmax(s_mask)),
                                    int(len(s_mask) - 1 - np.argmax(s_mask[::-1]))))
        else:
            seg_step_ranges.append((0, 0))

    for s_i, (segname, _, _) in enumerate(segs):
        s0, s1 = seg_step_ranges[s_i]
        if s1 <= s0:
            continue
        domain = segname.split("/")[-1]
        round_n = (s_i // 5) + 1
        alpha = {1: 0.10, 2: 0.18, 3: 0.13, 4: 0.22}.get(round_n, 0.10)
        ax.axvspan(s0, s1, alpha=alpha,
                   color=DOMAIN_COLORS.get(domain, "#999"), zorder=0)
        if s_i > 0 and s_i % 5 == 0:
            ax.axvline(s0, color="#1a73e8", linestyle="--",
                       alpha=0.45, linewidth=1.0, zorder=1)
            ax.text(s0 + 1, 1.005, f"R{round_n} starts",
                    color="#1a73e8", fontsize=8.5, fontweight="bold",
                    va="bottom", transform=ax.get_xaxis_transform(),
                    zorder=10)

    ax.plot(x_sm, sm, color="#34495e", linewidth=1.0, alpha=0.85, zorder=4)

    # Markers: for each (domain, round), place a ▲ at the first-W requests
    # of that domain's segment (= the start-AL value used in bottom panels).
    for domain, segs_for_d in domain_segs.items():
        if domain not in DOMAIN_ORDER:
            continue
        col = DOMAIN_COLORS.get(domain, "#444")
        d_data = data.get(domain)
        if d_data is None:
            continue
        for r_i, sg in enumerate(segs_for_d[:N_ROUNDS]):
            try:
                mean_al, _ = d_data[W][r_i]
            except (KeyError, IndexError):
                continue
            if not np.isfinite(mean_al):
                continue
            s0, _ = seg_step_ranges[sg]
            ax.plot(s0, mean_al, marker="^", color=col, markersize=8,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=8)

    domain_handles = [
        plt.Line2D([], [], color=DOMAIN_COLORS[d], marker="s",
                   markersize=10, linestyle="None", label=d)
        for d in DOMAIN_ORDER
    ] + [
        plt.Line2D([], [], color="#444", marker="^", markersize=8,
                   linestyle="None", label=f"start AL (first {W} reqs)"),
    ]
    ax.legend(handles=domain_handles, loc="lower right",
              fontsize=8, framealpha=0.95, ncol=2)
    ax.set_xlim(0, len(acc_lens))
    ax.set_ylim(0, max(sm.max() * 1.10, 4.0))
    ax.set_xlabel("trainer step (across all 20 segments)")
    ax.set_ylabel("smoothed acc_len  (window=200)")
    ax.set_title("Live-AL trajectory  "
                 f"(▲ = start-AL data point used in bottom panels for W={W})")
    ax.grid(True, linestyle=":", alpha=0.3)


def plot_starts(
    data: dict[str, dict[int, list[tuple[float, int]]]],
    windows: list[int],
    per_seg: int,
    out_path: Path,
    acc_lens=None,
    seg_idx=None,
    segs=None,
    domain_segs=None,
) -> None:
    """User-requested 2026-05-07 layout: top trajectory + bottom 1×N panels.

    If acc_lens/seg_idx/segs/domain_segs provided, draws the full trajectory
    on top with start-AL markers; otherwise falls back to bottom-only.
    """
    has_traj = all(x is not None for x in [acc_lens, seg_idx, segs, domain_segs])
    if has_traj:
        fig = plt.figure(figsize=(max(15, 5 * len(windows)), 11))
        gs = fig.add_gridspec(2, len(windows),
                              height_ratios=[1.0, 1.0], hspace=0.32)
        ax_traj = fig.add_subplot(gs[0, :])
        bottom_axes = [fig.add_subplot(gs[1, i]) for i in range(len(windows))]
        # Use the central / largest window for marker reference
        ref_W = windows[len(windows) // 2]
        _draw_trajectory_panel(ax_traj, acc_lens, seg_idx, segs,
                               domain_segs, data, ref_W, mode="start")
    else:
        fig, bottom_axes = plt.subplots(
            1, len(windows), figsize=(5 * len(windows), 5), sharey=True
        )
        bottom_axes = list(np.atleast_1d(bottom_axes))

    rounds = list(range(1, N_ROUNDS + 1))
    for ax, W in zip(bottom_axes, windows):
        for domain in DOMAIN_ORDER:
            d = data.get(domain)
            if d is None:
                continue
            ys = [m for m, _ in d[W]]
            ax.plot(rounds, ys, "o-", **_domain_style(domain))
            for r, y in zip(rounds, ys):
                if np.isfinite(y):
                    ax.text(r, y + 0.07, f"{y:.2f}", ha="center", va="bottom",
                            fontsize=8, color=DOMAIN_COLORS[domain],
                            fontweight="bold" if domain == ANCHOR_DOMAIN else "normal")
        pct = W / per_seg * 100.0
        ax.set_title(f"W = {W} reqs (~{pct:.2g}%)", fontsize=10)
        ax.set_xlabel("round occurrence")
        ax.set_xticks(rounds)
        ax.grid(True, linestyle=":", alpha=0.4)
    bottom_axes[0].set_ylabel("start AL  (mean acc_len in first W reqs of segment)")
    bottom_axes[-1].legend(loc="lower right", fontsize=8)
    run_tag = out_path.parent.name
    fig.suptitle(
        f"{run_tag}: per-round start AL across 5 domains × 3 window sizes\n"
        f"{'Top = full live-AL trajectory with start markers (W=' + str(windows[len(windows)//2]) + ');  Bottom = round progression per W' if has_traj else ''}\n"
        "(bold = code anchor with identical prompts every round)",
        fontsize=11, fontweight="bold",
    )
    if not has_traj:
        plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  PNG: {out_path}")


def plot_deltas(
    data: dict[str, dict[int, list[tuple[float, int]]]],
    windows: list[int],
    per_seg: int,
    out_path: Path,
    acc_lens=None,
    seg_idx=None,
    segs=None,
    domain_segs=None,
) -> None:
    has_traj = all(x is not None for x in [acc_lens, seg_idx, segs, domain_segs])
    if has_traj:
        fig = plt.figure(figsize=(max(15, 5 * len(windows)), 11))
        gs = fig.add_gridspec(2, len(windows),
                              height_ratios=[1.0, 1.0], hspace=0.32)
        ax_traj = fig.add_subplot(gs[0, :])
        bottom_axes = [fig.add_subplot(gs[1, i]) for i in range(len(windows))]
        ref_W = windows[len(windows) // 2]
        _draw_trajectory_panel(ax_traj, acc_lens, seg_idx, segs,
                               domain_segs, data, ref_W, mode="start")
    else:
        fig, bottom_axes = plt.subplots(
            1, len(windows), figsize=(5 * len(windows), 5), sharey=True
        )
        bottom_axes = list(np.atleast_1d(bottom_axes))

    transitions_x = list(range(1, len(TRANSITIONS) + 1))
    for ax, W in zip(bottom_axes, windows):
        for domain in DOMAIN_ORDER:
            d = data.get(domain)
            if d is None:
                continue
            vals = [m for m, _ in d[W]]
            deltas = [vals[b] - vals[a] for a, b in TRANSITIONS]
            ax.plot(transitions_x, deltas, "o-", **_domain_style(domain))
            for tx, delta in zip(transitions_x, deltas):
                if np.isfinite(delta):
                    ax.text(tx, delta + 0.05, f"{delta:+.2f}", ha="center",
                            va="bottom", fontsize=8,
                            color=DOMAIN_COLORS[domain],
                            fontweight="bold" if domain == ANCHOR_DOMAIN else "normal")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        pct = W / per_seg * 100.0
        ax.set_title(f"W = {W} reqs (~{pct:.2g}%)", fontsize=10)
        ax.set_xlabel("round transition")
        ax.set_xticks(transitions_x)
        ax.set_xticklabels(TRANSITION_LABELS)
        ax.grid(True, linestyle=":", alpha=0.4)
    bottom_axes[0].set_ylabel("Δ start AL  (next round start − this round start;  >0 = capability gain)")
    bottom_axes[-1].legend(loc="upper right", fontsize=8)
    run_tag = out_path.parent.name
    fig.suptitle(
        f"{run_tag}: inter-round Δ in start AL (saturation curve slope)\n"
        f"{'Top = full live-AL trajectory; ▲ = start-AL points whose successive differences form the bottom Δ curves (W=' + str(windows[len(windows)//2]) + ')' if has_traj else ''}\n"
        "(positive = model gained capability across rounds; smaller = more saturated)",
        fontsize=11, fontweight="bold",
    )
    if not has_traj:
        plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Aurora results dir (must contain acc_len_per_step.tsv + traffic_timeline.csv)",
    )
    ap.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="output path prefix; produces <prefix>__{start,delta}.{png,csv}",
    )
    ap.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=DEFAULT_WINDOWS,
        help=f"window sizes in reqs (default: {DEFAULT_WINDOWS})",
    )
    args = ap.parse_args()

    tsv_path = args.results_dir / "acc_len_per_step.tsv"
    timeline_path = args.results_dir / "traffic_timeline.csv"
    if not tsv_path.exists() or not timeline_path.exists():
        print(
            f"FATAL: tsv or timeline missing under {args.results_dir}", file=sys.stderr
        )
        return 1

    acc_lens, step_ts = parse_acc_len_tsv(tsv_path)
    if step_ts is None:
        print("FATAL: tsv lacks parseable timestamps", file=sys.stderr)
        return 1

    segs = load_segments(timeline_path)
    per_seg = per_seg_requests_from_timeline(timeline_path, default=PER_SEG_DEFAULT)
    cum_req, seg_idx = steps_to_cum_requests_ts(step_ts, segs, per_seg=per_seg)
    within_reqs = cum_req - seg_idx.astype(float) * per_seg

    domain_segs: dict[str, list[int]] = defaultdict(list)
    for i, (seg_name, _, _) in enumerate(segs):
        domain_segs[seg_name.split("/")[-1]].append(i)

    data = compute_starts(acc_lens, seg_idx, within_reqs, domain_segs, args.windows)
    print_tables(data, args.windows, per_seg)
    write_csvs(data, args.windows, per_seg, args.out_prefix)
    plot_starts(
        data,
        args.windows,
        per_seg,
        args.out_prefix.with_name(args.out_prefix.name + "__start.png"),
        acc_lens=acc_lens,
        seg_idx=seg_idx,
        segs=segs,
        domain_segs=domain_segs,
    )
    plot_deltas(
        data,
        args.windows,
        per_seg,
        args.out_prefix.with_name(args.out_prefix.name + "__delta.png"),
        acc_lens=acc_lens,
        seg_idx=seg_idx,
        segs=segs,
        domain_segs=domain_segs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
