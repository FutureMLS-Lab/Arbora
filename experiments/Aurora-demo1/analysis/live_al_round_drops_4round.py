#!/usr/bin/env python3
"""4-round **live-AL** re-entry drops for the phase6_4round_codereuse run.

**Live AL signal** — reads ``al_segment_bins.csv`` (which contains both
``pct_1`` and ``reqs_1000`` binnings produced by ``al_segment_bins.py``), so
the AL values come from the trainer's per-step log on **training prompts**.
This is NOT the frozen-eval bench wave — for that, see
``forgetting_metrics_4round.py`` (consumes
``frozen_eval_trajectory_phase6_4round_codereuse.csv``).

For each binning kind (default = both ``reqs_1000`` and ``pct_1``), and for
each of the 5 domains and each cross-round transition (R1→R2, R2→R3, R3→R4)
it computes:

    drop = mean_AL[start of next round's first bin]
         − mean_AL[end of prior round's last bin]
         (negative = forgot across rounds)

where "last bin" / "first bin" depends on the binning kind:

| bin kind   | first bin                | last bin                              |
|------------|--------------------------|---------------------------------------|
| reqs_1000  | first 1 000 reqs (idx 0) | last 1 000 reqs (idx 23 @ PER_SEG=24K) |
| pct_1      | first 1% (idx 0, ~240 reqs at PER_SEG=24K) | last 1% (idx 99) |

The two binnings answer slightly different questions:
- **reqs_1000**: smoother (more steps per bin → lower noise), useful for
  cross-segment-length comparisons (the "1k requests" unit is absolute).
- **pct_1**: finer-grained (4× fewer steps per bin), useful for
  segment-length-normalised comparisons across runs with different PER_SEG.

**CRITICAL — prompt-set asymmetry across rounds (TRAFFIC_SEQ design)**:

The ``phase6_4round_codereuse`` TRAFFIC_SEQ alternates round1/* and round2/*
prompts on a 4-round schedule, **deliberately**:

    R1 = round1/{math,code,cs,fin,chat}
    R2 = round2/{math,code,cs,fin,chat}    (fresh prompts vs R1)
    R3 = round1/{...} repeated             (SAME prompts as R1)
    R4 = round2/{...} repeated             (SAME prompts as R2)

(Code domain is shared — round1/code.jsonl is anchor: same byte-identical
prompts every round. Non-anchor domains alternate r1/r2 subsets above.)

Consequence for the 3 drops this script computes:

| transition | end-prior round | start-next round   | semantics                                          |
|------------|-----------------|--------------------|----------------------------------------------------|
| ΔR1→R2     | R1 (round1/*)   | R2 (round2/*)      | **TRUE forgetting** — fresh prompts probe retention |
| ΔR2→R3     | R2 (round2/*)   | R3 = R1 (round1/*) | **RECALL on previously-seen R1 prompts** (not pure forgetting) |
| ΔR3→R4     | R3 = R1 prompts | R4 = R2 prompts    | **RECALL on previously-seen R2 prompts** (not pure forgetting) |

Phase 6 Qwen low ceiling masked this — small positive drops on R2→R3/R3→R4
read as "more forgetting after more isolation". Phase 7 Llama high ceiling
exposes negative drops (e.g., chat ΔR2→R3 = -0.070) because cumulative
training + recall on already-seen prompts can land *above* end-of-R2 on a
high-ceiling model. **Negative ΔR2→R3 / ΔR3→R4 is not noise — it's the
recall signal showing through.**

For paper claims about "forgetting", use ΔR1→R2 only. ΔR2→R3 / ΔR3→R4
should be labeled as recall, not forgetting.

Output (per binning kind):
- stdout: 5×3 drop table
- CSV   : ``<prefix>__<bin_kind>.csv`` (5×3 rows with end/start raw values)
- PNG   : ``<prefix>__<bin_kind>.png`` (grouped bar, 5 domains × 3 transitions)

Usage:
    python analysis/live_al_round_drops_4round.py \
        --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round
    # → produces:
    #   <prefix>__reqs_1000.csv / .png
    #   <prefix>__pct_1.csv     / .png
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
TRANSITIONS = ["R1→R2", "R2→R3", "R3→R4"]

# Bin-kind → human-readable units shown on plot ylabel.
BIN_KIND_LABELS = {
    "reqs_1000": "last / first 1 000 reqs of segment",
    "pct_1": "last / first 1% of segment (≈240 reqs @ PER_SEG=24K)",
}


def load_segment_bins(csv_path: Path, bin_kind: str) -> dict[int, dict]:
    """seg_idx → {segment, first, last} for one binning kind.

    Auto-detects last-bin index per segment (handles different PER_SEG
    runs without hardcoding).
    """
    max_idx_by_seg: dict[int, int] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            max_idx_by_seg[s] = max(max_idx_by_seg.get(s, -1), idx)
    if not max_idx_by_seg:
        return {}

    seg_data: dict[int, dict] = defaultdict(dict)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            seg_data[s]["segment"] = row["segment"]
            if idx == 0:
                seg_data[s]["first"] = float(row["mean_AL"])
            elif idx == max_idx_by_seg[s]:
                seg_data[s]["last"] = float(row["mean_AL"])
    return dict(seg_data)


def compute_drops(seg_data: dict[int, dict]) -> dict[str, list[dict]]:
    """domain → [{transition, end_prior, start_next, drop} for each R→R+1]."""
    domain_segs: dict[str, list[int]] = defaultdict(list)
    for s in sorted(seg_data.keys()):
        domain_segs[seg_data[s]["segment"].split("/")[-1]].append(s)

    out: dict[str, list[dict]] = {}
    for domain in DOMAIN_ORDER:
        segs = domain_segs.get(domain, [])
        if len(segs) < 2:
            # Need at least 2 round occurrences for any transition.
            print(f"  WARN: {domain} has only {len(segs)} segments; skipping (need >=2)")
            continue
        # Phase 7 lesson: 86046 4round only ran 18/20 segs (R4 fin/chat skipped).
        # Output ALL available transitions for this domain rather than skipping the
        # whole domain when one column is missing. n_available = len(segs) - 1.
        if len(segs) < 4:
            print(
                f"  NOTE: {domain} has {len(segs)} segments (partial run); "
                f"emitting {len(segs) - 1} transitions only"
            )
        rows = []
        n_transitions = min(len(segs) - 1, 3)  # cap at 3 (R1→R2, R2→R3, R3→R4)
        for ra, rb, label in zip(
            range(n_transitions), range(1, n_transitions + 1), TRANSITIONS[:n_transitions]
        ):
            end_prior = seg_data[segs[ra]]["last"]
            start_next = seg_data[segs[rb]]["first"]
            rows.append(
                {
                    "transition": label,
                    "end_prior": end_prior,
                    "start_next": start_next,
                    "drop": start_next - end_prior,
                }
            )
        out[domain] = rows
    return out


def write_csv(drops: dict[str, list[dict]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "transition", "end_prior", "start_next", "drop"])
        for domain in DOMAIN_ORDER:
            for row in drops.get(domain, []):
                w.writerow(
                    [
                        domain,
                        row["transition"],
                        f"{row['end_prior']:.4f}",
                        f"{row['start_next']:.4f}",
                        f"{row['drop']:+.4f}",
                    ]
                )
    print(f"  CSV: {out_path}")


def print_table(drops: dict[str, list[dict]], bin_kind: str) -> None:
    print(f"=== bin_kind = {bin_kind} ===")
    print(
        f"{'domain':<12} | "
        f"{'end_R1':>6} {'start_R2':>8} {'ΔR1→R2':>8} | "
        f"{'end_R2':>6} {'start_R3':>8} {'ΔR2→R3':>8} | "
        f"{'end_R3':>6} {'start_R4':>8} {'ΔR3→R4':>8}"
    )
    print("-" * 105)
    for domain in DOMAIN_ORDER:
        rows = drops.get(domain, [])
        if not rows:
            continue
        parts = [f"{domain:<12}"]
        for r in rows:
            parts.append(
                f"{r['end_prior']:>6.3f} {r['start_next']:>8.3f} {r['drop']:>+8.3f}"
            )
        print(" | ".join(parts))


DOMAIN_COLORS = {
    "math": "#1f77b4",
    "code": "#ff7f0e",
    "commonsense": "#2ca02c",
    "finance": "#d62728",
    "chat": "#9467bd",
}


def _draw_bar_panel(ax, drops, bin_kind):
    domains_present = [d for d in DOMAIN_ORDER if d in drops]
    n_dom = len(domains_present)
    n_tr = len(TRANSITIONS)
    bar_w = 0.8 / n_tr
    x = np.arange(n_dom)
    transition_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, label in enumerate(TRANSITIONS):
        vals, bar_xs = [], []
        for di, d in enumerate(domains_present):
            if i < len(drops[d]):
                vals.append(drops[d][i]["drop"])
                bar_xs.append(x[di] + (i - (n_tr - 1) / 2.0) * bar_w)
        if not vals:
            continue
        ax.bar(bar_xs, vals, width=bar_w, label=label,
               color=transition_colors[i],
               alpha=0.88, edgecolor="white", linewidth=0.7)
        for off, v in zip(bar_xs, vals):
            ax.text(off, v + 0.012 * np.sign(v) + 0.005, f"{v:+.2f}",
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8, alpha=0.9)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(domains_present, fontsize=10)
    unit_label = BIN_KIND_LABELS.get(bin_kind, bin_kind)
    ax.set_ylabel(f"AL drop = start_next - end_prior  (drop < 0 = forgot)\n[{unit_label}]")
    ax.set_xlabel("domain")
    ax.set_title("Cross-round re-entry drop per (domain, transition)\n"
                 "drop = next round start - prev round end; values < 0 mean forgot")
    ax.legend(loc="upper left", fontsize=9, title="round transition", framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.3)


def _draw_trajectory_panel(ax, csv_path, bin_kind, drops):
    """LEFT: live-AL trajectory across all 20 segments, with ▼/▲ markers
    at the (end_prior, start_next) data points used in the bar panel."""
    rows = list(csv.DictReader(open(csv_path)))
    # Order rows per (seg_idx, bin_idx) and pull mean_AL into a flat
    # trajectory by concatenating per-seg bins in segment order.
    seg_bins: dict[int, dict[int, dict]] = defaultdict(dict)
    seg_name: dict[int, str] = {}
    for r in rows:
        if r["bin_kind"] != bin_kind:
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        seg_bins[s][idx] = r
        seg_name[s] = r["segment"]
    seg_idxs = sorted(seg_bins.keys())
    if not seg_idxs:
        ax.text(0.5, 0.5, "(no bins)", ha="center", va="center",
                transform=ax.transAxes)
        return

    # Build a per-bin x-axis: each segment's bins occupy a step block on the
    # x-axis. Use cumulative bin count so segments line up sequentially.
    x_vals = []
    y_vals = []
    seg_x_starts = {}
    seg_x_ends = {}
    cur_x = 0
    for s in seg_idxs:
        bins = seg_bins[s]
        sorted_idx = sorted(bins.keys())
        seg_x_starts[s] = cur_x
        for idx in sorted_idx:
            mean_al = float(bins[idx]["mean_AL"])
            if mean_al > 0:  # skip warmup zeros
                x_vals.append(cur_x)
                y_vals.append(mean_al)
            cur_x += 1
        seg_x_ends[s] = cur_x - 1

    x_arr = np.array(x_vals)
    y_arr = np.array(y_vals)

    # Domain shading per segment, with R-round darker for higher rounds.
    total_x = cur_x
    for s in seg_idxs:
        segname = seg_name[s]
        domain = segname.split("/")[-1]
        x0 = seg_x_starts[s]
        x1 = seg_x_ends[s]
        # Round detection: for 4round_codereuse, sequential round# = (s // 5) + 1
        round_n = (s // 5) + 1
        alpha = {1: 0.10, 2: 0.18, 3: 0.13, 4: 0.22}.get(round_n, 0.10)
        ax.axvspan(x0, x1, alpha=alpha,
                   color=DOMAIN_COLORS.get(domain, "#999"),
                   zorder=0)
        # Round divider lines
        if s > 0 and s % 5 == 0:
            ax.axvline(x0, color="#1a73e8", linestyle="--",
                       alpha=0.45, linewidth=1.0, zorder=1)
            ax.text(x0 + 1, 1.005, f"R{round_n} starts",
                    color="#1a73e8", fontsize=8.5, fontweight="bold",
                    va="bottom", transform=ax.get_xaxis_transform(),
                    zorder=10)

    # Plot trajectory
    ax.plot(x_arr, y_arr, color="#34495e", linewidth=1.0, alpha=0.85,
            zorder=4, label="binned mean AL")

    # Markers: for each (domain, transition), mark end_prior (▼) at the
    # last bin of seg_prior and start_next (▲) at first bin of seg_next.
    # Reverse-engineer from drops + segment ordering.
    seg_by_dr: dict[tuple[str, int], int] = {}
    domain_seq: dict[str, list[int]] = defaultdict(list)
    for s in seg_idxs:
        d = seg_name[s].split("/")[-1]
        if d in DOMAIN_ORDER:
            domain_seq[d].append(s)
    for d, segs in domain_seq.items():
        for r_idx, sg in enumerate(segs):
            seg_by_dr[(d, r_idx)] = sg
    for d, rows_d in drops.items():
        if d not in DOMAIN_ORDER:
            continue
        col = DOMAIN_COLORS.get(d, "#444")
        for ti, row in enumerate(rows_d):
            sg_prior = seg_by_dr.get((d, ti))
            sg_next = seg_by_dr.get((d, ti + 1))
            if sg_prior is None or sg_next is None:
                continue
            # Find x of last bin of sg_prior with mean_AL > 0
            last_bins = sorted(seg_bins[sg_prior].keys())
            for idx in reversed(last_bins):
                if float(seg_bins[sg_prior][idx]["mean_AL"]) > 0:
                    x_end = seg_x_starts[sg_prior] + idx
                    y_end = float(seg_bins[sg_prior][idx]["mean_AL"])
                    break
            else:
                continue
            # Find x of first bin of sg_next with mean_AL > 0
            first_bins = sorted(seg_bins[sg_next].keys())
            for idx in first_bins:
                if float(seg_bins[sg_next][idx]["mean_AL"]) > 0:
                    x_start = seg_x_starts[sg_next] + idx
                    y_start = float(seg_bins[sg_next][idx]["mean_AL"])
                    break
            else:
                continue
            ax.plot(x_end, y_end, marker="v", color=col,
                    markersize=8, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=8)
            ax.plot(x_start, y_start, marker="^", color=col,
                    markersize=8, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=8)

    # Domain legend (separate from transition legend in bar panel)
    legend_handles = [
        plt.Line2D([], [], color=DOMAIN_COLORS[d], marker="s",
                   markersize=10, linestyle="None", label=d)
        for d in DOMAIN_ORDER
    ]
    legend_handles.append(plt.Line2D([], [], color="#444", marker="v",
                                     markersize=8, linestyle="None",
                                     label="end_prior bin"))
    legend_handles.append(plt.Line2D([], [], color="#444", marker="^",
                                     markersize=8, linestyle="None",
                                     label="start_next bin"))
    ax.legend(handles=legend_handles, loc="lower right",
              fontsize=8.5, framealpha=0.95, ncol=2)

    ax.set_xlim(0, total_x)
    if y_arr.size:
        ax.set_ylim(0, max(y_arr.max() * 1.10, 4.0))
    ax.set_xlabel(f"bin index across all 20 segments (binning = {bin_kind})")
    ax.set_ylabel("binned mean acc_len")
    ax.set_title("Live-AL trajectory  "
                 "(▼ = end_prior_round; ▲ = start_next_round; drop = ▲ − ▼; ▲ < ▼ means forgot)")
    ax.grid(True, linestyle=":", alpha=0.3)


def plot_grouped_bars(
    drops: dict[str, list[dict]], out_path: Path, bin_kind: str,
    csv_path: Path | None = None
) -> None:
    """Combined trajectory + bar layout per user-requested 2026-05-07
    convention: LEFT = full live-AL trajectory across all 20 segments
    with markers at the end_prior_round and start_next_round bins (the
    data points feeding the bar drops); RIGHT = grouped bar chart of
    cross-round transition drops per domain.

    Same domain color across both panels (markers on left ↔ bars on right
    inherit the same scheme). Falls back to bar-only if csv_path is None."""
    if csv_path is not None and csv_path.exists():
        fig = plt.figure(figsize=(20, 6.0))
        gs = fig.add_gridspec(1, 2, width_ratios=[2.4, 1.0], wspace=0.18)
        ax_traj = fig.add_subplot(gs[0])
        ax_bar = fig.add_subplot(gs[1])
        _draw_trajectory_panel(ax_traj, csv_path, bin_kind, drops)
        _draw_bar_panel(ax_bar, drops, bin_kind)
        run_tag = csv_path.parent.name
        fig.suptitle(
            f"{run_tag}: live-AL cross-round drops with trajectory companion\n"
            f"bin_kind = {bin_kind}; drop = next_round_start - prev_round_end (drop < 0 = forgot)\n"
            f"ΔR1→R2 = forgetting on fresh round2 prompts;    "
            f"ΔR2→R3 / ΔR3→R4 = recall on previously-seen R1/R2 prompts (same prompts re-exposed)",
            fontsize=11, fontweight="bold", y=1.04,
        )
    else:
        fig, ax_bar = plt.subplots(figsize=(10, 5))
        _draw_bar_panel(ax_bar, drops, bin_kind)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="al_segment_bins.csv from al_segment_bins.py",
    )
    ap.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="output path prefix; produces <prefix>__<bin_kind>.{csv,png}",
    )
    ap.add_argument(
        "--bin-kinds",
        nargs="+",
        default=["reqs_1000", "pct_1"],
        help="which binnings to process (default: both)",
    )
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"FATAL: {args.csv} missing", file=sys.stderr)
        return 1

    n_ok = 0
    for bin_kind in args.bin_kinds:
        seg_data = load_segment_bins(args.csv, bin_kind)
        if not seg_data:
            print(f"WARN: no rows with bin_kind={bin_kind}, skipping")
            continue
        drops = compute_drops(seg_data)
        if not drops:
            print(f"WARN: no domain has 4 segments at bin_kind={bin_kind}, skipping")
            continue
        print()
        print_table(drops, bin_kind)
        suffix = f"__{bin_kind}"
        write_csv(
            drops, args.out_prefix.with_name(args.out_prefix.name + suffix + ".csv")
        )
        plot_grouped_bars(
            drops,
            args.out_prefix.with_name(args.out_prefix.name + suffix + ".png"),
            bin_kind,
            csv_path=args.csv,
        )
        n_ok += 1

    if n_ok == 0:
        print("FATAL: no binning produced output", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
