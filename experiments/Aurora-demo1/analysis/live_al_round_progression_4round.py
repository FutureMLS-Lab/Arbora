#!/usr/bin/env python3
"""4-round per-domain start/end AL progression for phase6_4round_codereuse.

Reads ``al_segment_bins.csv`` (both ``pct_1`` and ``reqs_1000`` binnings) and
plots, for each of the 5 domains:

  - **start** = mean_AL of first bin in the domain's segment (cold-start of
    the segment, after 4 segments of other domains)
  - **end** = mean_AL of last bin in the domain's segment (after a full
    24K-req segment of training on this domain)

across the 4 round occurrences (R1, R2, R3, R4). Diminishing-return /
saturation patterns show up here directly: if start values plateau, model
isn't gaining new capability from the n-th repeat-exposure.

The **code domain is the anchor** — uses the same round1/code.jsonl prompts
all 4 rounds — so its 4 starts/ends form a clean "epoch 4 of same prompts"
trajectory. Non-anchor domains alternate round1/* and round2/* prompts,
so their 4 trajectories include both "epoch effects" and "prompt-shift
effects" mixed together.

Output:
- stdout: code-anchor 4-round start/end table (pct_1 + reqs_1000)
- PNG   : 2-panel figure (pct_1 left / reqs_1000 right), 5 domains × {start, end}

Usage:
    python analysis/live_al_round_progression_4round.py \
        --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_progression.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#3b7dd8",
    "code": "#e87c1f",
    "commonsense": "#5fab4a",
    "finance": "#c2453d",
    "chat": "#8c5fc4",
}
ANCHOR_DOMAIN = "code"


def load_seg_data(csv_path: Path, bin_kind: str) -> dict[int, dict]:
    max_idx: dict[int, int] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            max_idx[s] = max(max_idx.get(s, -1), idx)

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
            elif idx == max_idx[s]:
                seg_data[s]["last"] = float(row["mean_AL"])
    return dict(seg_data)


def domain_round_data(seg_data: dict[int, dict]) -> dict[str, dict[str, list[float]]]:
    """domain → {'starts': [4 floats], 'ends': [4 floats]}.

    Missing first/last bin (e.g. seg 0's first bin if trainer hadn't yet emitted
    acc_len during the first 240 reqs of warmup) → NaN, so matplotlib skips it.
    """
    domain_segs: dict[str, list[int]] = defaultdict(list)
    for s in sorted(seg_data.keys()):
        domain_segs[seg_data[s]["segment"].split("/")[-1]].append(s)

    out: dict[str, dict[str, list[float]]] = {}
    nan = float("nan")
    for domain in DOMAIN_ORDER:
        segs = domain_segs.get(domain, [])
        if len(segs) < 4:
            continue
        out[domain] = {
            "starts": [seg_data[s].get("first", nan) for s in segs[:4]],
            "ends": [seg_data[s].get("last", nan) for s in segs[:4]],
        }
    return out


def _fmt(v: float) -> str:
    import math

    return "  N/A " if math.isnan(v) else f"{v:>6.3f}"


def print_anchor_table(csv_path: Path) -> None:
    print(
        f"=== anchor domain '{ANCHOR_DOMAIN}': 4-round start/end (same prompts every round) ==="
    )
    print(
        f"{'bin_kind':<12} | "
        f"{'R1 start':>8} {'R1 end':>7} | "
        f"{'R2 start':>8} {'R2 end':>7} | "
        f"{'R3 start':>8} {'R3 end':>7} | "
        f"{'R4 start':>8} {'R4 end':>7}"
    )
    print("-" * 105)
    for bin_kind in ["pct_1", "reqs_1000"]:
        seg_data = load_seg_data(csv_path, bin_kind)
        d = domain_round_data(seg_data).get(ANCHOR_DOMAIN)
        if d is None:
            continue
        parts = [f"{bin_kind:<12}"]
        for s, e in zip(d["starts"], d["ends"]):
            parts.append(f"{_fmt(s):>8} {_fmt(e):>7}")
        print(" | ".join(parts))


def plot_progression(csv_path: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    rounds = [1, 2, 3, 4]

    for ax, bin_kind in zip(axes, ["pct_1", "reqs_1000"]):
        seg_data = load_seg_data(csv_path, bin_kind)
        per_domain = domain_round_data(seg_data)

        for domain in DOMAIN_ORDER:
            d = per_domain.get(domain)
            if d is None:
                continue
            color = DOMAIN_COLORS[domain]
            is_anchor = domain == ANCHOR_DOMAIN
            lw_end = 3.2 if is_anchor else 1.7
            lw_start = 2.6 if is_anchor else 1.2
            mk_end = 9 if is_anchor else 6
            mk_start = 8 if is_anchor else 5
            label_end = f"{domain} end" + (" (anchor)" if is_anchor else "")
            label_start = f"{domain} start" + (" (anchor)" if is_anchor else "")
            ax.plot(
                rounds,
                d["ends"],
                "o-",
                color=color,
                linewidth=lw_end,
                markersize=mk_end,
                label=label_end,
            )
            ax.plot(
                rounds,
                d["starts"],
                "s--",
                color=color,
                linewidth=lw_start,
                markersize=mk_start,
                alpha=0.75,
                label=label_start,
            )

        ax.set_title(f"bin_kind = {bin_kind}", fontsize=11)
        ax.set_xlabel("round occurrence (R1 = 1st time domain seen, R4 = 4th)")
        ax.set_xticks(rounds)
        ax.grid(True, linestyle=":", alpha=0.4)

    axes[0].set_ylabel("mean AL  (start = first bin, end = last bin of segment)")
    axes[1].legend(loc="lower right", fontsize=7, ncol=2)

    fig.suptitle(
        "phase6_4round_codereuse: per-round start/end live AL trajectory\n"
        "(bold = code anchor with identical prompts every round; "
        "thin = non-anchor domains alternating r1/r2 prompts)",
        fontsize=11,
    )
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  PNG: {out_path}")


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
    ap.add_argument("--out", type=Path, required=True, help="output PNG path")
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"FATAL: {args.csv} missing", file=sys.stderr)
        return 1

    print_anchor_table(args.csv)
    plot_progression(args.csv, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
