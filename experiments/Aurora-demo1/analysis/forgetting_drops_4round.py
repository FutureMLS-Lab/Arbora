#!/usr/bin/env python3
"""4-round live-AL re-entry drops for the phase6_4round_codereuse run.

Reads ``al_segment_bins.csv`` (with reqs_1000 binning) and computes, for each
of the 5 domains and each cross-round transition (R1→R2, R2→R3, R3→R4):

    drop = mean_AL[end of prior round's last 1k bin]
         − mean_AL[start of next round's first 1k bin]

A positive drop means the model "forgot" some of its capability on that
domain during the 4 segments spent on other domains in between. (The code
domain is the anchor — same round1/code.jsonl prompts every round — so its
drops are pure forgetting on a fixed prompt set; non-anchor domains alternate
between round1/* and round2/* prompts so their drops conflate forgetting
with prompt-distribution shift.)

Output:
- stdout: 5×3 drop table
- CSV   : same table with end/start raw values
- PNG   : grouped bar chart (5 domains × 3 transitions)

Usage:
    python analysis/forgetting_drops_4round.py \
        --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/forgetting_drops_4round
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math":        "#3b7dd8",
    "code":        "#e87c1f",
    "commonsense": "#5fab4a",
    "finance":     "#c2453d",
    "chat":        "#8c5fc4",
}
TRANSITIONS = ["R1→R2", "R2→R3", "R3→R4"]


def load_segment_bins(csv_path: Path) -> dict[int, dict]:
    """Return seg_idx → {segment, first, last} from reqs_1000 binning."""
    seg_data: dict[int, dict] = defaultdict(dict)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != "reqs_1000":
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            seg_data[s]["segment"] = row["segment"]
            if idx == 0:
                seg_data[s]["first"] = float(row["mean_AL"])
            elif idx == 23:
                seg_data[s]["last"] = float(row["mean_AL"])
    return seg_data


def compute_drops(seg_data: dict[int, dict]) -> dict[str, list[dict]]:
    """domain → [{transition, end_prior, start_next, drop} for each R→R+1]."""
    domain_segs: dict[str, list[int]] = defaultdict(list)
    for s in sorted(seg_data.keys()):
        domain_segs[seg_data[s]["segment"].split("/")[-1]].append(s)

    out: dict[str, list[dict]] = {}
    for domain in DOMAIN_ORDER:
        segs = domain_segs.get(domain, [])
        if len(segs) < 4:
            print(f"WARN: {domain} has only {len(segs)} segments; skipping")
            continue
        rows = []
        for ra, rb, label in zip([0, 1, 2], [1, 2, 3], TRANSITIONS):
            end_prior  = seg_data[segs[ra]]["last"]
            start_next = seg_data[segs[rb]]["first"]
            rows.append({
                "transition": label,
                "end_prior":  end_prior,
                "start_next": start_next,
                "drop":       end_prior - start_next,
            })
        out[domain] = rows
    return out


def write_csv(drops: dict[str, list[dict]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "transition", "end_prior", "start_next", "drop"])
        for domain in DOMAIN_ORDER:
            for row in drops.get(domain, []):
                w.writerow([
                    domain, row["transition"],
                    f"{row['end_prior']:.4f}",
                    f"{row['start_next']:.4f}",
                    f"{row['drop']:+.4f}",
                ])
    print(f"  CSV: {out_path}")


def print_table(drops: dict[str, list[dict]]) -> None:
    print(f"{'domain':<12} | "
          f"{'end_R1':>6} {'start_R2':>8} {'ΔR1→R2':>+8} | "
          f"{'end_R2':>6} {'start_R3':>8} {'ΔR2→R3':>+8} | "
          f"{'end_R3':>6} {'start_R4':>8} {'ΔR3→R4':>+8}")
    print("-" * 105)
    for domain in DOMAIN_ORDER:
        rows = drops.get(domain, [])
        if not rows:
            continue
        parts = [f"{domain:<12}"]
        for r in rows:
            parts.append(f"{r['end_prior']:>6.3f} {r['start_next']:>8.3f} {r['drop']:>+8.3f}")
        print(" | ".join(parts))


def plot_grouped_bars(drops: dict[str, list[dict]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    domains_present = [d for d in DOMAIN_ORDER if d in drops]
    n_dom = len(domains_present)
    n_tr  = len(TRANSITIONS)
    bar_w = 0.8 / n_tr
    x = np.arange(n_dom)

    for i, label in enumerate(TRANSITIONS):
        vals = [drops[d][i]["drop"] for d in domains_present]
        offsets = x + (i - (n_tr - 1) / 2.0) * bar_w
        bars = ax.bar(offsets, vals, width=bar_w, label=label,
                      alpha=0.85, edgecolor="white", linewidth=0.7)
        for off, v in zip(offsets, vals):
            ax.text(off, v + 0.012 * np.sign(v) + 0.005,
                    f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8, alpha=0.9)

    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(domains_present)
    ax.set_ylabel("AL drop  (end_prior_round − start_next_round, last/first 1k reqs)")
    ax.set_xlabel("domain")
    ax.set_title("phase6_4round_codereuse: live AL re-entry drops per round transition\n"
                 "(positive = forgetting after 4 segments away)")
    ax.legend(loc="upper right", fontsize=10, title="round transition")
    ax.grid(axis="y", linestyle=":", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True,
                    help="al_segment_bins.csv from al_segment_bins.py (must contain reqs_1000 binning)")
    ap.add_argument("--out-prefix", type=Path, required=True,
                    help="output path prefix; produces <prefix>.csv and <prefix>.png")
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"FATAL: {args.csv} missing", file=sys.stderr)
        return 1

    seg_data = load_segment_bins(args.csv)
    if not seg_data:
        print("FATAL: no reqs_1000 rows found in csv", file=sys.stderr)
        return 1

    drops = compute_drops(seg_data)
    if not drops:
        print("FATAL: no domain has 4 segments", file=sys.stderr)
        return 1

    print_table(drops)
    write_csv(drops, args.out_prefix.with_suffix(".csv"))
    plot_grouped_bars(drops, args.out_prefix.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
