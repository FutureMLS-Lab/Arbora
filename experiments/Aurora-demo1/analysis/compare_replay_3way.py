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
  - phase7_llama_sequential_seed42  (sequential baseline, no replay)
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
RUNS = {
    "sequential": "experiments/Aurora-demo1/results/phase7_llama_sequential_seed42/al_segment_bins.csv",
    "VariantA":   "experiments/Aurora-demo1/results/phase8_replay_seed42/al_segment_bins.csv",
    "VariantBp":  "experiments/Aurora-demo1/results/phase8_replay_reservoir_seed42/al_segment_bins.csv",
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


def plot_drop_3way(run_data, out_path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    n_dom = len(DOMAINS)
    x = np.arange(n_dom)
    bar_w = 0.27
    colors = {"sequential": "#7f8c8d", "VariantA": "#1f77b4", "VariantBp": "#2ca02c"}
    labels = {
        "sequential": "Sequential baseline (no replay)",
        "VariantA": "Variant A: stratified per-domain held-out (6K reqs replay)",
        "VariantBp": "Variant B': 1% reservoir cumulative random (3.6K reqs replay)",
    }
    for i, run in enumerate(["sequential", "VariantA", "VariantBp"]):
        vals = []
        for d in DOMAINS:
            data = run_data.get(run, {}).get(d, (None, None))
            if data[0] is None:
                vals.append(0.0)
            else:
                vals.append(data[0] - data[1])
        offsets = x + (i - 1) * bar_w
        ax.bar(offsets, vals, bar_w, label=labels[run], color=colors[run],
               edgecolor="white", linewidth=0.7, alpha=0.92)
        for off, v in zip(offsets, vals):
            ax.text(off, v + 0.015, f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9, alpha=0.9)
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS)
    ax.set_xlabel("domain")
    ax.set_ylabel("AL forgetting drop (end of R1 segment - start of R2 segment, pct_1 binning)")
    ax.set_title("Phase 8 RQ3 mitigation: replay reduces forgetting drop\n"
                 "(positive = forgetting; lower = less forgetting)")
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-fig", type=Path,
                    default=Path("experiments/Aurora-demo1/figures/phase8_replay_drop_3way.png"))
    args = ap.parse_args()

    run_data = {n: parse_run(p) for n, p in RUNS.items() if Path(p).exists()}
    missing = [n for n in RUNS if n not in run_data]
    if missing:
        print(f"WARN: missing al_segment_bins.csv for: {missing}")

    print()
    print("=== Per-domain forgetting drop (Delta R1->R2, live AL pct_1) ===")
    print("end_R1 = last 1% of round1/X segment;  start_R2 = first 1% of round2/X segment")
    print()
    h = "{:<12} | {:>9} {:>9} {:>8} | {:>9} {:>9} {:>8} | {:>9} {:>9} {:>8}".format(
        "domain",
        "seq_eR1", "seq_sR2", "seq_drop",
        "A_eR1", "A_sR2", "A_drop",
        "Bp_eR1", "Bp_sR2", "Bp_drop",
    )
    print(h)
    print("-" * len(h))
    for d in DOMAINS:
        cells = ["{:<12}".format(d)]
        for run in ["sequential", "VariantA", "VariantBp"]:
            data = run_data.get(run, {}).get(d, (None, None))
            if data[0] is None:
                cells.append("{:>30}".format("N/A"))
                continue
            e, s = data
            cells.append("{:>9.3f} {:>9.3f} {:>+8.3f}".format(e, s, e - s))
        print(" | ".join(cells))

    print()
    print("=== Drop reduction vs sequential baseline (positive = replay reduces forgetting) ===")
    print()
    h2 = "{:<12} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}".format(
        "domain", "seq_drop", "A_drop", "A_red%", "Bp_drop", "Bp_red%"
    )
    print(h2)
    print("-" * len(h2))
    for d in DOMAINS:
        sd = run_data.get("sequential", {}).get(d, (None, None))
        ad = run_data.get("VariantA", {}).get(d, (None, None))
        bd = run_data.get("VariantBp", {}).get(d, (None, None))
        if sd[0] is None:
            continue
        seqDrop = sd[0] - sd[1]
        aDrop = (ad[0] - ad[1]) if ad[0] is not None else float("nan")
        bDrop = (bd[0] - bd[1]) if bd[0] is not None else float("nan")
        aRed = (1 - aDrop / seqDrop) * 100 if seqDrop != 0 else float("nan")
        bRed = (1 - bDrop / seqDrop) * 100 if seqDrop != 0 else float("nan")
        print("{:<12} | {:>+10.3f} | {:>+10.3f} | {:>+9.1f}% | {:>+10.3f} | {:>+9.1f}%".format(
            d, seqDrop, aDrop, aRed, bDrop, bRed
        ))
    print()
    print("=== Absolute start_R2 lift (where does R2 start AL come up to vs seq?) ===")
    print("Robust to commonsense-style artifact where seq drop is near zero.")
    print()
    h3 = "{:<12} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}".format(
        "domain", "seq_sR2", "A_sR2", "A lift", "Bp_sR2", "Bp lift"
    )
    print(h3)
    print("-" * len(h3))
    for d in DOMAINS:
        sd = run_data.get("sequential", {}).get(d, (None, None))
        ad = run_data.get("VariantA", {}).get(d, (None, None))
        bd = run_data.get("VariantBp", {}).get(d, (None, None))
        if sd[0] is None:
            continue
        seqStart = sd[1]
        aStart = ad[1] if ad[0] is not None else float("nan")
        bStart = bd[1] if bd[0] is not None else float("nan")
        print("{:<12} | {:>10.3f} | {:>10.3f} | {:>+10.3f} | {:>10.3f} | {:>+10.3f}".format(
            d, seqStart, aStart, aStart - seqStart, bStart, bStart - seqStart
        ))
    print()
    plot_drop_3way(run_data, args.out_fig)


if __name__ == "__main__":
    main()
