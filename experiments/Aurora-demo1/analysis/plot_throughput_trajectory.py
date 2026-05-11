"""
Plot throughput-over-training trajectory for §5.8.3.

For each (run, eval_domain) pair, plot mean tok/s across ckpts, with vertical
lines at segment boundaries (math¹ → code¹ → code² → cs¹ → fin¹ → chat¹ for
codetwice; math¹ → code¹ → cs¹ → fin¹ → chat¹ → math² → code² → cs² → fin² →
chat² for sequential, etc.). Domain-transition throughput drops are visible
as "self-domain tok/s drops at the moment the trainer leaves that domain
and starts training the next one".

Output: figures/throughput_analysis/tok_s_trajectory_<run>.png

Headline: shows drop in self-domain tok/s at each domain switch, monetizing
the AL drop directly into throughput cost over time.
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path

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

# Map run_name → segment ordering (segments from traffic_timeline)
SEG_LAYOUT = {
    "phase6_codetwice_seed42": ["math", "code", "code", "commonsense", "finance", "chat"],
    "phase7_llama_codetwice_seed42": ["math", "code", "code", "commonsense", "finance", "chat"],
    "phase6_4round_codereuse_seed42": (
        ["math", "code", "commonsense", "finance", "chat"] * 4  # R1..R4 same domains, code anchor
    ),
    "phase7_llama_4round_seed42": (
        ["math", "code", "commonsense", "finance", "chat"] * 4
    ),
}


def load_per_cell(p):
    rows = list(csv.DictReader(open(p)))
    by = defaultdict(list)  # (run, iter, domain) → [tok_s, ...]
    for r in rows:
        key = (r["run"], int(r["iter"]), r["domain"])
        by[key].append(float(r["tokens_per_sec"]))
    out = {}
    for k, v in by.items():
        out[k] = float(np.mean(v))
    return out


def plot_one_run(per_cell, run, segs, out_path, save_interval=500):
    iters = sorted({k[1] for k in per_cell if k[0] == run})
    if not iters:
        print(f"  no data for {run}, skipping")
        return
    n_ckpts = len(iters)
    n_segs = len(segs)
    # ckpts per seg = save_interval × bumps; assume uniform per_seg=24K reqs and
    # roughly equal ckpts-per-seg from the bench wave layout.
    ckpts_per_seg = max(n_ckpts // n_segs, 1)
    seg_boundaries = [i * ckpts_per_seg for i in range(n_segs + 1)]

    fig, ax = plt.subplots(figsize=(13, 5.0))

    # Per-domain trajectory
    for d in DOMAINS:
        vals = [per_cell.get((run, it, d), float("nan")) for it in iters]
        ax.plot(iters, vals, "-o", color=DOMAIN_COLORS[d], markersize=2.6,
                linewidth=1.4, label=f"eval on {d}")

    # Segment boundaries + domain band shading
    iter_min, iter_max = iters[0], iters[-1]
    seg_iter_edges = [iters[min(b, n_ckpts - 1)] for b in seg_boundaries[:-1]] + [iter_max]
    ymin, ymax = ax.get_ylim()
    for i, name in enumerate(segs):
        x0 = seg_iter_edges[i]
        x1 = seg_iter_edges[i + 1] if i + 1 < len(seg_iter_edges) else iter_max
        ax.axvspan(x0, x1, alpha=0.10, color=DOMAIN_COLORS.get(name, "#888"), zorder=0)
        # Label segment at top
        x_mid = (x0 + x1) / 2
        # Round occurrence
        occ = sum(1 for j in range(i) if segs[j] == name) + 1
        sup = {1: "¹", 2: "²", 3: "³", 4: "⁴"}.get(occ, str(occ))
        # Short name
        short = {"commonsense": "cs", "finance": "fin"}.get(name, name)
        ax.text(x_mid, 0.97, f"{short}{sup}", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9, fontweight="bold",
                color=DOMAIN_COLORS.get(name, "#444"))
        if i > 0:
            ax.axvline(x0, color="#333", linestyle="--", alpha=0.35, linewidth=0.8)

    ax.set_xlabel("trainer ckpt iter (proxy for cumulative reqs served)")
    ax.set_ylabel("frozen-eval throughput (tokens / sec)")
    ax.set_title(f"§5.8.3 throughput trajectory over training — {run}\n"
                 f"each line is a fixed eval domain; drops at vertical lines = forgetting on that eval domain "
                 f"as the trainer moves to a different traffic domain")
    ax.legend(loc="best", fontsize=9, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"  PNG: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="experiments/Aurora-demo1/figures/throughput_analysis/throughput_per_cell.csv")
    ap.add_argument("--out-dir", default="experiments/Aurora-demo1/figures/throughput_analysis")
    args = ap.parse_args()

    mpl.rcParams["axes.unicode_minus"] = False
    per_cell = load_per_cell(args.csv)
    print(f"Loaded {len(per_cell)} (run,iter,domain) cells")
    runs_in_data = sorted({k[0] for k in per_cell})
    print(f"runs: {runs_in_data}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in runs_in_data:
        if run not in SEG_LAYOUT:
            print(f"  skip {run} (no segment layout)")
            continue
        out_path = out_dir / f"tok_s_trajectory_{run}.png"
        plot_one_run(per_cell, run, SEG_LAYOUT[run], out_path)


if __name__ == "__main__":
    main()
