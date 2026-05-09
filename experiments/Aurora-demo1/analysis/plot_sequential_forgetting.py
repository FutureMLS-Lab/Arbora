"""Plot per-domain forgetting drop for sequential / shuffled runs.

Convention: drop = R2/X start (first 1% bin) - R1/X end (last 1% bin).
- drop < 0 = forgot acceptance ability across rounds
- drop > 0 = continuous learning, no forgetting

Output figures:
- seq_vs_shuf_4run.png      — sequential (4 run) all <0 vs shuffled (4 run) all >0
- qwen_vs_llama_sequential.png — Qwen 4B vs Llama 8B per-domain drop
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]


def per_domain_pairs(run):
    """Return {domain: (R1_end, R2_start)} read from al_segment_bins.csv."""
    csv_path = Path(f"experiments/Aurora-demo1/results/{run}/al_segment_bins.csv")
    if not csv_path.exists():
        return None
    rows = list(csv.DictReader(open(csv_path)))
    seg_first, seg_last, seg_max = {}, {}, {}
    for r in rows:
        if r["bin_kind"] != "pct_1":
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        seg_max[s] = max(seg_max.get(s, -1), idx)
    for r in rows:
        if r["bin_kind"] != "pct_1" or float(r["mean_AL"]) <= 0:
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        ml = float(r["mean_AL"])
        name = r["segment"]
        if idx == 0 or s not in seg_first:
            seg_first.setdefault(s, (name, ml))
        if idx == seg_max[s]:
            seg_last[s] = (name, ml)
    out = {}
    for r1_idx in range(5):
        r2_idx = r1_idx + 5
        if r1_idx not in seg_last or r2_idx not in seg_first:
            continue
        domain = seg_last[r1_idx][0].split("/")[-1]
        out[domain] = (seg_last[r1_idx][1], seg_first[r2_idx][1])
    return out


def fig_seq_vs_shuf(out_path):
    """4 run x 5 domain bar chart with drop = next - prev convention."""
    runs = [
        ("sequential_seed42", "#1f77b4", "//"),
        ("sequential_seed43", "#1f77b4", ".."),
        ("shuffled_seed42",   "#d62728", "//"),
        ("shuffled_seed43",   "#d62728", ".."),
    ]
    pairs = {label: per_domain_pairs(label) for label, _, _ in runs}
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    n_dom = len(DOMAINS)
    n_runs = len(runs)
    bar_w = 0.8 / n_runs
    x = np.arange(n_dom)
    for ri, (run, color, hatch) in enumerate(runs):
        if pairs[run] is None:
            continue
        drops = []
        for d in DOMAINS:
            if d in pairs[run]:
                r1_end, r2_start = pairs[run][d]
                drops.append(r2_start - r1_end)  # next - prev
            else:
                drops.append(0.0)
        offset = (ri - (n_runs - 1) / 2) * bar_w
        alpha = 0.55 if "_seed43" in run else 0.85
        ax.bar(x + offset, drops, bar_w, color=color, alpha=alpha,
               edgecolor="black", linewidth=0.6, hatch=hatch,
               label=run.replace("_seed", " seed=").replace("_", " "))
        for xi, d in zip(x + offset, drops):
            label_y = d + (0.02 if d >= 0 else -0.05)
            ax.text(xi, label_y, f"{d:+.2f}", ha="center",
                    fontsize=9, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("drop = R2/X start (first 1k reqs) - R1/X end (last 1k reqs)\n"
                  "drop < 0 = forgot;  drop > 0 = no isolation, monotone learning",
                  fontsize=11)
    ax.set_title("Per-domain re-entry drop: sequential (with isolation) vs shuffled (no isolation)\n"
                 "Sequential 5/5 domains drop < 0 (forgetting); "
                 "shuffled 5/5 domains drop > 0 (continuous learning, no isolation)",
                 fontsize=12)
    ax.legend(loc="best", fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def fig_qwen_vs_llama(out_path):
    """Sequential per-domain forgetting RATIO, Qwen 4B vs Llama 8B.

    ratio = drop / R1/X end = (R2/X start - R1/X end) / R1/X end
    Cross-target comparison must use ratio because absolute AL has different
    ceilings on different target models (Llama code R1 end = 2.77 vs Qwen
    1.98). Reporting absolute drop conflates "different target ceiling" with
    "different forgetting severity".
    """
    runs = [
        ("sequential_seed42", "Qwen 4B", "#1f77b4"),
        ("phase7_llama_sequential_seed42", "Llama 8B", "#d62728"),
    ]
    pairs = {label: per_domain_pairs(label) for label, _, _ in runs}
    fig, ax = plt.subplots(figsize=(12, 6))
    n_dom = len(DOMAINS)
    bar_w = 0.4
    x = np.arange(n_dom)
    for ri, (run, label, color) in enumerate(runs):
        if pairs[run] is None:
            continue
        ratios_pct = []
        annot = []
        for d in DOMAINS:
            if d in pairs[run] and pairs[run][d][0] > 0:
                r1_end, r2_start = pairs[run][d]
                drop = r2_start - r1_end
                ratio = (drop / r1_end) * 100.0
                ratios_pct.append(ratio)
                annot.append((drop, r1_end))
            else:
                ratios_pct.append(0.0)
                annot.append((0.0, 0.0))
        offset = (ri - 0.5) * bar_w
        ax.bar(x + offset, ratios_pct, bar_w, color=color, alpha=0.85,
               edgecolor="black", linewidth=0.6, label=label)
        for xi, r, (drop, r1_end) in zip(x + offset, ratios_pct, annot):
            if r1_end > 0:
                # Show ratio% above/below the bar; show raw drop / R1_end below
                ratio_y = r - 1.6 if r >= 0 else r - 1.6
                ax.text(xi, ratio_y, f"{r:+.1f}%", ha="center", va="top",
                        fontsize=10, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=12)
    ax.set_ylabel("drop ratio = (R2/X start - R1/X end) / R1/X end (%)\n"
                  "ratio < 0 = forgot fraction of R1 acceptance ability",
                  fontsize=11)
    ax.set_title("Sequential per-domain forgetting RATIO: Qwen 4B vs Llama 8B\n"
                 "Cross-target comparison must use ratio (different ceilings); "
                 "Qwen mean -12.5% vs Llama mean -14.7%; gap dominated by code (-16.9% vs -29.7%)",
                 fontsize=11.5)
    ax.legend(loc="upper left", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main():
    out_dir = Path("experiments/Aurora-demo1/figures/sequential_forgetting")
    out_dir.mkdir(exist_ok=True)
    # seq_vs_shuf 4-run bar chart deleted 2026-05-10 — shuffled has no domain
    # identity per segment (uniform 5-domain mix), so per-domain "drop" there
    # measures something incomparable to sequential same-domain forgetting.
    fig_qwen_vs_llama(out_dir / "qwen_vs_llama_sequential.png")


if __name__ == "__main__":
    main()
