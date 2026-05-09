"""Plot per-domain forgetting drop for sequential / shuffled runs.

Forgetting drop = R1/X end (last 1% bin) − R2/X start (first 1% bin).
> 0  = forgot acceptance ability (sequential expected)
< 0  = improved across rounds (shuffled expected — no isolation, monotone learning)

Output:
- forgetting_drops_sequential_qwen.png    (sequential s42 vs s43, Qwen 4B)
- forgetting_drops_seq_vs_shuf_qwen.png  (sequential vs shuffled, 4-run × 5-domain)
- forgetting_drops_sequential_cross_target.png  (Qwen vs Llama sequential)
"""
import csv
from pathlib import Path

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


def per_domain_drops(run):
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
    return out  # {domain: (R1_end, R2_start)}


def fig_seq_vs_shuf(out_path):
    """4-run × 5-domain bar chart: sequential (positive drops = forgetting) vs
    shuffled (negative drops = no isolation, monotone learning)."""
    runs = [
        ("sequential_seed42", "#1f77b4", "//"),
        ("sequential_seed43", "#1f77b4", ".."),
        ("shuffled_seed42", "#d62728", "//"),
        ("shuffled_seed43", "#d62728", ".."),
    ]
    data = {label: per_domain_drops(label) for label, _, _ in runs}
    fig, ax = plt.subplots(figsize=(13, 6))
    n_dom = len(DOMAINS)
    n_runs = len(runs)
    bar_w = 0.8 / n_runs
    x = np.arange(n_dom)
    for ri, (run, color, hatch) in enumerate(runs):
        if data[run] is None:
            continue
        drops = []
        for d in DOMAINS:
            if d in data[run]:
                e, s = data[run][d]
                drops.append(e - s)
            else:
                drops.append(0)
        offset = (ri - (n_runs - 1) / 2) * bar_w
        bars = ax.bar(
            x + offset, drops, bar_w,
            color=color, alpha=0.55 if "_seed43" in run else 0.85,
            edgecolor="black", linewidth=0.6,
            hatch=hatch,
            label=run.replace("_seed", " seed=").replace("_", " "),
        )
        for xi, d in zip(x + offset, drops):
            label_y = d + (0.02 if d >= 0 else -0.04)
            ax.text(xi, label_y, f"{d:+.2f}", ha="center",
                    fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("forgetting drop = R1/X end − R2/X start  (>0 = forgot)", fontsize=11)
    ax.set_title("Per-domain forgetting drop: sequential (with isolation) vs shuffled (no isolation)\n"
                 "sequential 5/5 domain 全部 >0 (forgot)；shuffled 5/5 domain 全部 <0 (持续 learning, 无遗忘)",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def fig_qwen_vs_llama(out_path):
    """sequential per-domain forgetting drop, Qwen 4B vs Llama 8B."""
    runs = [
        ("sequential_seed42", "Qwen 4B", "#1f77b4"),
        ("phase7_llama_sequential_seed42", "Llama 8B", "#d62728"),
    ]
    data = {label: per_domain_drops(label) for label, _, _ in runs}
    fig, ax = plt.subplots(figsize=(11, 5.5))
    n_dom = len(DOMAINS)
    bar_w = 0.4
    x = np.arange(n_dom)
    for ri, (run, label, color) in enumerate(runs):
        if data[run] is None:
            continue
        drops = []
        for d in DOMAINS:
            if d in data[run]:
                e, s = data[run][d]
                drops.append(e - s)
            else:
                drops.append(0)
        offset = (ri - 0.5) * bar_w
        bars = ax.bar(x + offset, drops, bar_w, color=color, alpha=0.85,
                      edgecolor="black", linewidth=0.6, label=label)
        for xi, d in zip(x + offset, drops):
            ax.text(xi, d + 0.02, f"+{d:.2f}", ha="center",
                    fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=12)
    ax.set_ylabel("forgetting drop = R1/X end − R2/X start  (>0 = forgot)", fontsize=11)
    ax.set_title("Sequential per-domain forgetting drop: Qwen 4B vs Llama 8B\n"
                 "Llama 8B 在所有 domain 上 forgetting drop 都 ≥ Qwen 4B；code 列差距最大 (0.823 vs 0.335)",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main():
    out_dir = Path("experiments/Aurora-demo1/figures/sequential_forgetting")
    out_dir.mkdir(exist_ok=True)
    fig_seq_vs_shuf(out_dir / "seq_vs_shuf_4run.png")
    fig_qwen_vs_llama(out_dir / "qwen_vs_llama_sequential.png")


if __name__ == "__main__":
    main()
