"""Plot §6.2 final MoS bench comparison: B1 vs B2 vs MoS-Oracle on §4.2 240K traffic.

Reads:
  - results/mos_bench_b2_mix/aggregate.csv      (B2 frozen pretrained-on-all)
  - results/mos_bench_mos_oracle/aggregate.csv  (MoS-Oracle: 5 specialist + label routing)
  - B1 = §4.2 sequential R2 mean AL — read from
    results/sequential_seed42/al_segment_bins.csv (round2/X segments,
    averaged over each domain's last 50% to avoid cold-start bias)

Output:
  - figures/mos_bench/comparison_3way.png   (per-domain bars + overall mean)
  - figures/mos_bench/comparison_summary.csv (rows = domain, cols = B1/B2/MoS, plus overall)

Use after both bench_mos.sh variants completed and aggregator ran.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np


DOMAINS = ("math", "code", "commonsense", "finance", "chat")


def read_aggregate(path: Path) -> dict[str, float]:
    """Return per-domain mean AL averaged across round x rep cells.

    KNOWN OFFSET (audit 2026-05-11, REVIEW_REPORT_MOS.md B1):
    aggregate_mos_bench.py over-subtracts 1.0 from raw SGLang accept_length
    under the assumption "SGLang floor=1 → trainer floor=0". Empirical check
    on phase6_codetwice (live trainer 3.042 ≈ same draft SGLang raw 3.075)
    shows the codebase's SGLang AL is already on the same scale as the
    trainer's simulated_acc_len, so the −1.0 in aggregate.csv is a
    ~1.0 over-correction. Restore the correct scale here by **+1.0**.
    The on-disk aggregator stays untouched (so reruns of finalize_mos_bench.sh
    behave deterministically), this analysis layer re-aligns the metric.
    """
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path)))
    by_domain: dict[str, list[float]] = {}
    for r in rows:
        try:
            al = float(r["mean_AL"])
        except (ValueError, KeyError):
            continue
        if al != al:  # NaN
            continue
        by_domain.setdefault(r["domain"], []).append(al + 1.0)  # restore raw SGLang scale
    return {d: mean(by_domain[d]) for d in DOMAINS if d in by_domain}


def read_b1_per_domain(path: Path) -> dict[str, float]:
    """B1 per-domain mean AL = §4.2 sequential R2 segments,
    averaged over last 50% of bins to avoid cold-start (drop) effect.

    Source: live trainer log via al_segment_bins.csv. This is the trainer's
    `simulated_acc_len` which empirically aligns with raw SGLang AL in this
    codebase (no offset needed). So B1 numbers go in directly, no +1.0.

    For sequential 10-seg runs, segment indices 5/6/7/8/9 = round2/{math,
    code,commonsense,finance,chat}. We average pct_1 bins 50-99 of each
    R2 segment (the steady-state portion) per domain.
    """
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path)))
    by_domain: dict[str, list[float]] = {}
    for r in rows:
        if r.get("bin_kind") != "pct_1":
            continue
        s = int(r["seg_idx"])
        if s < 5:  # only round2 segs (5..9)
            continue
        idx = int(r["bin_idx"])
        if idx < 50:  # skip cold-start half
            continue
        try:
            al = float(r["mean_AL"])
        except ValueError:
            continue
        if al <= 0:
            continue
        domain = r["segment"].split("/")[-1]
        by_domain.setdefault(domain, []).append(al)
    return {d: mean(by_domain[d]) for d in DOMAINS if d in by_domain}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--b2-csv", type=Path,
        default=Path("experiments/Aurora-demo1/results/mos_bench_b2_mix/aggregate.csv"),
    )
    ap.add_argument(
        "--mos-csv", type=Path,
        default=Path("experiments/Aurora-demo1/results/mos_bench_mos_oracle/aggregate.csv"),
    )
    ap.add_argument(
        "--b1-csv", type=Path,
        default=Path("experiments/Aurora-demo1/results/sequential_seed42/al_segment_bins.csv"),
    )
    ap.add_argument(
        "--out-dir", type=Path,
        default=Path("experiments/Aurora-demo1/figures/mos_bench"),
    )
    args = ap.parse_args()

    b1 = read_b1_per_domain(args.b1_csv)
    b2 = read_aggregate(args.b2_csv)
    mos = read_aggregate(args.mos_csv)

    if not b1:
        print(f"FATAL: no B1 data from {args.b1_csv}; aborting")
        return 1
    if not b2 or not mos:
        print(f"WARN: incomplete bench data — b2 cells={len(b2)}, mos cells={len(mos)}")

    # Console summary
    print(f"{'domain':<12} {'B1 (§4.2 R2 ss)':>16}  {'B2 frozen mix':>15}  {'MoS-Oracle':>11}  "
          f"{'MoS−B1':>8}  {'MoS−B2':>8}")
    print("-" * 80)
    for d in DOMAINS:
        b1_v = b1.get(d, float("nan"))
        b2_v = b2.get(d, float("nan"))
        mos_v = mos.get(d, float("nan"))
        gap_b1 = mos_v - b1_v if (mos_v == mos_v and b1_v == b1_v) else float("nan")
        gap_b2 = mos_v - b2_v if (mos_v == mos_v and b2_v == b2_v) else float("nan")
        print(f"{d:<12} {b1_v:>16.3f}  {b2_v:>15.3f}  {mos_v:>11.3f}  "
              f"{gap_b1:>+8.3f}  {gap_b2:>+8.3f}")

    overall_b1 = mean(b1.values()) if b1 else float("nan")
    overall_b2 = mean(b2.values()) if b2 else float("nan")
    overall_mos = mean(mos.values()) if mos else float("nan")
    print("-" * 80)
    print(f"{'OVERALL':<12} {overall_b1:>16.3f}  {overall_b2:>15.3f}  {overall_mos:>11.3f}  "
          f"{overall_mos - overall_b1:>+8.3f}  {overall_mos - overall_b2:>+8.3f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "comparison_summary.csv"
    with csv_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "B1_seq_R2", "B2_frozen_mix", "MoS_Oracle",
                    "MoS_minus_B1", "MoS_minus_B2"])
        for d in DOMAINS:
            b1v = b1.get(d, float("nan"))
            b2v = b2.get(d, float("nan"))
            mosv = mos.get(d, float("nan"))
            w.writerow([
                d,
                f"{b1v:.4f}" if b1v == b1v else "",
                f"{b2v:.4f}" if b2v == b2v else "",
                f"{mosv:.4f}" if mosv == mosv else "",
                f"{mosv - b1v:+.4f}" if (b1v == b1v and mosv == mosv) else "",
                f"{mosv - b2v:+.4f}" if (b2v == b2v and mosv == mosv) else "",
            ])
        w.writerow([
            "OVERALL",
            f"{overall_b1:.4f}", f"{overall_b2:.4f}", f"{overall_mos:.4f}",
            f"{overall_mos - overall_b1:+.4f}",
            f"{overall_mos - overall_b2:+.4f}",
        ])
    print(f"\n  CSV: {csv_out}")

    # Plot
    fig, ax = plt.subplots(figsize=(13, 6))
    n_dom = len(DOMAINS)
    x = np.arange(n_dom + 1)  # +1 for OVERALL
    bar_w = 0.27
    series = [
        ("B1 (single online)", b1, "#888888"),
        ("B2 (frozen mix)",    b2, "#1f77b4"),
        ("MoS-Oracle",         mos, "#d62728"),
    ]
    for i, (label, data, color) in enumerate(series):
        per_dom_vals = [data.get(d, 0.0) for d in DOMAINS]
        overall = mean(data.values()) if data else 0.0
        vals = per_dom_vals + [overall]
        offset = (i - 1) * bar_w
        bars = ax.bar(x + offset, vals, bar_w, color=color, alpha=0.85,
                      edgecolor="black", linewidth=0.7, label=label)
        for xi, v in zip(x + offset, vals):
            if v > 0:
                ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=8.5,
                        fontweight="bold", color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([*DOMAINS, "OVERALL"], fontsize=11)
    ax.set_ylabel("mean AL on §4.2 sequential 240K bench (trainer floor=0)",
                  fontsize=11)
    ax.set_title("§6.2 MoS-Oracle vs B1 / B2 baselines on §4.2 sequential 240K traffic\n"
                 "All systems share same target Qwen 4B + same SGLang spec-decode setup",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.axvline(n_dom - 0.5, color="black", linewidth=0.6, alpha=0.4)
    plt.tight_layout()
    out_png = args.out_dir / "comparison_3way.png"
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
