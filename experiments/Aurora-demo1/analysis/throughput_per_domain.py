#!/usr/bin/env python3
"""Aggregate SGLang bench-wave logs into per-(run, domain, iter) throughput.

For each bench log file (one cell in the wave grid), compute:
  - mean accept_len (matches frozen-eval AL convention)
  - mean gen_throughput (tokens/sec) over the decode batches
  - mean accept_rate

Then produce:
  1. CSV: per-(run, domain, iter, rep) accept_len + tokens/sec + accept_rate
  2. Regression PNG: tokens/sec vs accept_len per domain (prove monotonic
     relationship; ε production cost ≈ k × ΔAL)
  3. Production-cost table: for each (target, domain), the tokens/sec range
     between R1-peak (best ckpt during R1_self) and R1→R2-trough (start of
     R2_self after isolation), translated to "% throughput cost of forgetting"

Reviewer roadmap §5.8.3 deliverable. All data already in
experiments/Aurora-demo1/logs/bench_*.log — pure analysis, no GPU needed.

Usage:
  python analysis/throughput_per_domain.py \\
      --logs-dir experiments/Aurora-demo1/logs \\
      --filter phase6_4round_codereuse_seed42,phase7_llama_4round_seed42 \\
      --out-dir experiments/Aurora-demo1/figures/throughput_analysis
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


BENCH_FILE_PATTERN = re.compile(
    r"^bench_(?P<run>.+?)_iter_(?P<iter>\d+)_(?P<domain>math|code|commonsense|finance|chat)"
    r"_rep(?P<rep>\d+)_gpu(?P<gpu>\d+)\.log$"
)
DECODE_LINE = re.compile(
    r"Decode batch.*?accept len:\s*([\d.]+),\s*accept rate:\s*([\d.]+),"
    r".*?gen throughput \(token/s\):\s*([\d.]+)"
)


def parse_bench_log(path: Path) -> dict[str, float] | None:
    """Returns mean per-decode-batch metrics for one bench cell, or None."""
    al_vals: list[float] = []
    ar_vals: list[float] = []
    th_vals: list[float] = []
    try:
        with open(path) as f:
            for line in f:
                m = DECODE_LINE.search(line)
                if m:
                    al_vals.append(float(m.group(1)))
                    ar_vals.append(float(m.group(2)))
                    th_vals.append(float(m.group(3)))
    except OSError:
        return None
    if not al_vals:
        return None
    # First few decode batches have warmup spikes — drop bottom 10% by throughput.
    th_arr = np.array(th_vals)
    al_arr = np.array(al_vals)
    keep = th_arr > np.percentile(th_arr, 10)
    return {
        "accept_len": float(al_arr[keep].mean()),
        "accept_rate": float(np.mean(ar_vals)),
        "tokens_per_sec": float(th_arr[keep].mean()),
        "n_batches": len(th_vals),
        "n_used": int(keep.sum()),
    }


def aggregate(logs_dir: Path, run_filter: list[str] | None) -> list[dict]:
    rows: list[dict] = []
    skipped = 0
    files = sorted(logs_dir.glob("bench_*.log"))
    print(f"Scanning {len(files)} bench log files (filter={run_filter})...", flush=True)
    for i, f in enumerate(files):
        m = BENCH_FILE_PATTERN.match(f.name)
        if not m:
            continue
        run = m.group("run")
        if run_filter and run not in run_filter:
            continue
        rec = parse_bench_log(f)
        if rec is None:
            skipped += 1
            continue
        rows.append({
            "run": run,
            "iter": int(m.group("iter")),
            "domain": m.group("domain"),
            "rep": int(m.group("rep")),
            "gpu": int(m.group("gpu")),
            **rec,
        })
        if (len(rows) % 100) == 0:
            print(f"  parsed {len(rows)}/{i+1} (skipped {skipped})", flush=True)
    print(f"Parsed {len(rows)} bench cells total (skipped {skipped})", flush=True)
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run", "iter", "domain", "rep", "gpu",
              "accept_len", "accept_rate", "tokens_per_sec",
              "n_batches", "n_used"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  CSV: {out_path}")


def plot_throughput_vs_AL(rows: list[dict], out_path: Path) -> None:
    """Per-domain scatter + linear fit of tokens/sec vs accept_len."""
    mpl.rcParams.update({"figure.dpi": 110, "font.size": 10})
    domains = ["math", "code", "commonsense", "finance", "chat"]
    domain_colors = {
        "math": "#1f77b4", "code": "#ff7f0e", "commonsense": "#2ca02c",
        "finance": "#d62728", "chat": "#9467bd",
    }
    by_domain: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        by_domain[r["domain"]].append((r["accept_len"], r["tokens_per_sec"]))

    fig, ax = plt.subplots(figsize=(10, 6))
    for d in domains:
        pts = by_domain.get(d, [])
        if len(pts) < 5:
            continue
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        ax.scatter(x, y, color=domain_colors[d], alpha=0.4, s=18, label=f"{d}  (n={len(pts)})")
        if len(pts) >= 10:
            # Linear fit
            coef = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(coef, xs),
                    color=domain_colors[d], linewidth=2.0, alpha=0.85)
            # Annotate slope
            ax.annotate(f"slope={coef[0]:.0f} tok/s per +1 AL",
                        (xs[-1], np.polyval(coef, xs[-1])),
                        xytext=(5, 0), textcoords="offset points",
                        fontsize=8, color=domain_colors[d])
    ax.set_xlabel("accept_len  (frozen-eval per-batch mean)")
    ax.set_ylabel("Generation throughput (tokens / sec)")
    ax.set_title("Throughput vs accept_len per domain  "
                 "(higher AL → less verification overhead → faster decode)")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


# Maps run → ordered TRAFFIC_SEQ segment domain names. Drives the "self-seg" /
# "cross-seg" distinction below: a ckpt trained inside a self-seg is a peak
# candidate; a ckpt trained inside a cross-seg AFTER first self-seg is a
# trough candidate (forgetting state).
RUN_SEGS_DOMAINS = {
    "phase6_codetwice_seed42": ["math", "code", "code", "commonsense", "finance", "chat"],
    "phase7_llama_codetwice_seed42": ["math", "code", "code", "commonsense", "finance", "chat"],
    "phase6_4round_codereuse_seed42": ["math", "code", "commonsense", "finance", "chat"] * 4,
    "phase7_llama_4round_seed42": ["math", "code", "commonsense", "finance", "chat"] * 4,
}
TRAIN_STEPS_PER_SEG = 3000  # uniform 24K reqs / dispatch_batch_size 8


def _seg_idx_for_iter(it: int, n_segs: int) -> int:
    return min(max((it - 2) // TRAIN_STEPS_PER_SEG, 0), n_segs - 1)


def production_cost_table(rows: list[dict], out_csv: Path) -> None:
    """For each (run, eval_domain), measure forgetting cost as

        cost = (peak_self - trough_after_first_self_in_cross) / peak_self

    where:
      - "self segment" = trainer was on this eval domain during the segment
      - peak_self = max tok/s on this eval domain among ckpts inside any self segment
      - trough_after_first_self_in_cross = min tok/s on this eval domain among
        ckpts inside any non-self segment AFTER the first self segment had
        completed (so we're definitely measuring "what's left after leaving
        the domain", not "before the model has seen this domain")
    """
    by_run_dom: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_run_dom[(r["run"], r["domain"])].append(r)

    out: list[dict] = []
    for (run, domain), recs in sorted(by_run_dom.items()):
        if len(recs) < 5:
            continue
        if run not in RUN_SEGS_DOMAINS:
            continue
        segs = RUN_SEGS_DOMAINS[run]
        n_segs = len(segs)
        self_seg_idxs = {i for i, n in enumerate(segs) if n == domain}
        if not self_seg_idxs:
            continue
        first_self = min(self_seg_idxs)

        recs_sorted = sorted(recs, key=lambda r: r["iter"])
        peak_rec = None
        trough_rec = None
        for rec in recs_sorted:
            si = _seg_idx_for_iter(int(rec["iter"]), n_segs)
            if si in self_seg_idxs:
                # peak candidate: any ckpt inside a self-seg
                if peak_rec is None or rec["tokens_per_sec"] > peak_rec["tokens_per_sec"]:
                    peak_rec = rec
            elif si > first_self:
                # trough candidate: cross-seg AFTER first self-seg started
                if trough_rec is None or rec["tokens_per_sec"] < trough_rec["tokens_per_sec"]:
                    trough_rec = rec

        if peak_rec is None or trough_rec is None:
            continue
        cost_pct = (peak_rec["tokens_per_sec"] - trough_rec["tokens_per_sec"]) / peak_rec["tokens_per_sec"] * 100
        out.append({
            "run": run,
            "domain": domain,
            "n_cells": len(recs),
            "peak_iter": peak_rec["iter"],
            "peak_AL": f"{peak_rec['accept_len']:.3f}",
            "peak_tok_per_sec": f"{peak_rec['tokens_per_sec']:.1f}",
            "trough_iter": trough_rec["iter"],
            "trough_AL": f"{trough_rec['accept_len']:.3f}",
            "trough_tok_per_sec": f"{trough_rec['tokens_per_sec']:.1f}",
            "cost_pct": f"{cost_pct:.1f}",
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(out[0].keys()) if out else []
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out:
            w.writerow(r)
    print(f"  CSV: {out_csv}")
    # Stdout table
    print()
    print("=== Production cost: throughput drop from forgetting (per run × domain) ===")
    print(f"{'run':<45} {'domain':<12} {'peak tok/s':>11} {'trough tok/s':>13} {'cost %':>8}")
    for r in out:
        print(f"{r['run']:<45} {r['domain']:<12} "
              f"{r['peak_tok_per_sec']:>11} {r['trough_tok_per_sec']:>13} "
              f"{r['cost_pct']:>7}%")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--logs-dir", required=True, type=Path)
    ap.add_argument("--filter", type=str, default=None,
                    help="comma-sep list of run names; default = all")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    run_filter = (
        args.filter.split(",") if args.filter else None
    )
    rows = aggregate(args.logs_dir, run_filter)
    if not rows:
        print("FATAL: no bench cells parsed", file=sys.stderr)
        return 1

    write_csv(rows, args.out_dir / "throughput_per_cell.csv")
    plot_throughput_vs_AL(rows, args.out_dir / "throughput_vs_AL_per_domain.png")
    production_cost_table(rows, args.out_dir / "production_cost_per_run_domain.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
