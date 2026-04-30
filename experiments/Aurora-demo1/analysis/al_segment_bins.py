#!/usr/bin/env python3
"""Phase 6 deep-dive: per-segment AL trajectory at fine granularity.

Reads ``acc_len_per_step.tsv`` (per-step AL emitted by Aurora training) and
``traffic_timeline.csv`` (segment time windows) from a single run. For each
training step, computes which segment it belongs to and its **within-segment
cumulative requests** (counter resets to 0 at every segment boundary).

Then bins the per-step AL inside each segment two different ways and emits
both into a single CSV (distinguished by a ``bin_kind`` column):

  - **Percentile bins** (``--bin-pct P``, default P=1 → 100 bins/segment).
    Bin width = P% of each segment's PER_SEGMENT length. Useful for seeing
    fine-grained shape (does AL plateau at 50%? climb steeply at 80%?)
    independent of how long the segment is.

  - **Absolute-reqs bins** (``--bin-reqs N``, default N=1000 → 24 bins/segment
    when PER_SEG=24K). Bin width = N requests, regardless of segment length.
    Useful for cross-segment alignment on absolute scale (compare AL after
    "the first 5K reqs" of math vs the first 5K of code).

Each bin row reports: ``mean_AL, median_AL, std_AL, p10_AL, p90_AL, n_steps``.

Two figures are produced, one per binning mode. Both:
  - x-axis = within-segment requests (0 to PER_SEGMENT)
  - one line per training segment
  - color by **domain** (5 colors: math/code/commonsense/finance/chat),
    so all 4 code occurrences in a 4-round run share a color
  - line style by **occurrence index of that domain** (solid → dashed →
    dotted → dashdot), so re-exposures are visually disambiguated
  - shaded band = [mean − std, mean + std]

Designed for phase6 (codetwice + 4round_codereuse) but works on any run with
``acc_len_per_step.tsv`` + ``traffic_timeline.csv``. The post-hoc tsv stays on
disk, so any other binning (front/back X%, every K reqs, etc.) is a future
new-script task — no GPU re-run needed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# plot_AL_vs_requests.py lives next to this file; reuse its parsers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_AL_vs_requests import (  # noqa: E402
    DOMAIN_COLORS,
    PER_SEG_DEFAULT,
    parse_acc_len_tsv,
    load_segments,
    per_seg_requests_from_timeline,
    steps_to_cum_requests_ts,
    setup_style,
)

LINESTYLES = ["-", "--", ":", "-."]
CSV_COLUMNS = [
    "seg_idx", "segment", "bin_kind", "bin_idx",
    "bin_start_req", "bin_end_req",
    "bin_start_pct", "bin_end_pct",
    "n_steps", "mean_AL", "median_AL", "std_AL", "p10_AL", "p90_AL",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, required=True,
                    help="Aurora results dir (must contain acc_len_per_step.tsv + traffic_timeline.csv)")
    ap.add_argument("--bin-pct", type=float, default=1.0,
                    help="percentile-bin width in %% of segment length (default 1.0 → 100 bins/seg)")
    ap.add_argument("--bin-reqs", type=int, default=1000,
                    help="absolute-reqs bin width (default 1000)")
    ap.add_argument("--no-pct-bins", action="store_true", help="skip percentile binning")
    ap.add_argument("--no-reqs-bins", action="store_true", help="skip absolute-reqs binning")
    ap.add_argument("--out-csv", type=Path, default=None,
                    help="output CSV (default: <results-dir>/al_segment_bins.csv)")
    ap.add_argument("--out-plot-prefix", type=Path, default=None,
                    help="output plot prefix; produces <prefix>_pct.png and <prefix>_reqs.png "
                         "(default: <results-dir>/figures/al_segment_bins)")
    return ap.parse_args()


def compute_bins(
    acc_lens: np.ndarray,
    seg_idx: np.ndarray,
    within_reqs: np.ndarray,
    n_segs: int,
    per_seg: int,
    bin_kind: str,
    bin_width: float,
) -> list[dict]:
    """Bin per-step AL within each segment, by either reqs (bin_width = N reqs)
    or percentile (bin_width = P% of per_seg). Returns one dict per non-empty bin.
    """
    rows: list[dict] = []
    if bin_kind.startswith("pct"):
        bin_width_reqs = per_seg * bin_width / 100.0  # P% → reqs
    else:
        bin_width_reqs = float(bin_width)
    if bin_width_reqs <= 0:
        return rows
    n_bins_per_seg = max(int(np.ceil(per_seg / bin_width_reqs)), 1)

    for s in range(n_segs):
        in_seg = seg_idx == s
        if not in_seg.any():
            continue
        seg_reqs = within_reqs[in_seg]
        seg_acc = acc_lens[in_seg]
        bins = np.floor(seg_reqs / bin_width_reqs).astype(int)
        bins = np.clip(bins, 0, n_bins_per_seg - 1)
        for b in range(n_bins_per_seg):
            mask = bins == b
            if not mask.any():
                continue
            vals = seg_acc[mask]
            req_lo = b * bin_width_reqs
            req_hi = min((b + 1) * bin_width_reqs, per_seg)
            pct_lo = req_lo / per_seg * 100.0
            pct_hi = req_hi / per_seg * 100.0
            rows.append({
                "seg_idx": s,
                "bin_kind": bin_kind,
                "bin_idx": b,
                "bin_start_req": req_lo,
                "bin_end_req": req_hi,
                "bin_start_pct": pct_lo,
                "bin_end_pct": pct_hi,
                "n_steps": int(mask.sum()),
                "mean_AL": float(vals.mean()),
                "median_AL": float(np.median(vals)),
                "std_AL": float(vals.std(ddof=0)) if vals.size > 1 else 0.0,
                "p10_AL": float(np.quantile(vals, 0.10)),
                "p90_AL": float(np.quantile(vals, 0.90)),
            })
    return rows


def write_csv(rows: list[dict], segs: list[tuple], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            r_full = dict(r)
            r_full["segment"] = segs[r["seg_idx"]][0]
            for k in ("bin_start_req", "bin_end_req", "bin_start_pct", "bin_end_pct",
                      "mean_AL", "median_AL", "std_AL", "p10_AL", "p90_AL"):
                r_full[k] = f"{r_full[k]:.6f}"
            w.writerow({k: r_full[k] for k in CSV_COLUMNS})
    print(f"  CSV: {out_path}  ({len(rows)} rows)")


def plot_bins(
    rows: list[dict],
    segs: list[tuple],
    per_seg: int,
    bin_kind_label: str,
    out_path: Path,
    title_suffix: str,
) -> None:
    """One figure: x = within-seg reqs, y = mean_AL, one line per segment.

    Color by domain, linestyle by within-domain occurrence index.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(13, 6))

    # Group rows by seg_idx so we can plot one line per segment.
    by_seg: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_seg[r["seg_idx"]].append(r)

    domain_occ: dict[str, int] = defaultdict(int)

    for s in range(len(segs)):
        seg_rows = sorted(by_seg.get(s, []), key=lambda r: r["bin_idx"])
        if not seg_rows:
            domain_occ[segs[s][0].split("/")[-1]] += 1
            continue
        seg_name = segs[s][0]
        domain = seg_name.split("/")[-1]
        occ_idx = domain_occ[domain]
        domain_occ[domain] += 1
        color = DOMAIN_COLORS.get(domain, "#444444")
        style = LINESTYLES[occ_idx % len(LINESTYLES)]

        # Bin midpoint on the within-segment reqs axis.
        x = np.array([(r["bin_start_req"] + r["bin_end_req"]) / 2.0 for r in seg_rows])
        y = np.array([r["mean_AL"] for r in seg_rows])
        std = np.array([r["std_AL"] for r in seg_rows])

        ax.plot(x / 1000.0, y, color=color, linestyle=style, linewidth=1.6,
                label=f"{s}: {seg_name}")
        ax.fill_between(x / 1000.0, y - std, y + std, color=color, alpha=0.10, linewidth=0)

    ax.axhline(y=1.0, color="#c0392b", linestyle="--", alpha=0.4, linewidth=1,
               label="random init baseline (acc_len=1.0)")
    ax.set_xlabel("Within-segment requests served (K)")
    ax.set_ylabel("acc_len  (mean within bin; ±1 std band)")
    ax.set_xlim(0, per_seg / 1000.0)
    ax.set_title(f"AL trajectory inside each segment — {title_suffix}")
    # Legend can be long for 20-segment runs; place outside.
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9, ncol=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    args = parse_args()
    if args.no_pct_bins and args.no_reqs_bins:
        print("FATAL: --no-pct-bins and --no-reqs-bins both set — nothing to do", file=sys.stderr)
        return 1

    rdir: Path = args.results_dir
    tsv_path = rdir / "acc_len_per_step.tsv"
    timeline_path = rdir / "traffic_timeline.csv"
    if not tsv_path.exists():
        print(f"FATAL: missing {tsv_path}", file=sys.stderr)
        return 1
    if not timeline_path.exists():
        print(f"FATAL: missing {timeline_path}", file=sys.stderr)
        return 1

    acc_lens, step_ts = parse_acc_len_tsv(tsv_path)
    if len(acc_lens) == 0:
        print("FATAL: no acc_len entries parsed from tsv", file=sys.stderr)
        return 1
    if step_ts is None:
        print("FATAL: per-step tsv lacks parseable timestamps; binning needs them. "
              "Re-extract with `grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "
              "$TLOG | nl > acc_len_per_step.tsv` (no -o flag).", file=sys.stderr)
        return 1

    segs = load_segments(timeline_path)
    if not segs:
        print("FATAL: traffic_timeline.csv has no rows", file=sys.stderr)
        return 1
    per_seg = per_seg_requests_from_timeline(timeline_path, default=PER_SEG_DEFAULT)

    cum_req, seg_idx = steps_to_cum_requests_ts(step_ts, segs, per_seg=per_seg)
    # Within-segment reqs: subtract the segment offset.
    within_reqs = cum_req - seg_idx.astype(float) * per_seg
    # Steps that fall outside any segment are dropped from binning.
    keep = seg_idx >= 0
    if not keep.any():
        print("FATAL: no steps assigned to any segment; check timeline windows", file=sys.stderr)
        return 1

    print(f"Loaded {len(acc_lens)} steps; {keep.sum()} assigned to {len(segs)} segments. "
          f"PER_SEGMENT={per_seg}.")

    out_csv = args.out_csv or (rdir / "al_segment_bins.csv")
    plot_prefix = args.out_plot_prefix or (rdir / "figures" / "al_segment_bins")

    all_rows: list[dict] = []
    pct_rows: list[dict] = []
    reqs_rows: list[dict] = []

    if not args.no_pct_bins:
        pct_kind = f"pct_{args.bin_pct:g}"
        pct_rows = compute_bins(
            acc_lens[keep], seg_idx[keep], within_reqs[keep],
            n_segs=len(segs), per_seg=per_seg,
            bin_kind=pct_kind, bin_width=args.bin_pct,
        )
        all_rows.extend(pct_rows)
        print(f"  pct bins ({pct_kind}): {len(pct_rows)} rows")

    if not args.no_reqs_bins:
        reqs_kind = f"reqs_{args.bin_reqs}"
        reqs_rows = compute_bins(
            acc_lens[keep], seg_idx[keep], within_reqs[keep],
            n_segs=len(segs), per_seg=per_seg,
            bin_kind=reqs_kind, bin_width=args.bin_reqs,
        )
        all_rows.extend(reqs_rows)
        print(f"  reqs bins ({reqs_kind}): {len(reqs_rows)} rows")

    write_csv(all_rows, segs, out_csv)

    if pct_rows:
        plot_bins(
            pct_rows, segs, per_seg,
            bin_kind_label=f"pct_{args.bin_pct:g}",
            out_path=plot_prefix.with_name(plot_prefix.name + "_pct.png"),
            title_suffix=f"percentile bins ({args.bin_pct:g}% wide)",
        )
    if reqs_rows:
        plot_bins(
            reqs_rows, segs, per_seg,
            bin_kind_label=f"reqs_{args.bin_reqs}",
            out_path=plot_prefix.with_name(plot_prefix.name + "_reqs.png"),
            title_suffix=f"absolute-reqs bins ({args.bin_reqs} reqs wide)",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
