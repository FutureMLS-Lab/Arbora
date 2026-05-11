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

Two figures are produced, one per binning mode. Layout matches
``plot_AL_vs_requests.py`` so the shape stays familiar:
  - x-axis = **cumulative** requests served (0 → n_segs × PER_SEG); segments
    are concatenated horizontally, NOT overlaid
  - y-axis = acc_len, with the random-init baseline at **y=0** (trainer-log
    floor; per README §10.bis, ``simulated_acc_len`` ranges [0, K]; the
    SGLang-side accept_length floor is 1 but that's a different metric)
  - background = domain-colored bands, alpha steps up for each repeat of the
    same domain (so 4 code segments in 4round_codereuse don't blur together)
  - raw per-step trace in light gray (the "细致 AL" layer covering every step)
  - per-bin mean as a red line + std fill; **NO connector across segment
    boundaries** — the visible gap at each domain switch IS the signal of
    abrupt domain change, drawing a connector would interpolate across it
  - domain labels at top: ``math, code¹, code², commonsense, finance, chat``
    (occurrence superscript only when the domain repeats)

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

import matplotlib.pyplot as plt
import numpy as np

# plot_AL_vs_requests.py lives next to this file; reuse its parsers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_AL_vs_requests import (  # noqa: E402
    DOMAIN_COLORS,
    PER_SEG_DEFAULT,
    load_segments,
    parse_acc_len_tsv,
    per_seg_requests_from_timeline,
    setup_style,
    steps_to_cum_requests_ts,
)

CSV_COLUMNS = [
    "seg_idx",
    "segment",
    "bin_kind",
    "bin_idx",
    "bin_start_req",
    "bin_end_req",
    "bin_start_pct",
    "bin_end_pct",
    "n_steps",
    "mean_AL",
    "median_AL",
    "std_AL",
    "p10_AL",
    "p90_AL",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Aurora results dir (must contain acc_len_per_step.tsv + traffic_timeline.csv)",
    )
    ap.add_argument(
        "--bin-pct",
        type=float,
        default=1.0,
        help="percentile-bin width in %% of segment length (default 1.0 → 100 bins/seg)",
    )
    ap.add_argument(
        "--bin-reqs",
        type=int,
        default=1000,
        help="absolute-reqs bin width (default 1000)",
    )
    ap.add_argument(
        "--no-pct-bins", action="store_true", help="skip percentile binning"
    )
    ap.add_argument(
        "--no-reqs-bins", action="store_true", help="skip absolute-reqs binning"
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="output CSV (default: <results-dir>/al_segment_bins.csv)",
    )
    ap.add_argument(
        "--out-plot-prefix",
        type=Path,
        default=None,
        help="output plot prefix; produces <prefix>_pct.png and <prefix>_reqs.png "
        "(default: <results-dir>/figures/al_segment_bins)",
    )
    return ap.parse_args()


def compute_bins(
    acc_lens: np.ndarray,
    seg_idx: np.ndarray,
    within_reqs: np.ndarray,
    n_segs: int,
    per_seg: int,
    bin_kind: str,
    bin_width: float,
    seg_n_samples: list[int] | None = None,
) -> list[dict]:
    """Bin per-step AL within each segment, by either reqs (bin_width = N reqs)
    or percentile (bin_width = P% of per_seg). Returns one dict per non-empty bin.

    When ``seg_n_samples`` is provided (Phase 8 replay slots: 240-2000 reqs,
    not uniform per_seg=24K), pct binning uses each seg's actual n_samples so a
    400-req replay slot gets ``bin_width_reqs = 4`` (1% of 400), not 240
    (1% of 24K). Without seg_n_samples, falls back to global per_seg uniform
    behavior (Phase 6/7 byte-compat).
    """
    rows: list[dict] = []
    use_per_seg = seg_n_samples is not None and len(seg_n_samples) == n_segs

    for s in range(n_segs):
        seg_reqs_total = int(seg_n_samples[s]) if use_per_seg else per_seg
        if bin_kind.startswith("pct"):
            bin_width_reqs = seg_reqs_total * bin_width / 100.0
        else:
            bin_width_reqs = float(bin_width)
        if bin_width_reqs <= 0:
            continue
        n_bins_per_seg = max(int(np.ceil(seg_reqs_total / bin_width_reqs)), 1)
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
            req_hi = min((b + 1) * bin_width_reqs, seg_reqs_total)
            pct_lo = req_lo / seg_reqs_total * 100.0
            pct_hi = req_hi / seg_reqs_total * 100.0
            rows.append(
                {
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
                }
            )
    return rows


def write_csv(rows: list[dict], segs: list[tuple], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            r_full = dict(r)
            r_full["segment"] = segs[r["seg_idx"]][0]
            for k in (
                "bin_start_req",
                "bin_end_req",
                "bin_start_pct",
                "bin_end_pct",
                "mean_AL",
                "median_AL",
                "std_AL",
                "p10_AL",
                "p90_AL",
            ):
                r_full[k] = f"{r_full[k]:.6f}"
            w.writerow({k: r_full[k] for k in CSV_COLUMNS})
    print(f"  CSV: {out_path}  ({len(rows)} rows)")


def plot_bins(
    rows: list[dict],
    segs: list[tuple],
    per_seg: int,
    acc_lens: np.ndarray,
    cum_req: np.ndarray,
    seg_idx_arr: np.ndarray,
    bin_kind_label: str,
    out_path: Path,
    title_suffix: str,
    seg_n_samples: list[int] | None = None,
) -> None:
    """One figure with the same X-axis convention as plot_AL_vs_requests.py:

    - x = **cumulative** requests served by SGLang
    - y = acc_len (trainer-log scale: floor = 0, NOT 1)
    - background = domain-colored bands; same-domain repeats get progressively
      darker alpha so 4 code segments in the 4round_codereuse run are visually
      distinguishable
    - raw per-step in light gray (the "细致 AL" layer)
    - per-bin mean as a dense red line spanning all segments + std fill band
    - random-init baseline at y=0 (per README §10.bis: trainer-log
      ``simulated_acc_len`` has range [0, K], NOT the SGLang [1, K+1])

    Variable-length segments (e.g., Phase 8 replay slots with 240/480/720
    reqs vs base 24K): pass ``seg_n_samples`` (per-seg actual counts read
    from traffic_timeline.csv n_samples column). When given, x-positions
    and tick spacing track the actual cumulative reqs per segment instead
    of the uniform ``per_seg`` assumption. Without it, falls back to
    uniform behaviour (Phase 6/7 sequential / 4round runs unchanged).
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(15, 6))

    n_segs = len(segs)
    # Per-seg cumulative req boundaries. cum_n[i] = sum of n_samples[0..i-1].
    # cum_n has length n_segs + 1. For uniform runs this equals s * per_seg.
    if seg_n_samples is not None and len(seg_n_samples) == n_segs:
        cum_n = [0]
        for n in seg_n_samples:
            cum_n.append(cum_n[-1] + int(n))
    else:
        cum_n = [s * per_seg for s in range(n_segs + 1)]
    total_K = cum_n[-1] / 1000.0

    # --- ymax: scale purely to actual data (no fixed floor — smoke runs only
    #     reach ~1.0 so a hardcoded 4.2 floor would leave half the canvas empty).
    ymax = max(float(acc_lens.max()) * 1.10, 0.5)

    # --- Background bands by domain, alpha varied per occurrence ---
    domain_occ_bg: dict[str, int] = defaultdict(int)
    alpha_steps = [0.10, 0.16, 0.22, 0.28]
    for s, (seg_name, _, _) in enumerate(segs):
        x0 = cum_n[s] / 1000.0
        x1 = cum_n[s + 1] / 1000.0
        domain = seg_name.split("/")[-1]
        occ = domain_occ_bg[domain]
        domain_occ_bg[domain] += 1
        color = DOMAIN_COLORS.get(domain, "#888888")
        ax.axvspan(
            x0,
            x1,
            alpha=alpha_steps[min(occ, len(alpha_steps) - 1)],
            color=color,
            zorder=0,
        )

    # --- Raw per-step in light gray (assigned-to-segment steps only) ---
    assigned = seg_idx_arr >= 0
    if assigned.any():
        ax.plot(
            cum_req[assigned] / 1000.0,
            acc_lens[assigned],
            color="#9aa0a6",
            linewidth=0.4,
            alpha=0.55,
            zorder=2,
            label="raw per-step",
        )

    # --- Per-bin mean: one line PER segment, midpoints only ---
    # The line goes through real bin midpoints — no horizontal anchor
    # extensions to seg boundaries. Earlier draft anchored at seg_start/seg_end
    # using the first/last bin's mean to "fill the gap"; the resulting flat
    # horizontal shelves at each segment's left and right edges looked ugly.
    # The gray raw layer covers the actual first/last training step in each
    # segment, so "AL at the start/end of this domain" is still readable from
    # raw — just not from the smoothed red line.
    #
    # NO std band: the gray raw layer already shows per-step spread; a red
    # ±std fill stacked on top would just be redundant noise.
    # NO connector across segment boundaries — the visible gap at each domain
    # switch IS the signal of the abrupt domain change.
    by_seg: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_seg[r["seg_idx"]].append(r)
    line_label_used = False
    for s in range(n_segs):
        seg_rows = sorted(by_seg.get(s, []), key=lambda r: r["bin_idx"])
        if not seg_rows:
            continue
        xs_mid = np.array(
            [
                (cum_n[s] + (r["bin_start_req"] + r["bin_end_req"]) / 2.0) / 1000.0
                for r in seg_rows
            ]
        )
        ys_mid = np.array([r["mean_AL"] for r in seg_rows])

        label = f"binned mean ({bin_kind_label})" if not line_label_used else None
        line_label_used = True
        ax.plot(xs_mid, ys_mid, color="#c0392b", linewidth=1.8, zorder=4, label=label)
        ax.plot(
            xs_mid,
            ys_mid,
            "o",
            color="#c0392b",
            markersize=2.6,
            markerfacecolor="white",
            markeredgewidth=1.0,
            zorder=5,
        )
        # First-bin (start) ^ marker + last-bin (end) v marker per segment.
        # These are the values used in cross-segment drop tables (e.g. §4.4
        # codetwice 5-transition table, §4.5 4round cross-round drops).
        if len(xs_mid) >= 1:
            x_start, y_start = float(xs_mid[0]), float(ys_mid[0])
            ax.plot(x_start, y_start, "^", color="#1a73e8", markersize=8,
                    markerfacecolor="white", markeredgewidth=1.4, zorder=11)
            ax.annotate(
                f"start {y_start:.2f}", (x_start, y_start),
                textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=7.5, color="#1a73e8",
                fontweight="bold", zorder=12,
            )
        if len(xs_mid) >= 2:
            x_end, y_end = float(xs_mid[-1]), float(ys_mid[-1])
            ax.plot(x_end, y_end, "v", color="black", markersize=8,
                    markerfacecolor="white", markeredgewidth=1.4, zorder=11)
            ax.annotate(
                f"end {y_end:.2f}", (x_end, y_end),
                textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=7.5, fontweight="bold", zorder=12,
            )

    # --- Domain labels at top of each band; show occurrence index when a
    #     domain repeats (codetwice has 2× code; 4round_codereuse has 4×
    #     of every domain). Pure "code / code" is ambiguous; "code¹ / code²"
    #     reads at a glance.
    #     For narrow bands (smoke 4round = 1K/seg, Phase 8 replay = 240-2000
    #     reqs), full names overflow neighbors. Use 3-tier strategy:
    #       1. Detect "narrow band" (< 0.4 of widest seg) → use shorter label
    #          (▼ marker for replay, abbreviated dom name otherwise)
    #       2. Stagger label y-position alternately (high/lower) for adjacent
    #          narrow bands to avoid horizontal collision
    #       3. Use rotation=45 if still too crowded
    DOMAIN_SHORT = {
        "math": "math",
        "code": "code",
        "commonsense": "cs",
        "finance": "fin",
        "chat": "chat",
    }
    SUP = {0: "", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵"}
    REPLAY_PREFIX = "replay_after_"

    domain_total = defaultdict(int)
    for seg_name, _, _ in segs:
        domain_total[seg_name.split("/")[-1]] += 1
    seg_widths_K = [(cum_n[i + 1] - cum_n[i]) / 1000.0 for i in range(n_segs)]
    median_width = sorted(seg_widths_K)[n_segs // 2] if n_segs else 1.0

    domain_seen: dict[str, int] = defaultdict(int)
    narrow_label_idx = 0  # Counter for staggering narrow labels
    for i, (seg_name, _, _) in enumerate(segs):
        domain = seg_name.split("/")[-1]
        domain_seen[domain] += 1
        x_mid = (cum_n[i] + cum_n[i + 1]) / 2.0 / 1000.0
        is_narrow = seg_widths_K[i] < 0.4 * median_width
        is_replay = domain.startswith(REPLAY_PREFIX)

        if is_replay:
            # Replay segs (Phase 8): show short ▼Rk label where k = which
            # replay slot (1-5). The full name overflows in 240-2K wide bands.
            # Find the replay slot index by counting prior replay segs.
            n_prior_replay = sum(
                1 for j in range(i)
                if segs[j][0].split("/")[-1].startswith(REPLAY_PREFIX)
            )
            label = f"▼R{n_prior_replay + 1}"
            color = "#888"
            fontsize = 7
        elif is_narrow:
            # Other narrow segs (smoke runs): drop superscript, abbreviate
            short = DOMAIN_SHORT.get(domain, domain)[:4]
            label = short
            color = "#444"
            fontsize = 7
        else:
            sup = (
                SUP.get(domain_seen[domain], f"^{domain_seen[domain]}")
                if domain_total[domain] > 1
                else ""
            )
            short = DOMAIN_SHORT.get(domain, domain)
            label = f"{short}{sup}"
            color = "#222"
            fontsize = 9

        # Place label position:
        #   - main wide segs at top (y=0.97)
        #   - replay narrow segs DROPPED below (y=0.85) so they don't collide
        #     with neighboring wide-seg labels at the same x range
        #   - other narrow segs (smoke runs) staggered at 0.97/0.91
        if is_replay:
            y_frac = 0.85
        elif is_narrow:
            y_frac = 0.97 if (narrow_label_idx % 2 == 0) else 0.91
            narrow_label_idx += 1
        else:
            y_frac = 0.97
        ax.text(
            x_mid,
            ymax * y_frac,
            label,
            ha="center",
            va="top",
            fontsize=fontsize,
            alpha=0.95 if is_replay else 0.85,
            fontweight="bold" if (not is_narrow or is_replay) else "normal",
            color=color,
        )

    # --- Segment boundary dividers ---
    for i in range(1, n_segs):
        ax.axvline(
            cum_n[i] / 1000.0,
            color="black",
            linestyle=":",
            alpha=0.30,
            linewidth=0.7,
            zorder=1,
        )

    # No explicit baseline axhline. The y-axis bottom IS y=0 (trainer-log
    # floor per README §10.bis); the y-tick at 0 + the canvas bottom edge
    # together convey the floor. An explicit dashed line on TOP of the
    # x-axis spine just looks like "two origins".
    ax.set_xlabel("Requests served by SGLang (K)")
    ax.set_ylabel("acc_len  (binned mean; 0 = random init)")
    ax.set_xlim(0, total_K)
    ax.set_ylim(0, ymax)
    # One tick per segment boundary so ticks line up with the shading.
    # For variable-length runs (Phase 8 with replays), boundaries can be
    # 0.4K apart (24K main seg + 0.4K replay slot), which overlaps tick
    # labels visually. Strategy: keep ALL boundary tick marks (so visual
    # gridlines align with shading), but only put a numeric LABEL on the
    # ticks that are ≥ 2K away from the previously labeled tick. The narrow
    # replay-slot boundary still gets a tick mark, just no number — its
    # presence is shown by the band shading itself.
    tick_xs = [c / 1000.0 for c in cum_n]
    label_min_gap = 2.0  # K-reqs
    last_labeled = -1e9
    tick_labels = []
    for x in tick_xs:
        if x - last_labeled >= label_min_gap:
            tick_labels.append(f"{x:g}")
            last_labeled = x
        else:
            tick_labels.append("")
    ax.set_xticks(tick_xs)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_title(f"AL trajectory across {total_K:.1f}K requests — {title_suffix}")
    ax.legend(loc="lower right", fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    args = parse_args()
    if args.no_pct_bins and args.no_reqs_bins:
        print(
            "FATAL: --no-pct-bins and --no-reqs-bins both set — nothing to do",
            file=sys.stderr,
        )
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
        print(
            "FATAL: per-step tsv lacks parseable timestamps; binning needs them. "
            "Re-extract with `grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "
            "$TLOG | nl > acc_len_per_step.tsv` (no -o flag).",
            file=sys.stderr,
        )
        return 1

    segs = load_segments(timeline_path)
    if not segs:
        print("FATAL: traffic_timeline.csv has no rows", file=sys.stderr)
        return 1
    per_seg = per_seg_requests_from_timeline(timeline_path, default=PER_SEG_DEFAULT)

    # Per-seg actual n_samples (Phase 8 replay slots are NOT uniform per_seg —
    # they're 240/480/720/960/1200 reqs for B' or 400-2000 for A). Read
    # n_samples per row so plot bands and ticks track the real cumulative
    # x positions.
    seg_n_samples: list[int] = []
    with open(timeline_path) as f:
        for r in csv.DictReader(f):
            ec = (r.get("exit_code") or "").strip()
            if ec and ec != "0":
                continue
            try:
                seg_n_samples.append(int(r.get("n_samples", per_seg)))
            except (ValueError, TypeError):
                seg_n_samples.append(per_seg)
    if len(seg_n_samples) != len(segs):
        seg_n_samples = None  # type: ignore  # falls back to uniform inside plot_bins

    cum_req, seg_idx = steps_to_cum_requests_ts(step_ts, segs, per_seg=per_seg,
                                                 seg_n_samples=seg_n_samples)
    # Within-segment reqs: subtract per-segment cumulative start (so 400-req
    # replay slot at cum_starts=24000 has within_reqs ∈ [0, 400], not [0, 23999]).
    if seg_n_samples is not None:
        cum_starts = np.array([0] + list(np.cumsum(seg_n_samples)), dtype=float)
        within_reqs = cum_req - np.where(seg_idx >= 0, cum_starts[np.clip(seg_idx, 0, None)], 0)
    else:
        within_reqs = cum_req - seg_idx.astype(float) * per_seg
    # Steps that fall outside any segment are dropped from binning.
    keep = seg_idx >= 0
    if not keep.any():
        print(
            "FATAL: no steps assigned to any segment; check timeline windows",
            file=sys.stderr,
        )
        return 1

    print(
        f"Loaded {len(acc_lens)} steps; {keep.sum()} assigned to {len(segs)} segments. "
        f"PER_SEGMENT={per_seg}."
    )

    out_csv = args.out_csv or (rdir / "al_segment_bins.csv")
    plot_prefix = args.out_plot_prefix or (rdir / "figures" / "al_segment_bins")

    all_rows: list[dict] = []
    pct_rows: list[dict] = []
    reqs_rows: list[dict] = []

    if not args.no_pct_bins:
        pct_kind = f"pct_{args.bin_pct:g}"
        pct_rows = compute_bins(
            acc_lens[keep],
            seg_idx[keep],
            within_reqs[keep],
            n_segs=len(segs),
            per_seg=per_seg,
            bin_kind=pct_kind,
            bin_width=args.bin_pct,
            seg_n_samples=seg_n_samples,
        )
        all_rows.extend(pct_rows)
        print(f"  pct bins ({pct_kind}): {len(pct_rows)} rows")

    if not args.no_reqs_bins:
        reqs_kind = f"reqs_{args.bin_reqs}"
        reqs_rows = compute_bins(
            acc_lens[keep],
            seg_idx[keep],
            within_reqs[keep],
            n_segs=len(segs),
            per_seg=per_seg,
            bin_kind=reqs_kind,
            bin_width=args.bin_reqs,
            seg_n_samples=seg_n_samples,
        )
        all_rows.extend(reqs_rows)
        print(f"  reqs bins ({reqs_kind}): {len(reqs_rows)} rows")

    write_csv(all_rows, segs, out_csv)

    if pct_rows:
        plot_bins(
            pct_rows,
            segs,
            per_seg,
            acc_lens=acc_lens,
            cum_req=cum_req,
            seg_idx_arr=seg_idx,
            bin_kind_label=f"pct_{args.bin_pct:g}",
            out_path=plot_prefix.with_name(plot_prefix.name + "_pct.png"),
            title_suffix=f"percentile bins ({args.bin_pct:g}% wide)",
            seg_n_samples=seg_n_samples,
        )
    if reqs_rows:
        plot_bins(
            reqs_rows,
            segs,
            per_seg,
            acc_lens=acc_lens,
            cum_req=cum_req,
            seg_idx_arr=seg_idx,
            bin_kind_label=f"reqs_{args.bin_reqs}",
            out_path=plot_prefix.with_name(plot_prefix.name + "_reqs.png"),
            title_suffix=f"absolute-reqs bins ({args.bin_reqs} reqs wide)",
            seg_n_samples=seg_n_samples,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
