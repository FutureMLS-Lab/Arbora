#!/usr/bin/env python3
"""Anchor-domain start-of-segment AL across all rounds, at multiple window sizes.

Default anchor = ``code`` (in phase6_4round_codereuse, all 4 code segments
read the same round1/code.jsonl prompts, so the 4 start AL values form a
clean "epoch 4 of identical prompts but with 4 non-code segments in between"
trajectory).

For each round occurrence of the anchor domain and each window-size W ∈
{24, 120, 240, 1000} requests, computes:

    start_AL_W = mean(acc_len for trainer steps falling in the first W
                       within-segment requests of that segment)

Reads the **raw** ``acc_len_per_step.tsv`` (not the pre-binned al_segment_bins
output) so window sizes are not constrained to the binning granularities
already on disk.

Window-size interpretation at PER_SEGMENT=24K:
- 24    reqs ≈ 0.1% of segment  (~1-2 trainer steps; near-instantaneous)
- 120   reqs ≈ 0.5% of segment  (~7-8 trainer steps)
- 240   reqs ≈ 1.0% of segment  (~15-20 trainer steps; matches pct_1 binning)
- 1000  reqs ≈ 4.2% of segment  (~60-70 trainer steps; matches reqs_1000 binning)

Smaller windows → closer to true "cold start at moment of segment switch",
but noisier (fewer steps averaged). Larger windows → smoother but more of
the "post-recovery" period mixed in.

Output:
- stdout: anchor domain × all window sizes × all rounds table
- PNG: 2×2 grid (one panel per window size); per panel: round on x-axis,
       start AL on y-axis, line + value labels

Usage:
    python analysis/anchor_start_al_at_multiple_windows.py \
        --results-dir experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42 \
        --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/anchor_start_al_at_multiple_windows.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_AL_vs_requests import (  # noqa: E402
    PER_SEG_DEFAULT,
    load_segments,
    parse_acc_len_tsv,
    per_seg_requests_from_timeline,
    steps_to_cum_requests_ts,
)

DEFAULT_WINDOWS = [24, 120, 240, 1000]


def compute_anchor_starts(
    acc_lens: np.ndarray,
    seg_idx: np.ndarray,
    within_reqs: np.ndarray,
    anchor_seg_indices: list[int],
    windows: list[int],
) -> dict[int, list[tuple[float, int]]]:
    """{window_W: [(mean_AL, n_steps), ...] one tuple per anchor occurrence}."""
    out: dict[int, list[tuple[float, int]]] = {}
    for W in windows:
        per_round = []
        for S in anchor_seg_indices:
            mask = (seg_idx == S) & (within_reqs >= 0) & (within_reqs < W)
            if mask.any():
                per_round.append((float(acc_lens[mask].mean()), int(mask.sum())))
            else:
                per_round.append((float("nan"), 0))
        out[W] = per_round
    return out


def per_seg_pct_label(W: int, per_seg: int) -> str:
    pct = W / per_seg * 100.0
    return f"{W} reqs (~{pct:.2g}% of segment, PER_SEG={per_seg})"


def print_table(
    data: dict[int, list[tuple[float, int]]], anchor: str, n_rounds: int
) -> None:
    header_cells = "  ".join(f"R{r+1} mean (n)".rjust(16) for r in range(n_rounds))
    print(f"=== anchor '{anchor}' start AL at multiple window sizes ===")
    print(f"{'window (reqs)':<14} | {header_cells}")
    print("-" * (15 + (16 + 2) * n_rounds))
    for W, rounds_data in data.items():
        cells = "  ".join(
            (f"{m:.3f} (n={n})").rjust(16) if not np.isnan(m) else "N/A".rjust(16)
            for m, n in rounds_data
        )
        print(f"{W:<14} | {cells}")


def plot_grid(
    data: dict[int, list[tuple[float, int]]], per_seg: int, anchor: str, out_path: Path
) -> None:
    n_W = len(data)
    n_cols = 2
    n_rows = (n_W + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 4.5 * n_rows), sharey=True)
    axes_flat = axes.flatten() if n_W > 1 else [axes]

    for ax, (W, rounds_data) in zip(axes_flat, data.items()):
        rounds = list(range(1, len(rounds_data) + 1))
        means = [m for m, _ in rounds_data]
        ns = [n for _, n in rounds_data]
        ax.plot(rounds, means, "o-", color="#e87c1f", linewidth=2.5, markersize=10)
        for r, m, n in zip(rounds, means, ns):
            if np.isnan(m):
                ax.text(r, 0, "N/A", ha="center", va="bottom", fontsize=9, color="gray")
            else:
                ax.text(
                    r,
                    m + 0.04,
                    f"{m:.3f}\n(n={n})",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    alpha=0.9,
                )
        ax.set_title(per_seg_pct_label(W, per_seg), fontsize=10)
        ax.set_xlabel("round occurrence")
        ax.set_xticks(rounds)
        ax.grid(True, linestyle=":", alpha=0.4)
    for ax in axes_flat[: n_rows * n_cols : n_cols]:
        ax.set_ylabel("start AL  (mean acc_len in first W reqs of segment)")

    # Hide any unused subplots
    for ax in axes_flat[n_W:]:
        ax.axis("off")

    fig.suptitle(
        f"phase6_4round_codereuse anchor='{anchor}' "
        f"start AL across {len(next(iter(data.values())))} rounds, "
        f"at multiple window sizes\n"
        f"(narrower W → closer to true cold-start moment but fewer trainer steps averaged)",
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
        "--results-dir",
        type=Path,
        required=True,
        help="Aurora results dir (must contain acc_len_per_step.tsv + traffic_timeline.csv)",
    )
    ap.add_argument(
        "--anchor", type=str, default="code", help="anchor domain name (default: code)"
    )
    ap.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=DEFAULT_WINDOWS,
        help="window sizes in reqs (default: 24 120 240 1000)",
    )
    ap.add_argument("--out", type=Path, required=True, help="output PNG path")
    args = ap.parse_args()

    tsv_path = args.results_dir / "acc_len_per_step.tsv"
    timeline_path = args.results_dir / "traffic_timeline.csv"
    if not tsv_path.exists() or not timeline_path.exists():
        print(
            f"FATAL: tsv or timeline missing under {args.results_dir}", file=sys.stderr
        )
        return 1

    acc_lens, step_ts = parse_acc_len_tsv(tsv_path)
    if step_ts is None:
        print("FATAL: tsv lacks parseable timestamps", file=sys.stderr)
        return 1

    segs = load_segments(timeline_path)
    per_seg = per_seg_requests_from_timeline(timeline_path, default=PER_SEG_DEFAULT)
    cum_req, seg_idx = steps_to_cum_requests_ts(step_ts, segs, per_seg=per_seg)
    within_reqs = cum_req - seg_idx.astype(float) * per_seg

    anchor_seg_indices = [
        i
        for i, (seg_name, _, _) in enumerate(segs)
        if seg_name.split("/")[-1] == args.anchor
    ]
    if not anchor_seg_indices:
        print(f"FATAL: no segments named '{args.anchor}' in timeline", file=sys.stderr)
        return 1
    print(
        f"Anchor '{args.anchor}' occurs {len(anchor_seg_indices)} times "
        f"at seg indices {anchor_seg_indices}; PER_SEGMENT={per_seg}"
    )

    data = compute_anchor_starts(
        acc_lens, seg_idx, within_reqs, anchor_seg_indices, args.windows
    )
    print()
    print_table(data, args.anchor, len(anchor_seg_indices))
    plot_grid(data, per_seg, args.anchor, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
