#!/usr/bin/env python3
"""Frozen-eval trajectory across snapshot bench wave checkpoints.

Reads:
- ``frozen_eval_trajectory_<run>.csv`` (output of ``tools/ingest_event_log.py``)
- ``traffic_timeline.csv`` (to color the background by training segment)

For each eval domain, averages AL_mean over the 2 reps per ckpt and plots
the trajectory across training time. Background bands show which traffic
segment was being trained at each ckpt's mtime.

Use case (paper §5.4.2 / §5.4.3.h):
- Did the model **really** forget code capability on **unseen** prompts after
  cs/fin/chat training? Look at the code line specifically — if it dips during
  cs/fin/chat segments, that's true weight-level forgetting (not just live AL
  going down because input distribution changed).
- Compare with §7.8.5.bis live-AL drops: if frozen-eval drops are
  same-direction same-magnitude as live-AL drops, forgetting claim is strong.
  If frozen-eval drops are larger, model overfit training prompts (weak
  generalization).

Output:
- ``<out-prefix>.png``  : 1-panel line plot (5 evals) + segment color bands
- ``<out-prefix>.csv``  : per-ckpt × per-eval AL_mean (averaged over reps)
- stdout: end-of-segment AL summary table (5 evals × N segments)

Usage:
    python analysis/frozen_eval_trajectory.py \\
        --frozen-csv experiments/Aurora-demo1/results/frozen_eval_trajectory_phase6_codetwice.csv \\
        --timeline-csv experiments/Aurora-demo1/results/phase6_codetwice_seed42/traffic_timeline.csv \\
        --out-prefix experiments/Aurora-demo1/figures/phase6_codetwice_seed42/frozen_eval_trajectory
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#3b7dd8",
    "code": "#e87c1f",
    "commonsense": "#5fab4a",
    "finance": "#c2453d",
    "chat": "#8c5fc4",
}
ANCHOR_DOMAIN = "code"


def load_frozen(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            r["iter"] = int(r["iter"])
            r["rep"] = int(r["rep"])
            r["AL_mean"] = float(r["AL_mean"])
            r["t_unix"] = float(r["t_unix"]) if r["t_unix"] else None
            rows.append(r)
    return rows


def load_timeline(csv_path: Path) -> list[dict]:
    out = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            r["start_unix"] = float(r["start_unix"])
            r["end_unix"] = float(r["end_unix"])
            r["seg_idx"] = int(r["seg_idx"])
            out.append(r)
    return out


def assign_seg_to_ckpt(t_unix: float, segs: list[dict]) -> int | None:
    for s in segs:
        if s["start_unix"] <= t_unix <= s["end_unix"]:
            return s["seg_idx"]
    # Outside any segment window → return -1
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--frozen-csv", type=Path, required=True)
    ap.add_argument("--timeline-csv", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument(
        "--subtract-bonus",
        type=float,
        default=0.0,  # was 1.0 — see audit note below
        help="Subtract this from raw AL_mean. Default 0.0 (audit 2026-05-11, "
        "REVIEW_REPORT_MOS.md B1 + REVIEW_REPORT_MOS_V2.md): empirical "
        "cross-check on phase6_codetwice math shows raw SGLang "
        "accept_length (3.075) ≈ trainer simulated_acc_len (3.042) in this "
        "codebase, so subtracting 1.0 over-corrects by ~1.0. Old default "
        "1.0 deprecated; raw SGLang AL goes through as-is.",
    )
    args = ap.parse_args()

    frozen = load_frozen(args.frozen_csv)
    segs = load_timeline(args.timeline_csv)

    # Legacy convention conversion (off by default since 2026-05-11 audit). The
    # original intent was to convert raw SGLang accept_length (floor=1) to
    # trainer simulated_acc_len (floor=0). But empirical cross-check in this
    # codebase shows the two values are already on the same scale, so the
    # subtraction over-corrects. Kept here for legacy/manual use only.
    if args.subtract_bonus != 0.0:
        for r in frozen:
            r["AL_mean"] = r["AL_mean"] - args.subtract_bonus
        print(
            f"[frozen_eval_trajectory] Subtracted bonus={args.subtract_bonus} from "
            f"raw SGLang AL → trainer-convention floor=0",
            file=sys.stderr,
        )

    # Average AL_mean over reps per (iter, eval)
    per_ckpt_eval: dict[tuple[int, str], list[float]] = defaultdict(list)
    iter_t_unix: dict[int, float] = {}
    for r in frozen:
        per_ckpt_eval[(r["iter"], r["eval"])].append(r["AL_mean"])
        if r["t_unix"] is not None:
            iter_t_unix[r["iter"]] = r["t_unix"]

    iters = sorted({k[0] for k in per_ckpt_eval.keys()})

    # Build per-domain trajectories
    traj: dict[str, list[float]] = {d: [] for d in DOMAIN_ORDER}
    for it in iters:
        for d in DOMAIN_ORDER:
            vals = per_ckpt_eval.get((it, d))
            traj[d].append(np.mean(vals) if vals else np.nan)

    # Determine which segment each ckpt belongs to.
    #
    # We CANNOT use t_unix (= iter_dir.stat().st_mtime) because patch_eagle3_hf.py
    # added an `hf/` subdir to every iter_xxx, which updates the parent dir's
    # mtime to the convert-script run time (i.e. AFTER all training segments
    # ended). All ckpts then map to "no segment" → empty summary table.
    #
    # Use trainer log step→timestamp lookup (acc_len_per_step.tsv emitted by
    # _run_aurora_core.sh cleanup), then intersect with traffic_timeline.csv
    # segment windows. The earlier even-split heuristic (ckpts_per_seg = n_iters
    # / n_segs) was incorrect: spot-check on 2026-05-05 showed 17% mis-label
    # rate at segment boundaries on both phase6_codetwice_seed42 (6/36 ckpts)
    # and phase6_4round_codereuse_seed42 (20/120 ckpts) — last ckpt of each
    # segment was attributed one segment too early. Timeline-based mapping
    # fixes this by reading the actual training-step timestamps.
    n_iters = len(iters)
    n_segs = len(segs)
    if n_iters == 0 or n_segs == 0:
        print("FATAL: empty iters or segs", file=sys.stderr)
        return 1

    # Try to load trainer-log step→unix-timestamp mapping from
    # results/<run>/acc_len_per_step.tsv (sibling of traffic_timeline.csv).
    tsv_path = args.timeline_csv.parent / "acc_len_per_step.tsv"
    step_to_unix: dict[int, float] = {}
    if tsv_path.exists():
        ts_pat = re.compile(r"\[(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),(\d{3})\]")
        step_pat = re.compile(r"Training: (\d+)step")
        with tsv_path.open() as f:
            for line in f:
                sm = step_pat.search(line)
                tm = ts_pat.search(line)
                if sm and tm:
                    step = int(sm.group(1))
                    if step in step_to_unix:
                        continue  # keep first occurrence per step (DP duplicates)
                    dt = datetime.strptime(
                        f"{tm.group(1)} {tm.group(2)}", "%Y-%m-%d %H:%M:%S"
                    )
                    step_to_unix[step] = dt.timestamp()

    seg_of_iter: dict[int, int] = {}
    fallback_count = 0
    if step_to_unix:
        for it in iters:
            ts = step_to_unix.get(it)
            if ts is None:
                # Step missing from trainer log → fall back to even-split for this ckpt
                fallback_count += 1
                ckpt_idx = iters.index(it)
                ckpts_per_seg = n_iters / n_segs
                seg_of_iter[it] = min(
                    (
                        int(ckpt_idx // ckpts_per_seg)
                        if ckpts_per_seg >= 1
                        else int(ckpt_idx * n_segs / n_iters)
                    ),
                    n_segs - 1,
                )
                continue
            # Find segment window containing this timestamp
            label = None
            for s in segs:
                if s["start_unix"] <= ts <= s["end_unix"]:
                    label = s["seg_idx"]
                    break
            if label is None:
                # In an inter-segment gap (rare; cleanup between segments)
                # → snap to preceding segment
                for s in segs:
                    if ts < s["start_unix"]:
                        label = max(0, s["seg_idx"] - 1)
                        break
                else:
                    label = segs[-1]["seg_idx"]
            seg_of_iter[it] = label
        print(
            f"  ckpt→segment mapping: timeline-based via {tsv_path.name} "
            f"({n_iters - fallback_count}/{n_iters} ckpts mapped by step→time→segment"
            + (
                f"; {fallback_count} fell back to even-split)"
                if fallback_count
                else ")"
            ),
            file=sys.stderr,
        )
    else:
        # No trainer log available → even-split fallback (legacy behavior, may mis-label)
        ckpts_per_seg = n_iters / n_segs
        for ckpt_idx, it in enumerate(iters):
            seg_of_iter[it] = min(
                (
                    int(ckpt_idx // ckpts_per_seg)
                    if ckpts_per_seg >= 1
                    else int(ckpt_idx * n_segs / n_iters)
                ),
                n_segs - 1,
            )
        print(
            f"  WARNING: {tsv_path} missing — falling back to even-split "
            f"({n_iters} ckpts / {n_segs} segs = {ckpts_per_seg:.1f} ckpts/seg). "
            f"This may mis-label boundary ckpts; re-run cleanup to emit "
            f"acc_len_per_step.tsv for accurate mapping.",
            file=sys.stderr,
        )

    # --- write per-ckpt × per-eval CSV ---
    out_csv = args.out_prefix.with_suffix(".csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "seg_idx", "seg_name"] + DOMAIN_ORDER)
        for it in iters:
            seg_i = seg_of_iter.get(it)
            seg_name = (
                segs[seg_i]["segment"] if seg_i is not None and seg_i >= 0 else ""
            )
            row = [it, seg_i if seg_i is not None else "", seg_name]
            for d in DOMAIN_ORDER:
                vals = per_ckpt_eval.get((it, d))
                row.append(f"{np.mean(vals):.4f}" if vals else "")
            w.writerow(row)
    print(f"  CSV: {out_csv}")

    # --- print end-of-segment summary table ---
    print(f"\n=== end-of-segment frozen-eval AL (last ckpt of each segment) ===")
    print(
        f"{'seg':<4} {'segment':<22} | " + "  ".join(f"{d:>10}" for d in DOMAIN_ORDER)
    )
    print("-" * (4 + 22 + 3 + (10 + 2) * len(DOMAIN_ORDER)))
    last_iter_per_seg: dict[int, int] = {}
    for it in iters:
        s = seg_of_iter.get(it)
        if s is not None and s >= 0:
            last_iter_per_seg[s] = it
    for s in sorted(last_iter_per_seg.keys()):
        it = last_iter_per_seg[s]
        seg_name = segs[s]["segment"]
        cells = []
        for d in DOMAIN_ORDER:
            vals = per_ckpt_eval.get((it, d))
            cells.append(f"{np.mean(vals):>10.3f}" if vals else f"{'N/A':>10}")
        print(f"{s:<4} {seg_name:<22} | " + "  ".join(cells))

    # --- plot ---
    fig, ax = plt.subplots(figsize=(13, 6))

    # Background segment bands (colored by domain, same-domain repeats darker)
    domain_occ_bg: dict[str, int] = defaultdict(int)
    alpha_steps = [0.10, 0.16, 0.22, 0.28]
    n_segs = len(segs)
    iter_max = max(iters) if iters else 18000
    iter_min = 0
    for s in segs:
        domain = s["segment"].split("/")[-1]
        # X-bound for this segment: find iter range that maps to it
        s_iters = [it for it in iters if seg_of_iter.get(it) == s["seg_idx"]]
        if not s_iters:
            continue
        x0 = min(s_iters) - 250  # half-step padding
        x1 = max(s_iters) + 250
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

    # Plot the 5 lines
    for d in DOMAIN_ORDER:
        ys = traj[d]
        is_anchor = d == ANCHOR_DOMAIN
        lw = 3.0 if is_anchor else 1.7
        ms = 8 if is_anchor else 5
        ax.plot(
            iters,
            ys,
            "o-",
            color=DOMAIN_COLORS[d],
            linewidth=lw,
            markersize=ms,
            label=f"{d} (anchor)" if is_anchor else d,
            zorder=3,
        )

    # Domain labels at top of each band
    DOMAIN_SHORT = {
        "math": "math",
        "code": "code",
        "commonsense": "cs",
        "finance": "fin",
        "chat": "chat",
    }
    SUP = {0: "", 1: "¹", 2: "²", 3: "³", 4: "⁴"}
    domain_total: dict[str, int] = defaultdict(int)
    for s in segs:
        domain_total[s["segment"].split("/")[-1]] += 1
    domain_seen: dict[str, int] = defaultdict(int)
    for s in segs:
        domain = s["segment"].split("/")[-1]
        domain_seen[domain] += 1
        sup = SUP.get(domain_seen[domain], "") if domain_total[domain] > 1 else ""
        s_iters = [it for it in iters if seg_of_iter.get(it) == s["seg_idx"]]
        if not s_iters:
            continue
        x_mid = (min(s_iters) + max(s_iters)) / 2
        short = DOMAIN_SHORT.get(domain, domain)
        ax.text(
            x_mid,
            ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] else 4.0,
            f"{short}{sup}",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            alpha=0.85,
        )

    ax.set_xlabel(
        "trainer iter step  (~PER_SEGMENT/SAVE_INTERVAL ckpts per training segment)"
    )
    ax.set_ylabel(
        "frozen-eval AL  (trainer convention, floor=0; mean over 2 reps; held-out 200-400 prompt set)"
    )
    title_run = args.frozen_csv.stem.replace("frozen_eval_trajectory_", "")
    ax.set_title(
        f"Frozen-eval AL trajectory across snapshot bench wave: {title_run}\n"
        "(5 eval domains × N ckpts; bold = code anchor; background = training segment domain)",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.35)

    out_png = args.out_prefix.with_suffix(".png")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  PNG: {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
