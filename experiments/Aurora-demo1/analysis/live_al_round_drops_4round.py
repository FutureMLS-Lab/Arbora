#!/usr/bin/env python3
"""4-round **live-AL** re-entry drops for the phase6_4round_codereuse run.

**Live AL signal** — reads ``al_segment_bins.csv`` (which contains both
``pct_1`` and ``reqs_1000`` binnings produced by ``al_segment_bins.py``), so
the AL values come from the trainer's per-step log on **training prompts**.
This is NOT the frozen-eval bench wave — for that, see
``forgetting_metrics_4round.py`` (consumes
``frozen_eval_trajectory_phase6_4round_codereuse.csv``).

For each binning kind (default = both ``reqs_1000`` and ``pct_1``), and for
each of the 5 domains and each cross-round transition (R1→R2, R2→R3, R3→R4)
it computes:

    drop = mean_AL[end of prior round's last bin]
         − mean_AL[start of next round's first bin]

where "last bin" / "first bin" depends on the binning kind:

| bin kind   | first bin                | last bin                              |
|------------|--------------------------|---------------------------------------|
| reqs_1000  | first 1 000 reqs (idx 0) | last 1 000 reqs (idx 23 @ PER_SEG=24K) |
| pct_1      | first 1% (idx 0, ~240 reqs at PER_SEG=24K) | last 1% (idx 99) |

The two binnings answer slightly different questions:
- **reqs_1000**: smoother (more steps per bin → lower noise), useful for
  cross-segment-length comparisons (the "1k requests" unit is absolute).
- **pct_1**: finer-grained (4× fewer steps per bin), useful for
  segment-length-normalised comparisons across runs with different PER_SEG.

**CRITICAL — prompt-set asymmetry across rounds (TRAFFIC_SEQ design)**:

The ``phase6_4round_codereuse`` TRAFFIC_SEQ alternates round1/* and round2/*
prompts on a 4-round schedule, **deliberately**:

    R1 = round1/{math,code,cs,fin,chat}
    R2 = round2/{math,code,cs,fin,chat}    (fresh prompts vs R1)
    R3 = round1/{...} repeated             (SAME prompts as R1)
    R4 = round2/{...} repeated             (SAME prompts as R2)

(Code domain is shared — round1/code.jsonl is anchor: same byte-identical
prompts every round. Non-anchor domains alternate r1/r2 subsets above.)

Consequence for the 3 drops this script computes:

| transition | end-prior round | start-next round   | semantics                                          |
|------------|-----------------|--------------------|----------------------------------------------------|
| ΔR1→R2     | R1 (round1/*)   | R2 (round2/*)      | **TRUE forgetting** — fresh prompts probe retention |
| ΔR2→R3     | R2 (round2/*)   | R3 = R1 (round1/*) | **RECALL on previously-seen R1 prompts** (not pure forgetting) |
| ΔR3→R4     | R3 = R1 prompts | R4 = R2 prompts    | **RECALL on previously-seen R2 prompts** (not pure forgetting) |

Phase 6 Qwen low ceiling masked this — small positive drops on R2→R3/R3→R4
read as "more forgetting after more isolation". Phase 7 Llama high ceiling
exposes negative drops (e.g., chat ΔR2→R3 = -0.070) because cumulative
training + recall on already-seen prompts can land *above* end-of-R2 on a
high-ceiling model. **Negative ΔR2→R3 / ΔR3→R4 is not noise — it's the
recall signal showing through.**

For paper claims about "forgetting", use ΔR1→R2 only. ΔR2→R3 / ΔR3→R4
should be labeled as recall, not forgetting.

Output (per binning kind):
- stdout: 5×3 drop table
- CSV   : ``<prefix>__<bin_kind>.csv`` (5×3 rows with end/start raw values)
- PNG   : ``<prefix>__<bin_kind>.png`` (grouped bar, 5 domains × 3 transitions)

Usage:
    python analysis/live_al_round_drops_4round.py \
        --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out-prefix experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_drops_4round
    # → produces:
    #   <prefix>__reqs_1000.csv / .png
    #   <prefix>__pct_1.csv     / .png
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
TRANSITIONS = ["R1→R2", "R2→R3", "R3→R4"]

# Bin-kind → human-readable units shown on plot ylabel.
BIN_KIND_LABELS = {
    "reqs_1000": "last / first 1 000 reqs of segment",
    "pct_1": "last / first 1% of segment (≈240 reqs @ PER_SEG=24K)",
}


def load_segment_bins(csv_path: Path, bin_kind: str) -> dict[int, dict]:
    """seg_idx → {segment, first, last} for one binning kind.

    Auto-detects last-bin index per segment (handles different PER_SEG
    runs without hardcoding).
    """
    max_idx_by_seg: dict[int, int] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            max_idx_by_seg[s] = max(max_idx_by_seg.get(s, -1), idx)
    if not max_idx_by_seg:
        return {}

    seg_data: dict[int, dict] = defaultdict(dict)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            seg_data[s]["segment"] = row["segment"]
            if idx == 0:
                seg_data[s]["first"] = float(row["mean_AL"])
            elif idx == max_idx_by_seg[s]:
                seg_data[s]["last"] = float(row["mean_AL"])
    return dict(seg_data)


def compute_drops(seg_data: dict[int, dict]) -> dict[str, list[dict]]:
    """domain → [{transition, end_prior, start_next, drop} for each R→R+1]."""
    domain_segs: dict[str, list[int]] = defaultdict(list)
    for s in sorted(seg_data.keys()):
        domain_segs[seg_data[s]["segment"].split("/")[-1]].append(s)

    out: dict[str, list[dict]] = {}
    for domain in DOMAIN_ORDER:
        segs = domain_segs.get(domain, [])
        if len(segs) < 2:
            # Need at least 2 round occurrences for any transition.
            print(f"  WARN: {domain} has only {len(segs)} segments; skipping (need >=2)")
            continue
        # Phase 7 lesson: 86046 4round only ran 18/20 segs (R4 fin/chat skipped).
        # Output ALL available transitions for this domain rather than skipping the
        # whole domain when one column is missing. n_available = len(segs) - 1.
        if len(segs) < 4:
            print(
                f"  NOTE: {domain} has {len(segs)} segments (partial run); "
                f"emitting {len(segs) - 1} transitions only"
            )
        rows = []
        n_transitions = min(len(segs) - 1, 3)  # cap at 3 (R1→R2, R2→R3, R3→R4)
        for ra, rb, label in zip(
            range(n_transitions), range(1, n_transitions + 1), TRANSITIONS[:n_transitions]
        ):
            end_prior = seg_data[segs[ra]]["last"]
            start_next = seg_data[segs[rb]]["first"]
            rows.append(
                {
                    "transition": label,
                    "end_prior": end_prior,
                    "start_next": start_next,
                    "drop": end_prior - start_next,
                }
            )
        out[domain] = rows
    return out


def write_csv(drops: dict[str, list[dict]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "transition", "end_prior", "start_next", "drop"])
        for domain in DOMAIN_ORDER:
            for row in drops.get(domain, []):
                w.writerow(
                    [
                        domain,
                        row["transition"],
                        f"{row['end_prior']:.4f}",
                        f"{row['start_next']:.4f}",
                        f"{row['drop']:+.4f}",
                    ]
                )
    print(f"  CSV: {out_path}")


def print_table(drops: dict[str, list[dict]], bin_kind: str) -> None:
    print(f"=== bin_kind = {bin_kind} ===")
    print(
        f"{'domain':<12} | "
        f"{'end_R1':>6} {'start_R2':>8} {'ΔR1→R2':>8} | "
        f"{'end_R2':>6} {'start_R3':>8} {'ΔR2→R3':>8} | "
        f"{'end_R3':>6} {'start_R4':>8} {'ΔR3→R4':>8}"
    )
    print("-" * 105)
    for domain in DOMAIN_ORDER:
        rows = drops.get(domain, [])
        if not rows:
            continue
        parts = [f"{domain:<12}"]
        for r in rows:
            parts.append(
                f"{r['end_prior']:>6.3f} {r['start_next']:>8.3f} {r['drop']:>+8.3f}"
            )
        print(" | ".join(parts))


def plot_grouped_bars(
    drops: dict[str, list[dict]], out_path: Path, bin_kind: str
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    domains_present = [d for d in DOMAIN_ORDER if d in drops]
    n_dom = len(domains_present)
    n_tr = len(TRANSITIONS)
    bar_w = 0.8 / n_tr
    x = np.arange(n_dom)

    # Phase 7 lesson: some domains may have fewer transitions (partial run).
    # Skip domains/transitions cleanly without index error.
    for i, label in enumerate(TRANSITIONS):
        vals = []
        bar_xs = []
        for di, d in enumerate(domains_present):
            if i < len(drops[d]):
                vals.append(drops[d][i]["drop"])
                bar_xs.append(x[di] + (i - (n_tr - 1) / 2.0) * bar_w)
        if not vals:
            continue
        ax.bar(
            bar_xs,
            vals,
            width=bar_w,
            label=label,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.7,
        )
        for off, v in zip(bar_xs, vals):
            ax.text(
                off,
                v + 0.012 * np.sign(v) + 0.005,
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
                alpha=0.9,
            )

    unit_label = BIN_KIND_LABELS.get(bin_kind, bin_kind)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(domains_present)
    ax.set_ylabel(f"AL drop  (end_prior_round − start_next_round)\n[{unit_label}]")
    ax.set_xlabel("domain")
    ax.set_title(
        f"phase6_4round_codereuse: live AL re-entry drops per round transition\n"
        f"bin_kind = {bin_kind}    "
        f"ΔR1→R2 = TRUE forgetting (fresh round2 prompts);    "
        f"ΔR2→R3 / ΔR3→R4 = RECALL on previously-seen R1/R2 prompts"
    )
    ax.legend(loc="upper right", fontsize=10, title="round transition")
    ax.grid(axis="y", linestyle=":", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  PNG: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="al_segment_bins.csv from al_segment_bins.py",
    )
    ap.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="output path prefix; produces <prefix>__<bin_kind>.{csv,png}",
    )
    ap.add_argument(
        "--bin-kinds",
        nargs="+",
        default=["reqs_1000", "pct_1"],
        help="which binnings to process (default: both)",
    )
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"FATAL: {args.csv} missing", file=sys.stderr)
        return 1

    n_ok = 0
    for bin_kind in args.bin_kinds:
        seg_data = load_segment_bins(args.csv, bin_kind)
        if not seg_data:
            print(f"WARN: no rows with bin_kind={bin_kind}, skipping")
            continue
        drops = compute_drops(seg_data)
        if not drops:
            print(f"WARN: no domain has 4 segments at bin_kind={bin_kind}, skipping")
            continue
        print()
        print_table(drops, bin_kind)
        suffix = f"__{bin_kind}"
        write_csv(
            drops, args.out_prefix.with_name(args.out_prefix.name + suffix + ".csv")
        )
        plot_grouped_bars(
            drops,
            args.out_prefix.with_name(args.out_prefix.name + suffix + ".png"),
            bin_kind,
        )
        n_ok += 1

    if n_ok == 0:
        print("FATAL: no binning produced output", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
