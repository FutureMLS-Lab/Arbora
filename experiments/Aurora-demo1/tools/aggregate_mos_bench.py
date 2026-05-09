"""Aggregate per-cell bench results into one CSV for §6 MoS analysis.

Reads bench_eagle3.py output JSONs from
    <results-root>/<domain>__round{1,2}__rep{1,2}/*/event_log.json
and produces:
    <results-root>/aggregate.csv  with one row per (domain, round, rep) cell:
        variant, domain, round, rep, n_reqs, mean_AL, mean_tok_per_s

Plus prints a console summary:
    per-domain mean AL averaged across rounds × reps
    overall 240K mean AL (5 domain × 48K each)

`mean_AL` is in trainer convention (floor=0). bench_eagle3.py emits a metric
called `accept_length` which is the SGLang convention (floor=1, includes
bonus token); we subtract 1.0 to align with the rest of the paper. Output
column `mean_AL` is post-subtraction (floor=0).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


DOMAINS = ("math", "code", "commonsense", "finance", "chat")
ROUNDS = ("round1", "round2")
REPS = (1, 2)


def find_event_log(cell_dir: Path) -> Path | None:
    """bench_eagle3.py writes event_log.json in a subdir named by --name; pick
    the most recent one if multiple."""
    candidates = sorted(cell_dir.rglob("event_log.json"))
    return candidates[-1] if candidates else None


def parse_event_log(path: Path) -> tuple[float, float, int]:
    """Return (mean_AL_floor0, mean_tok_per_s, n_reqs) from event_log.json."""
    data = json.loads(path.read_text())
    metrics = data.get("metrics") or data.get("per_request") or []
    if isinstance(metrics, dict):
        metrics = list(metrics.values())
    accept_lens = []
    tps = []
    for m in metrics:
        # Multiple field names depending on SGLang version
        a = m.get("accept_length") or m.get("acc_len") or m.get("speculative_accept_length")
        t = m.get("output_throughput") or m.get("tok_per_s") or m.get("tokens_per_second")
        if a is not None:
            accept_lens.append(float(a))
        if t is not None:
            tps.append(float(t))
    if not accept_lens:
        return float("nan"), float("nan"), 0
    # subtract bonus token to align with trainer floor=0 convention
    al0 = mean(accept_lens) - 1.0
    return al0, (mean(tps) if tps else float("nan")), len(accept_lens)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--variant", type=str, required=True,
                    choices=["mos_oracle", "b2_mix"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    for d in DOMAINS:
        for r in ROUNDS:
            for rep in REPS:
                cell_dir = args.results_root / f"{d}__{r}__rep{rep}"
                if not cell_dir.exists():
                    print(f"[warn] missing cell dir {cell_dir}")
                    continue
                ev = find_event_log(cell_dir)
                if ev is None:
                    print(f"[warn] no event_log.json under {cell_dir}")
                    continue
                al, tps, n = parse_event_log(ev)
                rows.append({
                    "variant": args.variant,
                    "domain": d,
                    "round": r,
                    "rep": rep,
                    "n_reqs": n,
                    "mean_AL": al,
                    "mean_tok_per_s": tps,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "variant", "domain", "round", "rep", "n_reqs", "mean_AL", "mean_tok_per_s"
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[ok] wrote {len(rows)} rows → {args.out}")

    # Console summary
    print("\nper-domain mean AL (averaged across round × rep):")
    by_domain: dict[str, list[float]] = {}
    total_n = 0
    weighted_sum = 0.0
    for r in rows:
        if r["mean_AL"] != r["mean_AL"]:  # NaN
            continue
        by_domain.setdefault(r["domain"], []).append(r["mean_AL"])
        total_n += r["n_reqs"]
        weighted_sum += r["mean_AL"] * r["n_reqs"]
    for d in DOMAINS:
        if d in by_domain:
            print(f"  {d:>12}  mean_AL = {mean(by_domain[d]):.3f}  (n={len(by_domain[d])} cells)")
    if total_n > 0:
        print(f"\nweighted mean_AL across all 240K reqs (4 cell × 5 domain): "
              f"{weighted_sum / total_n:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
