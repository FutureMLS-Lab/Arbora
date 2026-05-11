"""Aggregate per-cell bench results into one CSV for §6 MoS analysis.

Reads bench_eagle3.py output JSON from
    <results-root>/<domain>__round{1,2}__rep{1,2}/<name>_results_<timestamp>.jsonl
(file naming verified vs benchmarks/bench_eagle3.py:267-272 — bench_eagle3
writes <name>_results_<timestamp>.jsonl, NOT event_log.json).

Schema (top level dict, with bench_name as the metrics key):
    {
      "model": "...",
      "<bench_name>": [
        {"batch_size": 1, "steps": 5, ..., "metrics": [
            {"latency": ..., "output_throughput": ...,
             "accept_length": <SGLang floor=1, includes bonus token>}
        ]}
      ]
    }

Subtracts 1.0 from accept_length to align with trainer floor=0 convention
used elsewhere in the paper.

Output: <results-root>/aggregate.csv  (one row per cell)
        + console summary (per-domain mean AL + 240K weighted overall mean).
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


def find_results_jsonl(cell_dir: Path) -> Path | None:
    """Latest *_results_*.jsonl under cell_dir (bench_eagle3 may write multiple
    if rerun; pick newest by mtime)."""
    candidates = sorted(cell_dir.rglob("*_results_*.jsonl"),
                        key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def parse_results_jsonl(path: Path) -> tuple[float, float, int]:
    """Return (mean_AL_floor0, mean_tok_per_s, num_samples) from
    <name>_results_<timestamp>.jsonl. The JSON is a single dict (not jsonl);
    despite the .jsonl extension, bench_eagle3 dumps it via json.dump.

    Subtracts 1.0 from accept_length to align with trainer floor=0 convention
    used elsewhere in the paper. Audit 2026-05-11 (REVIEW_REPORT_MOS.md M1):
    convention is correct; gap MoS-vs-B1 is framing + undertraining, not a
    floor mismatch bug.
    """
    text = path.read_text()
    data = json.loads(text)
    accept_lens: list[float] = []
    tps: list[float] = []
    num_samples = 0
    for k, v in data.items():
        if k == "model" or not isinstance(v, list):
            continue
        for entry in v:
            if not isinstance(entry, dict):
                continue
            num_samples = max(num_samples, int(entry.get("num_samples", 0) or 0))
            for m in entry.get("metrics", []) or []:
                a = m.get("accept_length")
                t = m.get("output_throughput")
                if a is not None:
                    accept_lens.append(float(a))
                if t is not None:
                    tps.append(float(t))
    if not accept_lens:
        return float("nan"), float("nan"), num_samples
    al0 = mean(accept_lens) - 1.0  # SGLang floor=1 → trainer floor=0
    return al0, (mean(tps) if tps else float("nan")), num_samples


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
                jsn = find_results_jsonl(cell_dir)
                if jsn is None:
                    print(f"[warn] no *_results_*.jsonl under {cell_dir}")
                    continue
                al, tps, n = parse_results_jsonl(jsn)
                rows.append({
                    "variant": args.variant,
                    "domain": d,
                    "round": r,
                    "rep": rep,
                    "n_reqs": n,
                    "mean_AL": al,
                    "mean_tok_per_s": tps,
                    "source_file": jsn.name,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "variant", "domain", "round", "rep", "n_reqs", "mean_AL",
            "mean_tok_per_s", "source_file",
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
            print(f"  {d:>12}  mean_AL = {mean(by_domain[d]):.3f}  "
                  f"(n={len(by_domain[d])} cells)")
    if total_n > 0:
        print(f"\nweighted mean_AL across all 240K reqs (4 cell × 5 domain): "
              f"{weighted_sum / total_n:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
