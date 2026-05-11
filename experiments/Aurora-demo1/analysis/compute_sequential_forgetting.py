"""Compute per-domain forgetting drop for sequential / shuffled runs.

Convention (matches §4.5 4round drops + §7.3 ablation - pct_1 binning):
    drop = R2/X start (first 1% bin) - R1/X end (last 1% bin)
- drop < 0 = forgot acceptance ability across rounds
- drop > 0 = continuous learning (no isolation)

At PER_SEG=24K, 1% = 240 reqs. pct_1 binning is segment-length-normalized
so cross-PER_SEG comparisons (codetwice 6-seg vs 4round 20-seg) line up.

Run on cluster:
    python analysis/compute_sequential_forgetting.py
"""
import csv
from pathlib import Path

RUNS = [
    "sequential_seed42",
    "sequential_seed43",
    "shuffled_seed42",
    "shuffled_seed43",
    "phase7_llama_sequential_seed42",
]


def per_domain_drops(run):
    csv_path = Path(f"experiments/Aurora-demo1/results/{run}/al_segment_bins.csv")
    if not csv_path.exists():
        print(f"{run}: missing CSV ({csv_path})")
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
    rows_out = []
    for r1_idx in range(5):
        r2_idx = r1_idx + 5
        if r1_idx not in seg_last or r2_idx not in seg_first:
            continue
        r1_name, r1_end = seg_last[r1_idx]
        r2_name, r2_start = seg_first[r2_idx]
        drop = r2_start - r1_end  # next - prev (drop < 0 = forgot)
        domain = r1_name.split("/")[-1]
        rows_out.append((domain, r1_end, r2_start, drop))
    return rows_out


def main():
    for run in RUNS:
        out = per_domain_drops(run)
        if out is None:
            continue
        print(f"\n{run}: drop = R2/X start (first 1%) - R1/X end (last 1%); drop < 0 = forgot")
        print(f"{'domain':>12}  {'R1_end':>8}  {'R2_start':>9}  {'drop':>7}  {'ratio':>7}")
        print("-" * 55)
        total = 0
        ratios = []
        for d, e, s, dr in out:
            ratio = dr / e * 100 if e > 0 else float("nan")
            ratios.append(ratio)
            print(f"{d:>12}  {e:>8.3f}  {s:>9.3f}  {dr:>+7.3f}  {ratio:>+6.1f}%")
            total += dr
        if ratios:
            mean_ratio = sum(ratios) / len(ratios)
            print(f"{'mean':>12}  {'':>8}  {'':>9}  {total / len(out):>+7.3f}  {mean_ratio:>+6.1f}%")


if __name__ == "__main__":
    main()
