#!/usr/bin/env python3
"""Slice each domain's pre-shuffled training pool into K non-overlapping
segments of N samples, used as Aurora online traffic over time.

Input pools (must already exist; from demo2's onlinesd preprocessing):
    cache/dataset/merged/merged_chat_train_shuffled.jsonl       (~100K samples)
    cache/dataset/merged/merged_code_train_shuffled.jsonl       (~200K samples)
    cache/dataset/merged/merged_commonsense_train_shuffled.jsonl (~100K samples)
    cache/dataset/merged/merged_finance_train_shuffled.jsonl    (~68K samples)
    cache/dataset/merged/merged_math_train_shuffled.jsonl       (~147K samples)

Output (default --segments 2 --per-segment 30000):
    cache/dataset/aurora_segments/round1/{chat,code,commonsense,finance,math}.jsonl  (30K each)
    cache/dataset/aurora_segments/round2/{chat,code,commonsense,finance,math}.jsonl  (30K each)

The two rounds for each domain are NON-overlapping slices of the pool — round1 =
samples [0:30K], round2 = samples [30K:60K] — so the trainer sees fresh data
each visit while staying within-distribution.

Aborts if any pool has fewer than `segments * per_segment` samples (so finance @
68K with 2x30K=60K is OK, but 3x30K=90K would fail with a clear error).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DOMAINS = ("chat", "code", "commonsense", "finance", "math")


def slice_pool(pool: Path, out_dir: Path, segments: int, per_segment: int) -> tuple[int, list[int]]:
    """Stream the JSONL once, write to round1/<pool>.jsonl, round2/<pool>.jsonl, ...

    Returns (total_lines_in_pool, samples_per_round_actually_written).
    """
    needed = segments * per_segment
    out_files = []
    written = [0] * segments
    try:
        for r in range(1, segments + 1):
            (out_dir / f"round{r}").mkdir(parents=True, exist_ok=True)
            f = (out_dir / f"round{r}" / pool.stem.replace("merged_", "").replace("_train_shuffled", "") ).with_suffix(".jsonl").open("w")
            out_files.append(f)

        total = 0
        with pool.open() as fin:
            for line in fin:
                if total < needed:
                    r = total // per_segment
                    out_files[r].write(line)
                    written[r] += 1
                total += 1
    finally:
        for f in out_files:
            f.close()
    return total, written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path,
                    default=Path("cache/dataset"),
                    help="Root of dataset cache (relative to SpecForge repo root)")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("cache/dataset/aurora_segments"),
                    help="Output dir; will create round1/, round2/, ...")
    ap.add_argument("--segments", type=int, default=2,
                    help="How many rounds (= visits to each domain). Default 2.")
    ap.add_argument("--per-segment", type=int, default=30000,
                    help="Samples per (domain, round) segment. Default 30000.")
    ap.add_argument("--domains", type=str, nargs="*", default=list(DOMAINS),
                    help=f"Domain list to process (default: {DOMAINS})")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing segment jsonls (default: fail-fast if any "
                         "round{R}/<domain>.jsonl already exists)")
    args = ap.parse_args()

    pool_dir = args.cache_dir / "merged"
    needed = args.segments * args.per_segment

    # Pre-flight: check all pools exist and are big enough
    pools = {}
    for d in args.domains:
        p = pool_dir / f"merged_{d}_train_shuffled.jsonl"
        if not p.exists():
            print(f"FATAL: missing pool {p}", file=sys.stderr)
            return 1
        # Cheap line count via wc -l would shell-out; use python
        with p.open() as f:
            n = sum(1 for _ in f)
        if n < needed:
            print(f"FATAL: {p} has {n} samples but need {needed} (= {args.segments} x {args.per_segment})",
                  file=sys.stderr)
            return 1
        pools[d] = (p, n)
        print(f"  {d:12s}  pool={n:>7d}  need={needed:>7d}  ok")

    # Fail-fast on existing outputs (silent overwrite is a P1 footgun for reproducibility).
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for r in range(1, args.segments + 1):
        for d in args.domains:
            p = args.out_dir / f"round{r}" / f"{d}.jsonl"
            if p.exists():
                existing.append(p)
    if existing and not args.force:
        print("FATAL: refusing to overwrite existing segment files. Use --force to override:",
              file=sys.stderr)
        for p in existing[:10]:
            print(f"  {p}", file=sys.stderr)
        if len(existing) > 10:
            print(f"  ... ({len(existing) - 10} more)", file=sys.stderr)
        return 1

    total_written = 0
    for d, (p, n) in pools.items():
        total_pool, written = slice_pool(p, args.out_dir, args.segments, args.per_segment)
        for r, w in enumerate(written, 1):
            if w != args.per_segment:
                print(f"WARN: {d} round{r} got {w} samples (expected {args.per_segment})",
                      file=sys.stderr)
            total_written += w
        print(f"  wrote {d}: " + ", ".join(f"r{i+1}={w}" for i, w in enumerate(written)))

    print(f"\nDone. Wrote {total_written} samples across "
          f"{len(args.domains)} domains × {args.segments} rounds → {args.out_dir}/")
    print("Segment files:")
    for r in range(1, args.segments + 1):
        for d in args.domains:
            f = args.out_dir / f"round{r}" / f"{d}.jsonl"
            print(f"  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
