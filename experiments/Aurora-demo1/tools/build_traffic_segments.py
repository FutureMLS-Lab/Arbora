#!/usr/bin/env python3
"""Slice each domain's pre-shuffled training pool into K non-overlapping
segments of N samples (driving Aurora online traffic), AND assemble three
derived datasets used by Phase 0.5 baselines + Phase 3 trainer bootstrap.

Input pools (must already exist; from demo2's onlinesd preprocessing):
    cache/dataset/merged/merged_chat_train_shuffled.jsonl       (~100K samples)
    cache/dataset/merged/merged_code_train_shuffled.jsonl       (~200K samples)
    cache/dataset/merged/merged_commonsense_train_shuffled.jsonl (~100K samples)
    cache/dataset/merged/merged_finance_train_shuffled.jsonl    (~68K samples)
    cache/dataset/merged/merged_math_train_shuffled.jsonl       (~147K samples)

Outputs (default --segments 2 --per-segment 30000):

  Per-segment traffic jsonls (Aurora online run consumes these one at a time):
    cache/dataset/aurora_segments/round1/{chat,code,commonsense,finance,math}.jsonl  (30K each)
    cache/dataset/aurora_segments/round2/{chat,code,commonsense,finance,math}.jsonl  (30K each)

  Baseline assemblies (Phase 0.5 trains static drafts on these — control variable
  = same data that online sees, but shuffled-uniform instead of sequential):
    cache/dataset/aurora_baseline_round1_shuffled.jsonl     (5 × 30K = 150K, round1 cat'd + shuffled)
    cache/dataset/aurora_baseline_round1_2_shuffled.jsonl   (5 × 60K = 300K, round1+round2 cat'd + shuffled)

  Bootstrap seed (Aurora trainer's `dataset.train_data_path`; minimal so the
  online callback dominates training signal):
    cache/dataset/aurora_bootstrap_seed_1k.jsonl            (5 × 200 = 1000 from round1 head)

Aborts if any pool has fewer than `segments * per_segment` samples.

Idempotence: default fail-fast if any output file exists. --force overwrites.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
import random

DOMAINS = ("chat", "code", "commonsense", "finance", "math")


def deterministic_shuffle_in_place(lines: list[str], key: str) -> None:
    """Shuffle in place using a deterministic SHA-derived seed."""
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    rng.shuffle(lines)


def slice_pool(pool: Path, out_dir: Path, segments: int, per_segment: int) -> tuple[int, list[int], dict[int, list[str]]]:
    """Stream the JSONL once, write to round1/<pool>.jsonl, round2/<pool>.jsonl, ...

    Also returns a dict {round_index_0_based: lines_in_that_round} so caller can
    assemble baselines without re-reading the file.
    """
    needed = segments * per_segment
    out_files = []
    written = [0] * segments
    round_lines: dict[int, list[str]] = {r: [] for r in range(segments)}
    domain = pool.stem.replace("merged_", "").replace("_train_shuffled", "")
    try:
        for r in range(1, segments + 1):
            (out_dir / f"round{r}").mkdir(parents=True, exist_ok=True)
            f = (out_dir / f"round{r}" / domain).with_suffix(".jsonl").open("w")
            out_files.append(f)

        total = 0
        with pool.open() as fin:
            for line in fin:
                if total < needed:
                    r = total // per_segment
                    out_files[r].write(line)
                    written[r] += 1
                    round_lines[r].append(line)
                total += 1
    finally:
        for f in out_files:
            f.close()
    return total, written, round_lines


def write_baseline(out_path: Path, lines_by_domain: dict[str, list[str]], shuf_key: str,
                   force: bool) -> int:
    """Cat all domain lines, deterministic-shuffle, write to out_path."""
    if out_path.exists() and not force:
        print(f"FATAL: refusing to overwrite {out_path}; use --force.", file=sys.stderr)
        sys.exit(1)
    pooled: list[str] = []
    for d in sorted(lines_by_domain.keys()):
        pooled.extend(lines_by_domain[d])
    deterministic_shuffle_in_place(pooled, shuf_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.writelines(pooled)
    return len(pooled)


def write_bootstrap_seed(out_path: Path, round1_lines: dict[str, list[str]], n_per_domain: int,
                         shuf_key: str, force: bool) -> int:
    """Take the first n_per_domain samples from each domain's round1 slice,
    deterministic-shuffle, write."""
    if out_path.exists() and not force:
        print(f"FATAL: refusing to overwrite {out_path}; use --force.", file=sys.stderr)
        sys.exit(1)
    pooled: list[str] = []
    for d in sorted(round1_lines.keys()):
        pooled.extend(round1_lines[d][:n_per_domain])
    deterministic_shuffle_in_place(pooled, shuf_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.writelines(pooled)
    return len(pooled)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("cache/dataset"))
    ap.add_argument("--out-dir", type=Path, default=Path("cache/dataset/aurora_segments"),
                    help="Output dir for per-segment jsonls (round1/, round2/, ...)")
    ap.add_argument("--baseline-out-dir", type=Path, default=Path("cache/dataset"),
                    help="Where to write aurora_baseline_*_shuffled.jsonl + bootstrap_seed.jsonl")
    ap.add_argument("--segments", type=int, default=2)
    ap.add_argument("--per-segment", type=int, default=30000)
    ap.add_argument("--bootstrap-per-domain", type=int, default=200,
                    help="Samples per domain for bootstrap seed (5*200=1000 default).")
    ap.add_argument("--domains", type=str, nargs="*", default=list(DOMAINS))
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing outputs (default: fail-fast on any conflict)")
    args = ap.parse_args()

    pool_dir = args.cache_dir / "merged"
    needed = args.segments * args.per_segment

    # Pre-flight: pool sizes
    pools = {}
    for d in args.domains:
        p = pool_dir / f"merged_{d}_train_shuffled.jsonl"
        if not p.exists():
            print(f"FATAL: missing pool {p}", file=sys.stderr); return 1
        with p.open() as f:
            n = sum(1 for _ in f)
        if n < needed:
            print(f"FATAL: {p} has {n} samples but need {needed} (= {args.segments}×{args.per_segment})",
                  file=sys.stderr); return 1
        pools[d] = (p, n)
        print(f"  {d:12s}  pool={n:>7d}  need={needed:>7d}  ok")

    # Pre-flight: existing-output guard for all outputs at once
    expected_outputs: list[Path] = []
    for r in range(1, args.segments + 1):
        for d in args.domains:
            expected_outputs.append(args.out_dir / f"round{r}" / f"{d}.jsonl")
    expected_outputs.append(args.baseline_out_dir / "aurora_baseline_round1_shuffled.jsonl")
    if args.segments >= 2:
        expected_outputs.append(args.baseline_out_dir / "aurora_baseline_round1_2_shuffled.jsonl")
    expected_outputs.append(args.baseline_out_dir / "aurora_bootstrap_seed_1k.jsonl")

    existing = [p for p in expected_outputs if p.exists()]
    if existing and not args.force:
        print("FATAL: refusing to overwrite existing files. Use --force to override:",
              file=sys.stderr)
        for p in existing[:10]:
            print(f"  {p}", file=sys.stderr)
        if len(existing) > 10:
            print(f"  ... ({len(existing) - 10} more)", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.baseline_out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Per-segment slicing ----
    round_lines_by_domain: dict[int, dict[str, list[str]]] = {r: {} for r in range(args.segments)}
    total_segment_samples = 0
    for d, (p, n) in pools.items():
        total_pool, written, round_lines = slice_pool(p, args.out_dir, args.segments, args.per_segment)
        for r, w in enumerate(written, 1):
            if w != args.per_segment:
                print(f"WARN: {d} round{r} got {w} samples (expected {args.per_segment})",
                      file=sys.stderr)
            total_segment_samples += w
        for r_idx in range(args.segments):
            round_lines_by_domain[r_idx][d] = round_lines[r_idx]
        print(f"  segments {d}: " + ", ".join(f"r{i+1}={w}" for i, w in enumerate(written)))

    # ---- 2. Baseline assemblies (offline-shuffled controls) ----
    # baseline-1: round1 only, 5 × 30K = 150K
    n1 = write_baseline(
        args.baseline_out_dir / "aurora_baseline_round1_shuffled.jsonl",
        round_lines_by_domain[0],
        shuf_key="aurora-demo1-baseline-round1-v1",
        force=args.force,
    )
    print(f"  baseline-1 (round1 shuffled): {n1} samples → {args.baseline_out_dir / 'aurora_baseline_round1_shuffled.jsonl'}")

    if args.segments >= 2:
        # baseline-1+2: round1 + round2, 5 × 60K = 300K
        merged: dict[str, list[str]] = {d: [] for d in args.domains}
        for r_idx in (0, 1):
            for d, lines in round_lines_by_domain[r_idx].items():
                merged[d].extend(lines)
        n2 = write_baseline(
            args.baseline_out_dir / "aurora_baseline_round1_2_shuffled.jsonl",
            merged,
            shuf_key="aurora-demo1-baseline-round1-2-v1",
            force=args.force,
        )
        print(f"  baseline-2 (round1+round2 shuffled): {n2} samples → {args.baseline_out_dir / 'aurora_baseline_round1_2_shuffled.jsonl'}")

    # ---- 3. Bootstrap seed (Aurora trainer's dataset.train_data_path) ----
    nb = write_bootstrap_seed(
        args.baseline_out_dir / "aurora_bootstrap_seed_1k.jsonl",
        round_lines_by_domain[0],
        n_per_domain=args.bootstrap_per_domain,
        shuf_key="aurora-demo1-bootstrap-seed-v1",
        force=args.force,
    )
    print(f"  bootstrap seed: {nb} samples ({args.bootstrap_per_domain}/domain) → {args.baseline_out_dir / 'aurora_bootstrap_seed_1k.jsonl'}")

    print(f"\nDone. Wrote {total_segment_samples} traffic segment samples + "
          f"baselines + bootstrap.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
