#!/usr/bin/env python3
"""Slice each domain's 50K-sample pool into K non-overlapping segments of N
samples (driving Aurora online traffic), AND assemble three derived datasets
used by Phase 0.5 baselines + Phase 3 trainer bootstrap.

Input pools (must already exist; from demo2's onlinesd preprocessing):
    cache/dataset/onlinesd_chat_50k_with_resp.jsonl
    cache/dataset/onlinesd_code_50k_with_resp.jsonl
    cache/dataset/onlinesd_commonsense_50k_with_resp.jsonl
    cache/dataset/onlinesd_finance_50k_with_resp.jsonl
    cache/dataset/onlinesd_math_50k_with_resp.jsonl

Each pool is 50K samples. The file name does NOT include "shuffled" — these
are demo2's domain-grouped 50K subsets, NOT pre-shuffled. To guarantee
non-overlapping AND uncorrelated round1/round2 segments, this script applies
a deterministic per-domain shuffle BEFORE slicing.

Outputs (default --segments 2 --per-segment 24000, leaves buffer in ~50K pool):

  Per-segment traffic jsonls (Aurora online run consumes these one at a time):
    cache/dataset/aurora_segments/round1/{chat,code,commonsense,finance,math}.jsonl  (24K each)
    cache/dataset/aurora_segments/round2/{chat,code,commonsense,finance,math}.jsonl  (24K each)

  Baseline assemblies (Phase 0.5 trains static drafts on these — control variable
  = same data online sees, only shuffle order differs):
    cache/dataset/aurora_baseline_round1_shuffled.jsonl     (5 × 24K = 120K, round1 cat'd + shuffled)
    cache/dataset/aurora_baseline_round1_2_shuffled.jsonl   (5 × 48K = 240K, round1+round2 cat'd + shuffled)

  Bootstrap seed (Aurora trainer's `dataset.train_data_path`; minimal so the
  online callback dominates training signal):
    cache/dataset/aurora_bootstrap_seed_1k.jsonl            (5 × 200 = 1000 from round1 head)

Aborts if any pool has fewer than `segments * per_segment` samples.
Default fail-fast on existing outputs; --force overwrites.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

DOMAINS = ("chat", "code", "commonsense", "finance", "math")


def deterministic_shuffle_in_place(lines: list[str], key: str) -> None:
    """Shuffle in place using a deterministic SHA-derived seed."""
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    rng.shuffle(lines)


def slice_pool_with_shuffle(
    pool: Path,
    out_dir: Path,
    segments: int,
    per_segment: int,
    domain: str,
) -> tuple[int, list[int], dict[int, list[str]]]:
    """Read entire pool, deterministic-shuffle, write to round{1..N}/<domain>.jsonl.

    Returns (total_lines_in_pool, samples_per_round_actually_written,
             {round_index_0_based: lines_in_that_round}) for caller to assemble
    baselines.
    """
    needed = segments * per_segment
    with pool.open() as fin:
        all_lines = fin.readlines()
    total = len(all_lines)
    if total < needed:
        return total, [0] * segments, {r: [] for r in range(segments)}

    deterministic_shuffle_in_place(
        all_lines,
        key=f"aurora-demo1-pool-shuffle-v1-{domain}",
    )

    round_lines: dict[int, list[str]] = {r: [] for r in range(segments)}
    written = [0] * segments
    for r in range(1, segments + 1):
        (out_dir / f"round{r}").mkdir(parents=True, exist_ok=True)
        chunk = all_lines[(r - 1) * per_segment : r * per_segment]
        out_path = out_dir / f"round{r}" / f"{domain}.jsonl"
        with out_path.open("w") as fo:
            fo.writelines(chunk)
        written[r - 1] = len(chunk)
        round_lines[r - 1] = chunk
    return total, written, round_lines


def write_baseline(
    out_path: Path,
    lines_by_domain: dict[str, list[str]],
    shuf_key: str,
    force: bool,
) -> int:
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


def write_bootstrap_seed(
    out_path: Path,
    round1_lines: dict[str, list[str]],
    n_per_domain: int,
    shuf_key: str,
    force: bool,
) -> int:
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
    ap.add_argument(
        "--out-dir", type=Path, default=Path("cache/dataset/aurora_segments")
    )
    ap.add_argument("--baseline-out-dir", type=Path, default=Path("cache/dataset"))
    ap.add_argument("--segments", type=int, default=2)
    ap.add_argument(
        "--per-segment",
        type=int,
        default=24000,
        help="Samples per (domain, round) segment. Default 24000 leaves "
        "a small buffer in the demo2 ~50K pools (the '50k' filename "
        "is approximate; chat pool is 49991, others vary slightly). "
        "2×24K=48K used, ≥2K buffer per pool.",
    )
    ap.add_argument("--bootstrap-per-domain", type=int, default=200)
    ap.add_argument("--domains", type=str, nargs="*", default=list(DOMAINS))
    ap.add_argument(
        "--pool-template",
        type=str,
        default="onlinesd_{domain}_50k_with_resp.jsonl",
        help="Pool filename template; {domain} substituted in.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing outputs (default: fail-fast on conflict)",
    )
    args = ap.parse_args()

    needed = args.segments * args.per_segment

    # Pre-flight: pool sizes
    pools = {}
    for d in args.domains:
        p = args.cache_dir / args.pool_template.format(domain=d)
        if not p.exists():
            print(f"FATAL: missing pool {p}", file=sys.stderr)
            return 1
        with p.open() as f:
            n = sum(1 for _ in f)
        if n < needed:
            print(
                f"FATAL: {p} has {n} samples but need {needed} (= {args.segments}×{args.per_segment})",
                file=sys.stderr,
            )
            return 1
        pools[d] = (p, n)
        print(f"  {d:12s}  pool={n:>7d}  need={needed:>7d}  ok")

    # Pre-flight: existing-output guard for ALL outputs at once
    expected_outputs: list[Path] = []
    for r in range(1, args.segments + 1):
        for d in args.domains:
            expected_outputs.append(args.out_dir / f"round{r}" / f"{d}.jsonl")
    expected_outputs.append(
        args.baseline_out_dir / "aurora_baseline_round1_shuffled.jsonl"
    )
    if args.segments >= 2:
        expected_outputs.append(
            args.baseline_out_dir / "aurora_baseline_round1_2_shuffled.jsonl"
        )
    expected_outputs.append(args.baseline_out_dir / "aurora_bootstrap_seed_1k.jsonl")

    existing = [p for p in expected_outputs if p.exists()]
    if existing and not args.force:
        print(
            "FATAL: refusing to overwrite existing files. Use --force to override:",
            file=sys.stderr,
        )
        for p in existing[:10]:
            print(f"  {p}", file=sys.stderr)
        if len(existing) > 10:
            print(f"  ... ({len(existing) - 10} more)", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.baseline_out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Per-segment slicing (with deterministic shuffle per pool) ----
    round_lines_by_domain: dict[int, dict[str, list[str]]] = {
        r: {} for r in range(args.segments)
    }
    total_segment_samples = 0
    for d, (p, n) in pools.items():
        total_pool, written, round_lines = slice_pool_with_shuffle(
            p,
            args.out_dir,
            args.segments,
            args.per_segment,
            d,
        )
        for r, w in enumerate(written, 1):
            if w != args.per_segment:
                print(
                    f"WARN: {d} round{r} got {w} samples (expected {args.per_segment})",
                    file=sys.stderr,
                )
            total_segment_samples += w
        for r_idx in range(args.segments):
            round_lines_by_domain[r_idx][d] = round_lines[r_idx]
        print(
            f"  segments {d}: "
            + ", ".join(f"r{i+1}={w}" for i, w in enumerate(written))
        )

    # ---- 2. Baseline assemblies ----
    n1 = write_baseline(
        args.baseline_out_dir / "aurora_baseline_round1_shuffled.jsonl",
        round_lines_by_domain[0],
        shuf_key="aurora-demo1-baseline-round1-v1",
        force=args.force,
    )
    print(
        f"  baseline-1 (round1 shuffled): {n1} samples → {args.baseline_out_dir / 'aurora_baseline_round1_shuffled.jsonl'}"
    )

    if args.segments >= 2:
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
        print(
            f"  baseline-2 (round1+round2 shuffled): {n2} samples → {args.baseline_out_dir / 'aurora_baseline_round1_2_shuffled.jsonl'}"
        )

    # ---- 3. Bootstrap seed ----
    nb = write_bootstrap_seed(
        args.baseline_out_dir / "aurora_bootstrap_seed_1k.jsonl",
        round_lines_by_domain[0],
        n_per_domain=args.bootstrap_per_domain,
        shuf_key="aurora-demo1-bootstrap-seed-v1",
        force=args.force,
    )
    print(
        f"  bootstrap seed: {nb} samples ({args.bootstrap_per_domain}/domain) → {args.baseline_out_dir / 'aurora_bootstrap_seed_1k.jsonl'}"
    )

    print(
        f"\nDone. Wrote {total_segment_samples} traffic segment samples + "
        f"baselines + bootstrap."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
