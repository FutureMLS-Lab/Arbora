#!/usr/bin/env python3
"""Phase 8 Variant B'-Reservoir: production-realistic replay segment builder.

Different from build_replay_segments.py (Variant A, stratified per-domain),
this builder mimics what a real production system can actually do:

- NO domain labels assumed (production traffic = stream of requests, no
  curated per-domain pools)
- NO future-domain leakage (only sample from already-seen segments)
- Reservoir-style sampling: at each replay slot, sample N reqs uniformly
  at random from the concatenation of all aurora_segments/round1/{seen domains}/

By default each replay slot is sized at 1% of the cumulative-seen pool
(`--size-ratio 0.01`, the production-realistic 1% reservoir setting we ship
in `run_aurora_replay_reservoir.sh`). Concrete sizes:

    replay_after_math :  240 random reqs from math (24K)        — 100% math
    replay_after_code :  480 random reqs from math+code (48K)   — ~50/50
    replay_after_cs   :  720 random reqs from math+code+cs (72K) — ~33/33/33
    replay_after_fin  :  960 random reqs from 4-domain (96K)    — ~25 each
    replay_after_chat : 1200 random reqs from 5-domain (120K)   — ~20 each

Total replay budget under `--size-ratio 0.01`: 240+480+720+960+1200 = 3.6K
reqs (Variant A stratified used 6K). The legacy `--slot-size` flag still
supports a fixed per-slot count for ablation experiments.

Why this is more production-realistic than Variant A:
- A assumed access to per-domain held-out [48K:50K] buffers, which requires
  explicit domain labels at training time AND held-out curation.
- Reservoir sampling assumes only a single fixed-size FIFO buffer of recent
  requests, no labels needed.

Output dir: cache/dataset/aurora_segments_replay_reservoir/
(Same structure as aurora_segments_replay/ but replay_after_X.jsonl content
differs — uniform sample from seen segs vs stratified per-domain.)

Determinism: each replay slot uses a SHA-derived seed
'aurora-demo1-replay-reservoir-v1-<slot_name>' so re-runs produce
byte-identical samples.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

DOMAINS = ("chat", "code", "commonsense", "finance", "math")
ROUND1_ORDER = ("math", "code", "commonsense", "finance", "chat")

# Each replay slot pulls from cumulative seen segments (round1 only)
RESERVOIR_SLOTS = [
    ("math", ["math"]),
    ("code", ["math", "code"]),
    ("commonsense", ["math", "code", "commonsense"]),
    ("finance", ["math", "code", "commonsense", "finance"]),
    ("chat", ["math", "code", "commonsense", "finance", "chat"]),
]


def derived_rng(key: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return random.Random(seed)


def reservoir_sample(seen_segments: list[Path], n: int, key: str) -> list[str]:
    """Concatenate all seen segments → uniform random sample N reqs.

    Equivalent to: read all lines, shuffle deterministically, take first N.
    Memory: O(total_seen_lines) — fine at 120K reqs max.
    """
    pool: list[str] = []
    for seg in seen_segments:
        with seg.open() as f:
            pool.extend(f.readlines())
    if len(pool) < n:
        raise RuntimeError(
            f"reservoir slot {key}: pool has only {len(pool)} reqs, need {n}"
        )
    rng = derived_rng(key)
    rng.shuffle(pool)
    return pool[:n]


def link_or_copy_base_segment(src: Path, dst: Path, mode: str = "symlink") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        dst.write_bytes(src.read_bytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache/dataset"),
    )
    ap.add_argument(
        "--source-segments-dir",
        type=Path,
        default=None,
        help="Existing aurora_segments dir (default: <cache-dir>/aurora_segments)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir (default: <cache-dir>/aurora_segments_replay_reservoir)",
    )
    ap.add_argument(
        "--size-ratio",
        type=float,
        default=0.01,
        help="Recap size as ratio of cumulative seen reqs (default: 0.01 = 1%%). "
        "Each slot's size = round(cumulative_seen * ratio). With default and "
        "PER_SEGMENT=24000: slots = 240 / 480 / 720 / 960 / 1200, total 3600.",
    )
    ap.add_argument(
        "--slot-size",
        type=int,
        default=None,
        help="DEPRECATED: fixed reqs per slot. If set, overrides --size-ratio "
        "and uses this constant size for all 5 slots.",
    )
    ap.add_argument(
        "--base-segment-mode",
        choices=("symlink", "copy"),
        default="symlink",
    )
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cache_dir = args.cache_dir
    src_seg_dir = args.source_segments_dir or (cache_dir / "aurora_segments")
    out_dir = args.out_dir or (cache_dir / "aurora_segments_replay_reservoir")

    if args.verify_only:
        print(f"=== VERIFY {out_dir} ===")
        ok = True
        for d in ROUND1_ORDER:
            p = out_dir / "round1" / f"{d}.jsonl"
            if not p.exists():
                print(f"  MISSING: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                print(f"  OK  base round1/{d}.jsonl ({n} lines)")
        for slot, seen_domains in RESERVOIR_SLOTS:
            p = out_dir / "round1" / f"replay_after_{slot}.jsonl"
            if not p.exists():
                print(f"  MISSING: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                # Determine expected size: --slot-size overrides --size-ratio
                if args.slot_size is not None:
                    expected = args.slot_size
                else:
                    cumulative = sum(
                        sum(1 for _ in (out_dir / "round1" / f"{d}.jsonl").open())
                        for d in seen_domains
                    )
                    expected = round(cumulative * args.size_ratio)
                tag = "OK " if n == expected else "BAD"
                print(
                    f"  {tag} replay_after_{slot}.jsonl ({n} lines, expected {expected})"
                )
                if n != expected:
                    ok = False
        for d in ROUND1_ORDER:
            p = out_dir / "round2" / f"{d}.jsonl"
            if not p.exists():
                print(f"  MISSING: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                print(f"  OK  base round2/{d}.jsonl ({n} lines)")
        if not ok:
            print("VERIFY FAILED")
            return 1
        print(f"VERIFY OK at {out_dir}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)

    # 1. Mirror 5 round1 base segments (symlink default) — same as Variant A.
    print(f"=== Mirror base round1 segments from {src_seg_dir} ({args.base_segment_mode}) ===")
    for d in ROUND1_ORDER:
        src = src_seg_dir / "round1" / f"{d}.jsonl"
        dst = out_dir / "round1" / f"{d}.jsonl"
        if not src.exists():
            print(f"FATAL: source segment missing: {src}", file=sys.stderr)
            return 1
        link_or_copy_base_segment(src, dst, args.base_segment_mode)
        print(f"  round1/{d}.jsonl -> {src.resolve()}")

    # 2. Build 5 reservoir replay slots from cumulative seen-so-far pool.
    if args.slot_size is not None:
        print(f"=== Build reservoir replay slots (fixed slot_size={args.slot_size}) ===")
    else:
        print(
            f"=== Build reservoir replay slots (size_ratio={args.size_ratio} of cumulative seen) ==="
        )
    for slot, seen_domains in RESERVOIR_SLOTS:
        out_path = out_dir / "round1" / f"replay_after_{slot}.jsonl"
        if out_path.exists() and not args.force:
            print(
                f"FATAL: refusing to overwrite {out_path}; use --force.",
                file=sys.stderr,
            )
            return 1
        seen_segments = [src_seg_dir / "round1" / f"{d}.jsonl" for d in seen_domains]
        # Compute slot size: --slot-size overrides --size-ratio
        if args.slot_size is not None:
            this_slot_size = args.slot_size
        else:
            cumulative = 0
            for seg in seen_segments:
                cumulative += sum(1 for _ in seg.open())
            this_slot_size = round(cumulative * args.size_ratio)
        sample = reservoir_sample(
            seen_segments,
            this_slot_size,
            key=f"aurora-demo1-replay-reservoir-v1-{slot}",
        )
        out_path.write_text("".join(sample))
        # Per-domain composition stats (informational only)
        comp = {d: 0 for d in seen_domains}
        # Cheap composition check: re-read each seen seg into a set of line→domain map
        line_to_domain = {}
        for d, seg in zip(seen_domains, seen_segments):
            with seg.open() as f:
                for line in f:
                    line_to_domain[line] = d
        for line in sample:
            if line in line_to_domain:
                comp[line_to_domain[line]] += 1
        comp_str = ", ".join(f"{d}={c}" for d, c in comp.items())
        print(
            f"  round1/replay_after_{slot}.jsonl: {len(sample)} reqs (composition: {comp_str})"
        )

    # 3. Mirror 5 round2 base segments.
    print(f"=== Mirror base round2 segments from {src_seg_dir} ({args.base_segment_mode}) ===")
    for d in ROUND1_ORDER:
        src = src_seg_dir / "round2" / f"{d}.jsonl"
        dst = out_dir / "round2" / f"{d}.jsonl"
        if not src.exists():
            print(f"FATAL: source segment missing: {src}", file=sys.stderr)
            return 1
        link_or_copy_base_segment(src, dst, args.base_segment_mode)
        print(f"  round2/{d}.jsonl -> {src.resolve()}")

    print()
    print(f"=== DONE — reservoir replay segments at {out_dir} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
