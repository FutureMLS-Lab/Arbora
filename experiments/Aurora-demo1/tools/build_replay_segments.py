#!/usr/bin/env python3
"""Phase 8: build replay-mitigation traffic segments.

Schedule = sequential 10 segs + 5 inserted mini-replay slots after each
round-1 domain. Replay content drawn from each domain's pool[48K:50K]
held-out tail (zero overlap with any aurora_segments/round{1,2}/*.jsonl).

Output dir layout:

    cache/dataset/aurora_segments_replay/
        round1/
            math.jsonl              ← symlink (or copy) of aurora_segments/round1/math.jsonl
            replay_after_math.jsonl ← NEW: 400 reqs from math_held_out, internally shuffled
            code.jsonl              ← symlink
            replay_after_code.jsonl ← NEW: 800 reqs (400 math + 400 code, shuffled together)
            commonsense.jsonl       ← symlink
            replay_after_commonsense.jsonl ← NEW: 1200 reqs (math+code+cs shuffled)
            finance.jsonl           ← symlink
            replay_after_finance.jsonl ← NEW: 1600 reqs (math+code+cs+fin shuffled)
            chat.jsonl              ← symlink
            replay_after_chat.jsonl ← NEW: 2000 reqs (all 5 domains, shuffled)
        round2/
            math.jsonl              ← symlink of aurora_segments/round2/math.jsonl
            ...                     (5 segments, all symlinks)

Total reqs through traffic loop = 10×24K + (400+800+1200+1600+2000) = 246K
(vs sequential 240K, +2.5%).

Key invariants:
- Held-out source [48K:50K] uses the SAME deterministic shuffle key as
  build_traffic_segments.py (`aurora-demo1-pool-shuffle-v1-<domain>`), so
  the [48K:50K] slice is byte-identical across runs and zero-overlaps the
  [0:48K] used by aurora_segments/round{1,2}.
- Each replay_after_X.jsonl is internally re-shuffled with a SEPARATE
  per-replay-slot key (`aurora-demo1-replay-shuffle-v1-<slot>`) so that
  prompts within the replay segment are NOT domain-clumped (would
  degenerate the replay segment to another mini-sequential run).

Defaults (can override with CLI):
- Replay quota per prior domain: 400 reqs (~ 1.7% of segment, small enough
  not to dominate but large enough to refresh activations on previously
  seen prompts)
- Pool tail slice: [48000:50000] (2000 held-out reqs per domain, supports
  up to 5 replay slots × 400 each)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

DOMAINS = ("chat", "code", "commonsense", "finance", "math")

# Order matches sequential TRAFFIC_SEQ round 1: math → code → cs → fin → chat
ROUND1_ORDER = ("math", "code", "commonsense", "finance", "chat")

# replay_after_X uses prior domains in TRAFFIC_SEQ order up to AND INCLUDING X
REPLAY_SLOTS = [
    ("math", ["math"]),
    ("code", ["math", "code"]),
    ("commonsense", ["math", "code", "commonsense"]),
    ("finance", ["math", "code", "commonsense", "finance"]),
    ("chat", ["math", "code", "commonsense", "finance", "chat"]),
]


def deterministic_shuffle_in_place(lines: list[str], key: str) -> None:
    """Same as build_traffic_segments.py — SHA-256 derived seed, in-place shuffle."""
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    rng.shuffle(lines)


def shuffle_pool_get_held_out(
    pool_path: Path, domain: str, held_out_start: int, held_out_end: int
) -> list[str]:
    """Read pool, apply same shuffle as build_traffic_segments.py, return [start:end] slice.

    The shuffle key MUST match build_traffic_segments.py exactly so the
    [48K:50K] slice is byte-identical to a run reproducing it independently.
    """
    with pool_path.open() as f:
        lines = f.readlines()
    total = len(lines)
    if total < held_out_end:
        raise RuntimeError(
            f"{pool_path} only has {total} lines, need at least {held_out_end} "
            f"for held-out [{held_out_start}:{held_out_end}]"
        )
    deterministic_shuffle_in_place(
        lines, key=f"aurora-demo1-pool-shuffle-v1-{domain}"
    )
    return lines[held_out_start:held_out_end]


def build_replay_segment(
    held_out_by_domain: dict[str, list[str]],
    prior_domains: list[str],
    quota_per_domain: int,
    slot_name: str,
) -> list[str]:
    """Combine first <quota_per_domain> reqs of each prior domain's held-out,
    then deterministically shuffle the combined list using a per-slot key.
    """
    pooled: list[str] = []
    for d in prior_domains:
        chunk = held_out_by_domain[d][:quota_per_domain]
        if len(chunk) < quota_per_domain:
            raise RuntimeError(
                f"replay slot {slot_name}: domain {d} only "
                f"{len(chunk)} held-out reqs available, need {quota_per_domain}"
            )
        pooled.extend(chunk)
    # Per-slot shuffle key — distinct from pool-shuffle key
    deterministic_shuffle_in_place(
        pooled, key=f"aurora-demo1-replay-shuffle-v1-{slot_name}"
    )
    return pooled


def link_or_copy_base_segment(
    src: Path, dst: Path, mode: str = "symlink"
) -> None:
    """Mirror existing aurora_segments/<round>/<domain>.jsonl into replay dir."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        # Use absolute path to avoid breakage if cwd changes
        dst.symlink_to(src.resolve())
    else:
        dst.write_bytes(src.read_bytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache/dataset"),
        help="Repo-relative path to cache/dataset (default: cache/dataset)",
    )
    ap.add_argument(
        "--pool-template",
        type=str,
        default="onlinesd_{domain}_50k_with_resp.jsonl",
        help="Pool jsonl filename template, {domain} substituted",
    )
    ap.add_argument(
        "--source-segments-dir",
        type=Path,
        default=None,
        help="Existing sequential segments dir (default: <cache-dir>/aurora_segments)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output replay segments dir (default: <cache-dir>/aurora_segments_replay)",
    )
    ap.add_argument(
        "--quota-per-domain",
        type=int,
        default=400,
        help="Reqs per prior domain in each replay segment (default: 400)",
    )
    ap.add_argument(
        "--held-out-start",
        type=int,
        default=48000,
        help="Pool index start for held-out source (default: 48000)",
    )
    ap.add_argument(
        "--held-out-end",
        type=int,
        default=49991,
        help="Pool index end (exclusive) for held-out source (default: 49991, "
        "the smallest domain pool size — chat has 49991 lines vs others 50000)",
    )
    ap.add_argument(
        "--base-segment-mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="How to mirror base round{1,2} segments (default: symlink)",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip file generation, just verify existing dir layout + line counts",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing replay_after_X.jsonl (otherwise FATAL on collision)",
    )
    args = ap.parse_args()

    cache_dir = args.cache_dir
    src_seg_dir = args.source_segments_dir or (cache_dir / "aurora_segments")
    out_dir = args.out_dir or (cache_dir / "aurora_segments_replay")

    # ---- Verify-only path ------------------------------------------------
    if args.verify_only:
        print(f"=== VERIFY {out_dir} ===")
        ok = True
        # 5 base round1 segments
        for d in ROUND1_ORDER:
            p = out_dir / "round1" / f"{d}.jsonl"
            if not p.exists():
                print(f"  MISSING base round1: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                print(f"  OK  base round1/{d}.jsonl ({n} lines)")
        # 5 replay slots in round1
        for slot, prior in REPLAY_SLOTS:
            p = out_dir / "round1" / f"replay_after_{slot}.jsonl"
            if not p.exists():
                print(f"  MISSING replay slot: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                expected = len(prior) * args.quota_per_domain
                tag = "OK " if n == expected else "BAD"
                print(
                    f"  {tag} replay_after_{slot}.jsonl ({n} lines, expected {expected})"
                )
                if n != expected:
                    ok = False
        # 5 base round2 segments
        for d in ROUND1_ORDER:
            p = out_dir / "round2" / f"{d}.jsonl"
            if not p.exists():
                print(f"  MISSING base round2: {p}")
                ok = False
            else:
                n = sum(1 for _ in p.open())
                print(f"  OK  base round2/{d}.jsonl ({n} lines)")
        if not ok:
            print("VERIFY FAILED")
            return 1
        print(f"VERIFY OK — replay segments at {out_dir} are well-formed")
        return 0

    # ---- Build path ------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)

    # 1. Mirror 5 round1 base segments (symlink or copy) from existing
    #    aurora_segments/round1/<domain>.jsonl.
    print(f"=== Mirror base round1 segments from {src_seg_dir} ({args.base_segment_mode}) ===")
    for d in ROUND1_ORDER:
        src = src_seg_dir / "round1" / f"{d}.jsonl"
        dst = out_dir / "round1" / f"{d}.jsonl"
        if not src.exists():
            print(f"FATAL: source segment missing: {src}", file=sys.stderr)
            return 1
        link_or_copy_base_segment(src, dst, args.base_segment_mode)
        print(f"  round1/{d}.jsonl -> {src.resolve()}")

    # 2. Read held-out [48K:50K] for each domain (via same shuffle key).
    print(
        f"=== Extract held-out [{args.held_out_start}:{args.held_out_end}] per domain ==="
    )
    held_out_by_domain: dict[str, list[str]] = {}
    for d in DOMAINS:
        pool = cache_dir / args.pool_template.format(domain=d)
        if not pool.exists():
            print(f"FATAL: pool missing: {pool}", file=sys.stderr)
            return 1
        held_out_by_domain[d] = shuffle_pool_get_held_out(
            pool, d, args.held_out_start, args.held_out_end
        )
        print(f"  {d} held-out: {len(held_out_by_domain[d])} reqs")

    # 3. Build 5 replay slots in round1.
    print(f"=== Build replay slots (quota_per_domain={args.quota_per_domain}) ===")
    for slot, prior in REPLAY_SLOTS:
        out_path = out_dir / "round1" / f"replay_after_{slot}.jsonl"
        if out_path.exists() and not args.force:
            print(
                f"FATAL: refusing to overwrite {out_path}; use --force.",
                file=sys.stderr,
            )
            return 1
        seg = build_replay_segment(
            held_out_by_domain, prior, args.quota_per_domain, slot
        )
        out_path.write_text("".join(seg))
        print(
            f"  round1/replay_after_{slot}.jsonl: "
            f"{len(seg)} reqs from {','.join(prior)}"
        )

    # 4. Mirror 5 round2 base segments.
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
    print(f"=== DONE — replay segments at {out_dir} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
