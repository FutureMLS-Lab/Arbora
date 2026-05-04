#!/usr/bin/env python3
"""Build shuffled traffic segments for catastrophic-forgetting ablation.

Reads cache/dataset/aurora_segments/round{1,2}/{math,code,commonsense,finance,chat}.jsonl
(10 files × 24K = 240K samples), concats them, shuffles deterministically,
splits into 10 chunks of 24K each, writes to
cache/dataset/aurora_segments_shuffled/round{1,2}/{math,...}.jsonl
(file *names* are kept identical so TRAFFIC_SEQ in run_aurora_sequential.sh
still resolves; the *content* is now domain-mixed).

Usage:
    python tools/build_shuffled_segments.py [--seed 42]
"""
import argparse
import random
from pathlib import Path

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
ROUNDS = [1, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", type=Path, default=Path("cache/dataset/aurora_segments"))
    ap.add_argument(
        "--dst", type=Path, default=Path("cache/dataset/aurora_segments_shuffled")
    )
    args = ap.parse_args()

    # 1) Read everything
    all_lines = []
    for r in ROUNDS:
        for dom in DOMAINS:
            p = args.src / f"round{r}" / f"{dom}.jsonl"
            with open(p) as f:
                lines = f.readlines()
            all_lines.extend(lines)
            print(f"  read {p}  n={len(lines):>6d}")

    print(f"Total: {len(all_lines)} samples")
    if len(all_lines) % 10 != 0:
        print(f"WARN: {len(all_lines)} not divisible by 10")

    # 2) Shuffle deterministically
    rng = random.Random(args.seed)
    rng.shuffle(all_lines)

    # 3) Split into 10 chunks
    chunk_size = len(all_lines) // 10
    args.dst.mkdir(parents=True, exist_ok=True)

    chunk_idx = 0
    for r in ROUNDS:
        rdir = args.dst / f"round{r}"
        rdir.mkdir(exist_ok=True)
        for dom in DOMAINS:
            chunk = all_lines[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            out = rdir / f"{dom}.jsonl"
            with open(out, "w") as f:
                f.writelines(chunk)
            print(f"  wrote {out}  n={len(chunk):>6d}  (chunk {chunk_idx})")
            chunk_idx += 1

    print(f"\nShuffled dataset at: {args.dst}")
    print("To use it: pass AURORA_SEGMENTS_DIR=<full path> to sbatch --export")


if __name__ == "__main__":
    main()
