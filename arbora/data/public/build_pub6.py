#!/usr/bin/env python3
"""Concatenate the six built public sets into one evaluation file for the Qwen3.8-27B runs.

    build_pub6.py --built-dir arbora/data/public/built --turn2 arbora/data/public/built/mt_bench_turn2_qwen3.8-27b.jsonl \
        --output arbora/data/public/built/pub6.jsonl

The sets are written in the order of their file names: gsm8k, humaneval, math500, mbpp_full, mt_bench_turn1,
mt_bench_turn2_qwen3.8-27b (the target's own turn-1 answers); rows keep their order within a set; 2,643 rows. In every
row "id" becomes "<set>:<id>" (e.g. "gsm8k:0", "humaneval:HumanEval/0") and "domain" the set's file name (e.g.
"mt_bench_turn2_qwen3.8-27b"), so per-set AL and throughput are split by domain; the conversations are unchanged.
"""
import argparse
import json
from pathlib import Path

SETS = ("gsm8k", "humaneval", "math500", "mbpp_full", "mt_bench_turn1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built-dir", type=Path, required=True)
    ap.add_argument("--turn2", type=Path, required=True, help="the target's mt_bench_turn2 file")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    paths = sorted([a.built_dir / f"{name}.jsonl" for name in SETS] + [a.turn2], key=lambda p: p.stem)
    counts = {}
    with a.output.open("w", encoding="utf-8") as out:
        for path in paths:
            n = 0
            for line in path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["id"] = f"{path.stem}:{row['id']}"
                row["domain"] = path.stem
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            counts[path.stem] = n
    print(json.dumps({"output": str(a.output), "rows": sum(counts.values()), "sets": counts}))


if __name__ == "__main__":
    main()
