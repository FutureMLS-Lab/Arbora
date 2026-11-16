#!/usr/bin/env python3
"""Merge generated response shards into one file in prompt-file order.

    merge_shards.py --prompts prompts.jsonl --out responses.jsonl shard0.jsonl shard1.jsonl ...

Rows are deduplicated by id (the first occurrence in the given shard order is kept), unparsable lines are skipped,
and the output follows the order of the prompt file. Prompts without a generated row (e.g. a request that failed
because the prompt alone exceeds the server's --max-model-len) are reported and left out.
"""
import argparse
import collections
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True, help="prompt JSONL that defines the ids and their order")
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+", help="generated JSONL shards")
    a = ap.parse_args()

    want = [json.loads(line)["id"] for line in open(a.prompts)]
    wantset = set(want)
    assert len(want) == len(wantset), "duplicate ids in prompt file"
    rows = {}
    dup = bad = 0
    for p in a.shards:
        n = 0
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                n += 1
                if r["id"] in rows:
                    dup += 1
                    continue
                rows[r["id"]] = line if line.endswith("\n") else line + "\n"
        print(f"{p}: {n} rows")
    missing = [i for i in want if i not in rows]
    extra = [i for i in rows if i not in wantset]
    print(f"unique {len(rows)} | dup {dup} | bad lines {bad} | missing {len(missing)} | extra {len(extra)}")
    if missing[:5]:
        print("missing sample", missing[:5])
    with open(a.out, "w") as o:
        for i in want:
            if i in rows:
                o.write(rows[i])
    fr = collections.Counter()
    toks = []
    think = 0
    for i in want:
        if i not in rows:
            continue
        r = json.loads(rows[i])
        fr[r.get("finish_reason")] += 1
        toks.append(r.get("gen_tokens") or 0)
        think += "</think>" in r["conversations"][1]["content"]
    toks.sort()
    n = len(toks)
    print(f"written {n} rows (prompt order) | finish {dict(fr)} | gen tokens mean {sum(toks) / max(n, 1):.0f} "
          f"p50 {toks[n // 2] if n else 0} p90 {toks[int(n * 0.9)] if n else 0} total {sum(toks) / 1e6:.0f}M | "
          f"rows with </think>: {think} ({100 * think / max(n, 1):.1f}%)")


if __name__ == "__main__":
    main()
