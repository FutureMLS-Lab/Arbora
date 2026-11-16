#!/usr/bin/env python3
"""Find training prompts that contain a public evaluation question (exact, whitespace-normalized).

    scan_public_overlap.py <corpus.jsonl> <overlap.json> [--built-dir arbora/data/public/built]

A training row matches when its whitespace-normalized first user turn contains a whole whitespace-normalized
question of gsm8k, humaneval, math500, mbpp_full or mt_bench_turn1 (built by arbora/data/public/build_public_eval.py;
mt_bench_turn2 shares its first turn with turn 1); for MBPP the task text without its test asserts is matched too.
No semantic or fuzzy search. The output lists every match; arbora/data/qwen3-8b/filter_rows.py drops the matched
training ids.
"""
import argparse
import collections
import json
import time
from pathlib import Path

SETS = ("gsm8k", "humaneval", "math500", "mbpp_full", "mt_bench_turn1")


def norm(s):
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path, help="training JSONL with conversations[0] = user turn")
    ap.add_argument("output", type=Path)
    ap.add_argument("--built-dir", type=Path, default=Path(__file__).resolve().parents[1] / "public" / "built",
                    help="directory with the built public sets <set>.jsonl (default: data/public/built)")
    a = ap.parse_args()

    patterns = []
    for name in SETS:
        p = a.built_dir / f"{name}.jsonl"
        for line in p.open():
            r = json.loads(line)
            q = norm(r["conversations"][0]["content"])
            patterns.append((q, name, str(r["id"]), "whole"))
            if name == "mbpp_full":
                patterns.append((q.split("Your code should pass these tests:")[0].strip(), name, str(r["id"]),
                                 "task_without_tests"))
    index = collections.defaultdict(list)
    for q, n, i, kind in patterns:
        w = q.split()
        index[tuple(w[:4])].append((q, n, i, kind))
    firstwords = {k[0] for k in index}
    hits = collections.defaultdict(list)
    t = time.time()
    lineno = 0
    with a.corpus.open() as f:
        for lineno, line in enumerate(f, 1):
            r = json.loads(line)
            q = norm(r["conversations"][0]["content"])
            words = q.split()
            candidates = set()
            for j, w in enumerate(words):
                if w in firstwords:
                    candidates.update(index.get(tuple(words[j:j + 4]), []))
            for eq, n, i, kind in candidates:
                if eq in q:
                    hits[n].append({"train_id": r["id"], "eval_id": i, "kind": kind, "exact_whole": eq == q,
                                    "train_prompt": q[:900]})
            if lineno % 200000 == 0:
                print(json.dumps({"progress": lineno, "seconds": round(time.time() - t)}), flush=True)
    result = {"source": str(a.corpus), "source_rows": lineno, "eval_sets": sorted({n for _, n, _, _ in patterns}),
              "method": "whitespace-normalized exact whole question substring, plus MBPP task without tests; "
                        "no semantic/fuzzy search",
              "sets": {k: {"unique_eval_count": len({r["eval_id"] for r in v}),
                           "unique_train_ids": len({r["train_id"] for r in v}), "matches": v}
                       for k, v in hits.items()}}
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: {"unique_eval_count": v["unique_eval_count"], "unique_train_ids": v["unique_train_ids"]}
                      for k, v in result["sets"].items()}))


if __name__ == "__main__":
    main()
