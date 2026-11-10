#!/usr/bin/env python3
"""Draw path-scorer training prompts from a prompt pool, excluding the evaluation prompts.

Draws --n rows at random (random.Random(seed).sample) from the pool rows whose first turn is a user turn not equal to
any evaluation prompt, and writes them in the prompt-file format ({"id", "domain": "train", "conversations": the
first two turns}); the dump client sends the user turn. Settings: one file for the path scorers of every
released-drafter target (GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B, Muse-Glimmer-30B, Gemma-4-31B-it):
--n 20000 --seed 6; the Qwen3.8-27B cached-training dump --n 2000 --seed 5. These seeds are not the paper's: same
procedure, different draws (the paper's prompt pool is not released).
"""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, help="prompt pool jsonl ({'id', 'conversations'})")
    ap.add_argument("--eval-prompts", required=True, help="evaluation prompt file jsonl (excluded prompts)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    ev = {json.loads(line)["conversations"][0]["content"] for line in open(a.eval_prompts)}
    rows = [json.loads(line) for line in open(a.pool)]
    keep = [r for r in rows if r["conversations"][0]["role"] == "user" and r["conversations"][0]["content"] not in ev]
    print(f"rows {len(rows)}, after removing evaluation prompts {len(keep)}")
    pick = random.Random(a.seed).sample(keep, a.n)
    with open(a.out, "w") as f:
        for r in pick:
            f.write(json.dumps({"id": r["id"], "domain": "train", "conversations": r["conversations"][:2]},
                               ensure_ascii=False) + "\n")
    print("wrote", a.out, len(pick))


if __name__ == "__main__":
    main()
