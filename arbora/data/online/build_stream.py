#!/usr/bin/env python3
"""The SWE request stream and the SWE-500 test prompts of the online-learning experiment.

Stream: the agent turns of the SWE training file (arbora/data/swe/build_swe_train_prompts.py, generate_swe_answers.sh: public SWE-smith trajectories, contexts cut to 2,560 tokens,
the last message is Qwen3-8B's greedy answer from the target alone, thinking off, at most 512 tokens), in one random order. Each
line: i (position in the stream), id, prompt_ids (Qwen3 chat template with add_generation_prompt and enable_thinking=False: the
prefix the server sees), ref_text (the target-alone answer: the lossless comparison and the trainer's input when the stream is
replayed without the server), ref_ids (its tokens; the stop token <|im_end|> is appended when the answer is shorter than 512
tokens, as the served output ids end with it).
SWE-500 (swe500.jsonl of arbora/data/swe/build_swe500.py): i, id, prompt_ids; the target's answers are generated separately
(gen_test_answers.py).

--seed fixes which requests come first and their order. The paper's 20,000-request stream is the first 20,000 lines at the
default value, so another seed gives a different sample of the same pool, not the paper's stream.

usage: build_stream.py --src <swe dir with train.jsonl and swe500.jsonl> --target <Qwen3-8B dir> --out <dir> [--seed N] [--workers 64]
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261102)
ap.add_argument("--workers", type=int, default=64)
a = ap.parse_args()
IM_END = 151645
TOK = None


def init():
    global TOK
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(a.target)


def encode(args):
    i, row, with_ref = args
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
    p = list(TOK.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True))
    out = {"i": i, "id": row["id"], "prompt_ids": p}
    if with_ref:
        text = row["conversations"][-1]["content"]
        ids = TOK.encode(text, add_special_tokens=False)
        if len(ids) < 512:
            ids.append(IM_END)
        out.update(ref_text=text, ref_ids=ids)
    return out


os.makedirs(a.out, exist_ok=True)
rows = [json.loads(line) for line in open(os.path.join(a.src, "train.jsonl"))]
random.Random(a.seed).shuffle(rows)
with Pool(a.workers, initializer=init) as pool:
    with open(os.path.join(a.out, "stream.jsonl"), "w") as f:
        for r in pool.imap(encode, [(i, row, True) for i, row in enumerate(rows)], chunksize=64):
            f.write(json.dumps(r) + "\n")
    test = [json.loads(line) for line in open(os.path.join(a.src, "swe500.jsonl"))]
    with open(os.path.join(a.out, "swe500.jsonl"), "w") as f:
        for r in pool.imap(encode, [(i, row, False) for i, row in enumerate(test)], chunksize=16):
            f.write(json.dumps(r) + "\n")
print(f"stream {len(rows)} requests, swe500 {len(test)} prompts -> {a.out}")
