#!/usr/bin/env python3
"""Send prompts one at a time to a running SGLang server (arbora/serving/serve.sh) and print the acceptance length
(AL = generated tokens / verify steps, pooled over the requests) and the throughput (generated tokens / wall time of the
requests), greedy, thinking on; optionally write each request's output ids.

usage: check_al.py <prompt file .jsonl> --tokenizer <target dir> [--port 31000] [--n 500] [--max-new-tokens 128]
       [--warmup 5] [--passes 1] [--out results.jsonl]
The prompt file has one row per prompt with conversations = [{"role": "user", "content": ...}, ...]; the first user
turn is sent with the target's chat template. --warmup prompts run first and are not counted. Each pass sends every
prompt once; the last line reports every pass. Compare the output ids of two rows (e.g. arbora against target) to check
that decoding is lossless.
"""
import argparse
import json
import time

import requests
from transformers import AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("prompts")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--port", type=int, default=31000)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--max-new-tokens", type=int, default=128)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--passes", type=int, default=1)
ap.add_argument("--out")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
rows = [json.loads(line) for line in open(a.prompts)][: a.n]


def prompt_ids(row):
    user = next(m["content"] for m in row["conversations"] if m["role"] == "user")
    ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                  enable_thinking=True, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)   # newer transformers return a BatchEncoding


def generate(ids):
    r = requests.post(f"http://127.0.0.1:{a.port}/generate", timeout=600, json={
        "input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": a.max_new_tokens}}).json()
    meta = r["meta_info"]
    return r, int(meta["completion_tokens"]), int(meta.get("spec_verify_ct") or 0)


inputs = [prompt_ids(row) for row in rows]
for ids in inputs[: a.warmup]:
    generate(ids)
out = open(a.out, "w") if a.out else None
results = []
for p in range(a.passes):
    tokens = steps = 0
    wall = 0.0
    for row, ids in zip(rows, inputs):
        t0 = time.perf_counter()
        r, n, v = generate(ids)
        wall += time.perf_counter() - t0
        tokens += n
        steps += v
        if out and p == 0:
            out.write(json.dumps({"id": row.get("id"), "output_ids": r.get("output_ids"), "completion_tokens": n,
                                  "spec_verify_ct": v}) + "\n")
    al = tokens / steps if steps else float("nan")
    results.append((al, tokens / wall))
    print(f"pass {p + 1}: AL {al:.3f}, {tokens / wall:.1f} tok/s, {tokens} tokens, {len(rows)} prompts", flush=True)
print("passes (AL, tok/s):", ", ".join(f"({al:.3f}, {ts:.1f})" for al, ts in results))
