#!/usr/bin/env python3
"""Held-out sets of the online-learning experiment: JSONL rows with id, domain, prompt_ids, output_ids.

other.jsonl   the evaluation prompt file of arbora/docs/details.md (thinking on, up to 128 tokens): prompts from --eval, outputs from a
              serving run of the Qwen3-8B drafter on that file (--trace: the directory with requests.jsonl of
              arbora/serving/clients/record_chat_serving.py; the target's greedy output).
swe500.jsonl  SWE-bench Verified (500 agent turns, thinking off, up to 512 tokens): prompt ids from build_stream.py, outputs from
              the target alone (--swe-answers, written by gen_test_answers.py).

usage: make_eval_sets.py --out <dir> --target <Qwen3-8B dir> --eval <prompt jsonl> --trace <run>/pass1
       [--swe-prompts <swe500.jsonl> --swe-answers <answers.jsonl>]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--trace", required=True)
ap.add_argument("--swe-prompts")
ap.add_argument("--swe-answers")
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.target)
os.makedirs(a.out, exist_ok=True)

req = {r["prompt_id"]: r for r in map(json.loads, open(os.path.join(a.trace, "requests.jsonl")))}
with open(os.path.join(a.out, "other.jsonl"), "w") as f:
    for row in map(json.loads, open(a.eval)):
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
        p = list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True))
        ch = req[row["id"]]["response"]["choices"][0]
        o = tok.encode(ch["message"]["content"], add_special_tokens=False)
        if ch["finish_reason"] == "stop":
            o.append(int(ch["matched_stop"]))
        f.write(json.dumps({"id": row["id"], "domain": row["domain"], "prompt_ids": p, "output_ids": o}) + "\n")
if a.swe_prompts and a.swe_answers:
    ans = {r["i"]: r for r in map(json.loads, open(a.swe_answers))}
    with open(os.path.join(a.out, "swe500.jsonl"), "w") as f:
        for r in map(json.loads, open(a.swe_prompts)):
            f.write(json.dumps({"id": r["id"], "domain": "swe", "prompt_ids": r["prompt_ids"],
                                "output_ids": ans[r["i"]]["output_ids"]}) + "\n")
print("written", os.listdir(a.out))
