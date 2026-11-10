#!/usr/bin/env python3
"""The target's own greedy answers to a prompt-id file (SWE-500), from a running target-only SGLang server: /generate with the
exact prompt ids, temperature 0, at most --max-new tokens, default stop tokens. Writes i, output_ids (the answer's tokens, ending
with the matched stop token when the answer stopped), text, finish_reason.

usage: gen_test_answers.py --prompts <jsonl with i, prompt_ids> --out <jsonl> --port P --target <Qwen3-8B dir> [--conc 16]
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--conc", type=int, default=16)
ap.add_argument("--target", required=True)
a = ap.parse_args()
import requests  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.target)
rows = [json.loads(line) for line in open(a.prompts)]


def one(r):
    body = {"input_ids": r["prompt_ids"], "sampling_params": {"temperature": 0.0, "max_new_tokens": a.max_new}}
    out = requests.post(f"http://127.0.0.1:{a.port}/generate", json=body, timeout=900).json()
    fr = out["meta_info"]["finish_reason"]
    ids = out.get("output_ids")
    if ids is None:
        ids = tok.encode(out["text"], add_special_tokens=False)
        if fr.get("type") == "stop" and isinstance(fr.get("matched"), int):
            ids.append(int(fr["matched"]))
    return {"i": r["i"], "output_ids": ids, "text": out["text"], "finish_reason": fr,
            "completion_tokens": out["meta_info"].get("completion_tokens")}


with ThreadPoolExecutor(a.conc) as ex, open(a.out, "w") as f:
    for res in ex.map(one, rows):
        f.write(json.dumps(res) + "\n")
print("done", len(rows))
