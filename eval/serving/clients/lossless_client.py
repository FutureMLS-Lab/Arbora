#!/usr/bin/env python3
"""Greedy generations for the lossless check.

Every prompt of the given eval files is rendered with the target's chat template (thinking on) and sent to /generate
with temperature 0. With --logprobs the server also returns the target's top-2 log-probs at every output position
(use it on a target-only server; this is the reference of the check). Writes one JSON line per prompt:
set, id, text, output_ids and, with --logprobs, top2 = [[logprob, token id], [logprob, token id]] per position.

usage: lossless_client.py URL TARGET OUT.jsonl [--logprobs] EVAL.jsonl:MAX_TOKENS [EVAL.jsonl:MAX_TOKENS ...]
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("target", help="target model (HF id or directory), for the chat template")
    ap.add_argument("out")
    ap.add_argument("evals", nargs="+", help="EVAL.jsonl:MAX_TOKENS")
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1, help="requests in flight (output order stays the prompt order)")
    ap.add_argument("--waves", type=int, default=1, help="with --concurrency > 1: send the prompts in this many waves")
    ap.add_argument("--pause", type=float, default=8.0, help="seconds between waves")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.target, trust_remote_code=True)
    items = []
    for spec in a.evals:
        path, max_tokens = spec.rsplit(":", 1)
        name = path.rsplit("/", 1)[-1].replace(".jsonl", "")
        for line in open(path):
            items.append((name, json.loads(line), int(max_tokens)))

    def one(item):
        name, row, max_tokens = item
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        payload = {"text": text, "sampling_params": {"temperature": 0.0, "max_new_tokens": max_tokens}}
        if a.logprobs:
            payload.update({"return_logprob": True, "top_logprobs_num": 2, "logprob_start_len": -1})
        r = post(a.url + "/generate", payload)
        rec = {"set": name, "id": row["id"], "text": r["text"], "output_ids": r.get("output_ids")}
        mi = r.get("meta_info", {})
        if rec["output_ids"] is None and mi.get("output_token_logprobs"):
            rec["output_ids"] = [t[1] for t in mi["output_token_logprobs"]]
        if a.logprobs:
            rec["top2"] = [[[t[0], t[1]] for t in pos[:2]] for pos in mi.get("output_top_logprobs", [])]
        return rec

    if a.concurrency <= 1:
        with open(a.out, "w") as out:
            for item in items:
                out.write(json.dumps(one(item)) + "\n")
                out.flush()
        return
    waves = max(1, a.waves)
    # interleave long and short prompts so requests finish at different times within every wave
    order = sorted(range(len(items)), key=lambda i: (i % waves, i))
    recs = [None] * len(items)
    per = (len(items) + waves - 1) // waves
    for w in range(waves):
        part = order[w * per:(w + 1) * per]
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            for i, rec in zip(part, ex.map(lambda i: one(items[i]), part)):
                recs[i] = rec
        print(f"wave {w + 1}/{waves}: {len(part)} requests, {a.concurrency} at a time", flush=True)
        if w + 1 < waves:
            time.sleep(a.pause)
    with open(a.out, "w") as out:
        for rec in recs:
            out.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
