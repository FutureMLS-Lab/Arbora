#!/usr/bin/env python3
"""A target's own greedy answers to a prompt file, written as trainer rows (GLM-5.3-Flash, MiniMax-M3.1-Flash).

Prompts: the first user turn of every row, in one fixed shuffled order (seed 42), so every prefix of the output is a uniform
sample of the file. Each prompt is rendered with the chat template (add_generation_prompt, enable_thinking=True), tokenized
the way SGLang tokenizes a text prompt (special tokens on), and sent as input_ids to SGLang /generate, greedy, at most
--max-new-tokens new tokens.
Row = {"id", "input_ids": prompt ids + output ids, "loss_mask": 0 on the prompt, 1 on the output}, cut at --seq-length: the
tokens the target produced, nothing re-rendered or added. Per row, <out>.meta.jsonl keeps the prompt and output lengths, the
finish reason and whether the last output token is EOS. Requests go round-robin to --urls. Resumable: ids already in --out
are skipped; at most --limit rows in total.

usage: gen_traj.py --pool <prompts.jsonl> --target <dir> --out <traj.jsonl> --urls <url>[,<url>...] [--limit N]
       [--concurrency 128] [--max-new-tokens 4096] [--seq-length 8192]
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, help="prompt file (arbora/docs/details.md)")
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--urls", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--seq-length", type=int, default=8192)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    urls = a.urls.split(",")
    tok = AutoTokenizer.from_pretrained(a.target, trust_remote_code=True)
    gc = json.load(open(f"{a.target}/generation_config.json"))["eos_token_id"]
    eos = set(gc if isinstance(gc, list) else [gc])

    prompts = []
    for line in open(a.pool):
        row = json.loads(line)
        user = next(m["content"] for m in row["conversations"] if m["role"] == "user")
        prompts.append((row["id"], user))
    random.Random(42).shuffle(prompts)
    if a.limit:
        prompts = prompts[: a.limit]
    done = set()
    try:
        for line in open(a.out):
            done.add(json.loads(line)["id"])
    except FileNotFoundError:
        pass
    todo = [p for p in prompts if p[0] not in done]
    print(f"pool {len(prompts)} rows, already done {len(done)}, to generate {len(todo)}; servers {urls}", flush=True)

    lock = threading.Lock()
    stats = {"done": 0, "failed": 0, "out_tokens": 0, "length": 0}
    out_f, meta_f = open(a.out, "a"), open(a.out + ".meta.jsonl", "a")
    t0 = time.time()

    def one(k_item):
        k, (rid, user) = k_item
        text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        p_ids = tok(text)["input_ids"]
        payload = {"input_ids": p_ids, "sampling_params": {"temperature": 0.0, "max_new_tokens": a.max_new_tokens}}
        for attempt in range(3):
            try:
                r = post(urls[k % len(urls)] + "/generate", payload)
                break
            except Exception as e:  # a server restart or timeout: retry, then count the row as failed
                if attempt == 2:
                    with lock:
                        stats["failed"] += 1
                    print(f"FAILED {rid}: {str(e)[:200]}", file=sys.stderr, flush=True)
                    return
                time.sleep(5)
        o_ids = r["output_ids"]
        ids = (p_ids + o_ids)[: a.seq_length]
        n_p = min(len(p_ids), len(ids))
        fin = (r.get("meta_info") or {}).get("finish_reason") or {}
        meta = {"id": rid, "prompt_tokens": len(p_ids), "output_tokens": len(o_ids), "kept_tokens": len(ids),
                "finish": fin.get("type"), "ends_with_eos": bool(o_ids) and o_ids[-1] in eos}
        with lock:
            out_f.write(json.dumps({"id": rid, "input_ids": ids, "loss_mask": [0] * n_p + [1] * (len(ids) - n_p)}) + "\n")
            meta_f.write(json.dumps(meta) + "\n")
            out_f.flush()
            meta_f.flush()
            stats["done"] += 1
            stats["out_tokens"] += len(o_ids)
            stats["length"] += meta["finish"] == "length"
            if stats["done"] % 500 == 0:
                el = time.time() - t0
                print(f"[{el / 60:.0f} min] {stats['done']}/{len(todo)} rows, failed {stats['failed']}, "
                      f"{stats['out_tokens'] / el:.0f} output tok/s, mean output {stats['out_tokens'] / stats['done']:.0f}, "
                      f"capped {stats['length'] / stats['done']:.1%}, "
                      f"eta {(len(todo) - stats['done']) * el / stats['done'] / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        list(ex.map(one, enumerate(todo)))
    out_f.close()
    meta_f.close()
    el = time.time() - t0
    print(f"finished: {stats['done']} rows, failed {stats['failed']}, {stats['out_tokens']} output tokens "
          f"in {el / 60:.0f} min", flush=True)
    sys.exit(1 if stats["failed"] else 0)


if __name__ == "__main__":
    main()
