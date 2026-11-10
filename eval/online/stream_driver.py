#!/usr/bin/env python3
"""Serve the request stream in order: one request at a time (--conc 1) or --conc in flight, each sent to the server as its
exact prompt ids (/generate, temperature 0, at most 512 new tokens, default stop tokens).

For every finished request one line is appended to --served (the trainer's input, it reads output_ids): i, prompt_ids,
output_ids, completion_tokens, the server's speculative-decoding counters from meta_info, start / end wall times, the
weight version, and same_as_target (the served text equals the target's archived answer in the stream, ref_text).
--warmup requests from the end of the stream are sent first and not recorded. At the end <served>.done is written (the
trainer stops when it has used everything).

The stream file is built by data/online/; each row holds i, id, prompt_ids and ref_text.

usage: stream_driver.py --stream STREAM.jsonl --served SERVED.jsonl --port P [--limit N] [--start I] [--conc 1]
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--served", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="resume: skip requests with i < start")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()

    import requests

    url = f"http://127.0.0.1:{a.port}/generate"
    lock = threading.Lock()
    local = threading.local()

    def post(r):
        s = getattr(local, "s", None) or requests.Session()
        local.s = s
        body = {"input_ids": r["prompt_ids"], "sampling_params": {"temperature": 0.0, "max_new_tokens": a.max_new}}
        t0 = time.time()
        out = s.post(url, json=body, timeout=1800).json()
        return out, t0, time.time()

    def rows():
        with open(a.stream) as f:
            for line in f:
                r = json.loads(line)
                if r["i"] < a.start:
                    continue
                if a.limit and r["i"] >= a.limit:
                    return
                yield r

    tail = []
    with open(a.stream) as f:
        for line in f:
            tail.append(line)
            if len(tail) > a.warmup:
                tail.pop(0)
    for line in tail:   # warm-up: not recorded, not trained on
        post(json.loads(line))
    print(f"[{time.strftime('%H:%M:%S')}] warm-up done ({len(tail)} requests)", flush=True)

    out_f = open(a.served, "a")
    done = [0]

    def one(r):
        out, t0, t1 = post(r)
        meta = out.get("meta_info", {})
        rec = {"i": r["i"], "prompt_ids": r["prompt_ids"], "output_ids": out.get("output_ids"), "t0": round(t0, 4),
               "t1": round(t1, 4), "completion_tokens": meta.get("completion_tokens"),
               "finish_reason": meta.get("finish_reason"),
               "spec": {k: v for k, v in meta.items() if k.startswith("spec_")},
               "weight_version": meta.get("weight_version"), "same_as_target": out.get("text") == r.get("ref_text")}
        with lock:
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {done[0]} requests (last i {r['i']})", flush=True)

    if a.conc == 1:
        for r in rows():
            one(r)
    else:
        with ThreadPoolExecutor(a.conc) as ex:
            list(ex.map(one, rows()))
    out_f.close()
    open(a.served + ".done", "w").close()
    print(f"[{time.strftime('%H:%M:%S')}] stream done: {done[0]} requests", flush=True)


if __name__ == "__main__":
    main()
