#!/usr/bin/env python3
"""Serve the request stream in order: one request at a time (--conc 1) or --conc in flight, each
sent to the server as its exact prompt ids (/generate, temperature 0, at most 512 new tokens, default stop tokens).
For every completed request one line is appended to --served (the trainer's input, online_trainer.py reads output_ids):
i, prompt_ids, output_ids, completion_tokens, the server's speculative-decoding counters from meta_info, start / end
wall times, and same_as_target (the served text equals the target-alone greedy answer of the stream, ref_text).
--warmup requests from the end of the stream are sent first and not recorded. At the end <served>.done is written
(the trainer stops when it has used everything).
usage: stream_driver.py --stream <stream.jsonl> --served <jsonl> --port P [--limit N] [--conc 1]
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--stream", required=True)
ap.add_argument("--served", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--start", type=int, default=0, help="resume: skip requests with i < start")
ap.add_argument("--conc", type=int, default=1)
ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--warmup", type=int, default=10)
a = ap.parse_args()
URL = f"http://127.0.0.1:{a.port}/generate"
lock = threading.Lock()
session = threading.local()


def post(r):
    s = getattr(session, "s", None) or requests.Session()
    session.s = s
    body = {"input_ids": r["prompt_ids"], "sampling_params": {"temperature": 0.0, "max_new_tokens": a.max_new}}
    t0 = time.time()
    out = s.post(URL, json=body, timeout=1800).json()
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
for line in tail:                                              # warm-up (not recorded, not trained on)
    post(json.loads(line))
print(f"[{time.strftime('%H:%M:%S')}] warm-up done ({len(tail)} requests)", flush=True)

out_f = open(a.served, "a")
n_done = 0


def one(r):
    global n_done
    out, t0, t1 = post(r)
    meta = out.get("meta_info", {})
    ids = out.get("output_ids")
    rec = {"i": r["i"], "prompt_ids": r["prompt_ids"], "output_ids": ids, "t0": round(t0, 4), "t1": round(t1, 4),
           "completion_tokens": meta.get("completion_tokens"), "finish_reason": meta.get("finish_reason"),
           "spec": {k: v for k, v in meta.items() if k.startswith("spec_")}, "weight_version": meta.get("weight_version"),
           "same_as_target": out.get("text") == r.get("ref_text")}
    with lock:
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        n_done += 1
        if n_done % 500 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {n_done} requests (last i {r['i']})", flush=True)


if a.conc == 1:
    for r in rows():
        one(r)
else:
    with ThreadPoolExecutor(a.conc) as ex:
        list(ex.map(one, rows()))
out_f.close()
open(a.served + ".done", "w").close()
print(f"[{time.strftime('%H:%M:%S')}] stream done: {n_done} requests", flush=True)
