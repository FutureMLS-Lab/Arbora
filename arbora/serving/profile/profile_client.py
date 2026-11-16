#!/usr/bin/env python3
"""Drive a running server through one torch-profiler window per setting (SGLang /start_profile).

Requests are prompts of the evaluation prompt file (EVAL) via /v1/chat/completions, greedy, thinking on, 128 tokens; 4 warm-up requests first.
  --mode sequential   Qwen3-8B: profile STEPS decode steps (default 200, GPU activity only) while the next prompts are
                      sent (one request at a time, or --concurrency C in flight)
  --mode streams      Qwen3.8-27B: for each level C, C client threads send requests back to back so the decode batch
                      stays at C; after 20 s a window of STEPS steps (default 30, CPU and GPU) is recorded in OUT/c<C>/

usage: profile_client.py URL EVAL OUT --mode sequential|streams [--levels "1 4 ..."] [--concurrency C] [--steps S]
"""
import argparse
import glob
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("eval")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("sequential", "streams"), required=True)
    ap.add_argument("--levels", default="1")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--steps", type=int)
    a = ap.parse_args()

    import requests

    rows = [[{"role": m["role"], "content": m["content"]} for m in json.loads(l)["conversations"][:-1]] for l in open(a.eval)]

    def ask(m):
        return requests.post(a.url + "/v1/chat/completions",
                             json={"model": "default", "messages": m, "max_tokens": 128, "temperature": 0, "stream": False,
                                   "chat_template_kwargs": {"enable_thinking": True}}, timeout=900).json()

    def wait_trace(d, tries):
        for _ in range(tries):
            if glob.glob(d + "/*.trace.json.gz"):
                return
            time.sleep(2)

    for m in rows[:4]:
        ask(m)
    if a.mode == "sequential":
        c = a.concurrency
        rest = rows[4:4 + 10 * c + 30]
        requests.post(a.url + "/start_profile", json={"output_dir": a.out, "num_steps": a.steps or 200,
                                                      "activities": ["GPU"]}, timeout=60)
        if c == 1:
            for m in rest:
                ask(m)
        else:
            with ThreadPoolExecutor(c) as ex:
                list(ex.map(ask, rest))
        wait_trace(a.out, 60)
        return

    nxt = [4]
    lock = threading.Lock()

    def stream(stop):
        while not stop.is_set():
            with lock:
                m = rows[nxt[0] % len(rows)]
                nxt[0] += 1
            ask(m)

    for c in (int(x) for x in a.levels.split()):
        d = f"{a.out}/c{c}"
        stop = threading.Event()
        th = [threading.Thread(target=stream, args=(stop,), daemon=True) for _ in range(c)]
        for t in th:
            t.start()
        time.sleep(20)  # let the batch fill to c
        requests.post(a.url + "/start_profile", json={"output_dir": d, "num_steps": a.steps or 30,
                                                      "activities": ["CPU", "GPU"]}, timeout=60)
        wait_trace(d, 300)
        stop.set()
        for t in th:
            t.join()
        time.sleep(10)  # trace files finish writing
        print(c, sorted(glob.glob(d + "/*.trace.json.gz")), flush=True)


if __name__ == "__main__":
    main()
