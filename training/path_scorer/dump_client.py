#!/usr/bin/env python3
"""Client of the dump servers (hook/lattice_dump.py, hook/batched_dump.py): sends every row of a prompt file to the server as
/generate with the rendered chat template as text (first user turn, thinking on; the target's tokenizer with
trust_remote_code), as the measuring clients send it, greedy (temperature 0, top_p 1), --max-new tokens, request id
<prefix><row id>, at most --conc requests at a time. Rows whose <done-dir>/<sanitised rid>.npz already exists are
skipped, so a rerun resumes. At the end one short request makes the server write the last finished request.
Appends {"prompt_id", "domain"} of every row (and "completion_tokens" of every row sent) to --trace (default
<done-dir>/trace.jsonl); the offline evaluation reads prompt ids and domains from it.

Rows: {"id", "conversations": [{"role", "content"}, ...]}. The hooks name each file after the request id with every
character outside [A-Za-z0-9_.-] replaced by "_"; prefixes "eval_" and "train_" are what the trainers read
(hook/batched_dump.py stores "train_" requests with int8 hidden states).
"""
import argparse
import re


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="server URL, e.g. http://127.0.0.1:31000")
    ap.add_argument("--tokenizer", required=True, help="target model dir or HF id")
    ap.add_argument("--rows", required=True, help="prompt file (JSONL: id, domain, conversations)")
    ap.add_argument("--done-dir", required=True, help="directory where finished request files end up")
    ap.add_argument("--prefix", required=True, help="request id prefix (eval_ or train_)")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--trace", help="trace JSONL to append to (default <done-dir>/trace.jsonl)")
    return ap.parse_args()


def main():
    a = parse_args()
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor

    import requests
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    rows = [json.loads(line) for line in open(a.rows)]
    todo = []
    for r in rows:
        rid = a.prefix + r["id"]
        if not os.path.exists(os.path.join(a.done_dir, re.sub(r"[^A-Za-z0-9_.-]", "_", rid) + ".npz")):
            user = [c for c in r["conversations"] if c["role"] == "user"][0]["content"]
            text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                           enable_thinking=True, tokenize=False)
            todo.append((rid, text))
    print(f"{len(rows)} rows, {len(todo)} to send", flush=True)

    def send(item):
        rid, text = item
        r = requests.post(a.url + "/generate", json={"text": text, "rid": rid,
                                                     "sampling_params": {"temperature": 0.0, "top_p": 1.0,
                                                                         "max_new_tokens": a.max_new}},
                          timeout=3600)
        if r.status_code != 200:
            raise RuntimeError(f"{rid}: HTTP {r.status_code} {r.text[:500]}")
        return r.json()["meta_info"]["completion_tokens"]

    os.makedirs(a.done_dir, exist_ok=True)
    trace = open(a.trace or os.path.join(a.done_dir, "trace.jsonl"), "a")
    sent = {rid for rid, _ in todo}
    for r in rows:
        if a.prefix + r["id"] not in sent:
            trace.write(json.dumps({"prompt_id": r["id"], "domain": r.get("domain")}) + "\n")
    trace.flush()
    by_rid = {a.prefix + r["id"]: r for r in rows}
    done = 0
    with ThreadPoolExecutor(a.conc) as ex:
        for (rid, _), n in zip(todo, ex.map(send, todo)):
            r = by_rid[rid]
            trace.write(json.dumps({"prompt_id": r["id"], "domain": r.get("domain"), "completion_tokens": n}) + "\n")
            trace.flush()
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(todo)} done", flush=True)
    trace.close()
    requests.post(a.url + "/generate", json={"text": "ready", "rid": "flush-" + a.prefix,
                                             "sampling_params": {"temperature": 0.0, "max_new_tokens": 2}}, timeout=600)
    print("all sent", flush=True)


if __name__ == "__main__":
    main()
