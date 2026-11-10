#!/usr/bin/env python3
"""Generate the Qwen3-8B answers of the SWE training prompts (thinking off, greedy, max_tokens 512) on local SGLang
servers, then write the training JSONL: conversations = context + generated assistant turn.

A prompt goes to server hash(traj_id) % N so the four turns of one trajectory share that server's prefix cache.
answers.jsonl is appended as requests finish; a rerun skips ids already answered.

usage: gen_swe_answers.py --prompts P --answers A --train T --ports 31000,31001,... --model <Qwen3-8B dir>
"""

import argparse, json, sys, threading, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path



def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--ports", required=True, help="comma-separated local server ports")
    ap.add_argument("--model", required=True, help="model path the servers were started with")
    ap.add_argument("--per-server", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-prompt-tokens", type=int, default=2560,
                    help="rows whose system + task alone exceed the context budget are left out")
    a = ap.parse_args()
    import requests

    ports = [int(p) for p in a.ports.split(",")]
    rows = [json.loads(l) for l in a.prompts.open()]
    n_all = len(rows)
    rows = [r for r in rows if r["prompt_tokens"] <= a.max_prompt_tokens]
    print(f"left out {n_all - len(rows)} rows over {a.max_prompt_tokens} prompt tokens", flush=True)
    done = set()
    if a.answers.exists():
        done = {json.loads(l)["id"] for l in a.answers.open() if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"prompts {len(rows)} answered {len(done)} todo {len(todo)}", flush=True)
    lock, counter = threading.Lock(), [0]
    clients = [requests.Session() for _ in ports]
    out = a.answers.open("a")

    def one(r):
        s = zlib.crc32(r["traj_id"].encode()) % len(ports)
        payload = {"model": a.model, "messages": r["conversations"], "max_tokens": a.max_tokens, "temperature": 0.0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(3):
            try:
                resp = clients[s].post(f"http://127.0.0.1:{ports[s]}/v1/chat/completions", json=payload, timeout=900)
                resp.raise_for_status()
                body = resp.json()
                break
            except Exception as e:  # retried; the row is written only on success
                err = e
        else:
            print(f"failed {r['id']}: {err}", flush=True)
            return
        choice, usage = body["choices"][0], body.get("usage", {})
        rec = {"id": r["id"], "content": choice["message"]["content"], "finish_reason": choice.get("finish_reason"),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "expected_prompt_tokens": r["prompt_tokens"]}
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counter[0] += 1
            if counter[0] % 2000 == 0:
                out.flush()
                print(f"answered {counter[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=a.per_server * len(ports)) as ex:
        list(ex.map(one, todo))
    out.close()

    answers = {}
    for l in a.answers.open():
        if l.strip():
            rec = json.loads(l)
            answers[rec["id"]] = rec
    missing = [r["id"] for r in rows if r["id"] not in answers]
    if missing:
        sys.exit(f"{len(missing)} prompts without an answer, e.g. {missing[:3]}")
    stats = {"prompt_rows": n_all, "over_budget_left_out": n_all - len(rows), "rows": 0, "length_finish": 0, "empty": 0, "prompt_token_mismatch": 0, "completion_tokens": []}
    with a.train.open("w") as f:
        for r in rows:
            rec = answers[r["id"]]
            if not rec["content"]:
                stats["empty"] += 1
                continue
            stats["rows"] += 1
            stats["length_finish"] += rec["finish_reason"] == "length"
            stats["prompt_token_mismatch"] += rec["prompt_tokens"] != rec["expected_prompt_tokens"]
            stats["completion_tokens"].append(rec["completion_tokens"] or 0)
            f.write(json.dumps({"id": r["id"], "domain": "code",
                                "conversations": r["conversations"] + [{"role": "assistant", "content": rec["content"]}]},
                               ensure_ascii=False) + "\n")
    ct = sorted(stats.pop("completion_tokens"))
    stats["completion_tokens_p50_p90_max"] = [ct[len(ct) // 2], ct[int(0.9 * len(ct))], ct[-1]]
    a.train.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
