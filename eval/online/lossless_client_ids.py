#!/usr/bin/env python3
"""eval/serving/clients/lossless_client.py for prompts given as token ids (the SWE sets: thinking off): one request at a
time, temperature 0; with --logprobs the target-only server also returns the top 2 log-probs at every output position.
Writes set, id, output_ids, text[, top2] per prompt, the format lossless_compare.py reads.

usage: lossless_client_ids.py URL OUT.jsonl [--logprobs] PROMPTS.jsonl:MAX_TOKENS[:N_FIRST] [...]
"""
import argparse
import json
import urllib.request


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("sets", nargs="+", help="PROMPTS.jsonl:MAX_TOKENS[:N_FIRST]")
    ap.add_argument("--logprobs", action="store_true")
    a = ap.parse_args()
    with open(a.out, "w") as out:
        for spec in a.sets:
            path, max_tokens, *n = spec.split(":")
            name = path.rsplit("/", 1)[-1].replace(".jsonl", "")
            rows = [json.loads(line) for line in open(path)][: int(n[0]) if n else None]
            for row in rows:
                payload = {"input_ids": row["prompt_ids"], "sampling_params": {"temperature": 0.0,
                                                                               "max_new_tokens": int(max_tokens)}}
                if a.logprobs:
                    payload.update({"return_logprob": True, "top_logprobs_num": 2, "logprob_start_len": -1})
                r = post(a.url + "/generate", payload)
                rec = {"set": name, "id": row["id"], "text": r["text"], "output_ids": r.get("output_ids")}
                mi = r.get("meta_info", {})
                if a.logprobs:
                    rec["top2"] = [[[t[0], t[1]] for t in pos[:2]] for pos in mi.get("output_top_logprobs", [])]
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
