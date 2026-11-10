#!/usr/bin/env python3
"""Regenerate the assistant turn of every prompt with the target model (greedy, thinking on).

Sends each row's first user turn to a running vLLM OpenAI-compatible server and stores the target's answer:

    gen_self_distill.py --in prompts.jsonl --out responses.jsonl --model <served model name> --port 8200 \
        --concurrency 256 --max-tokens 4096

Input rows: {"id", "conversations": [{"role": "user", "content": ...}, ...], ...}; other keys (e.g. "domain") are
copied. Output rows keep those keys and carry "conversations" = [user, assistant], where the assistant content is
"<think>\\n" + the generated text (the chat template's generation prompt already ends inside the think block),
plus "source", "gen_tokens" and "finish_reason". Resumable: ids already present in --out are skipped.
--shard/--num-shards select rows by index modulo num-shards, so several servers can split one prompt file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time


async def one(client, sem, base, model, row, max_tokens, out_f, stats, source, prepend_think=True):
    import aiohttp

    user = next((m for m in row["conversations"] if m.get("role") == "user"), None)
    if user is None:
        stats["skipped"] += 1
        return
    # skip_special_tokens=False keeps <think> ... </think> verbatim in the content
    body = {"model": model, "messages": [{"role": "user", "content": user["content"]}],
            "max_tokens": max_tokens, "temperature": 0, "skip_special_tokens": False}
    async with sem:
        for attempt in range(3):
            try:
                async with client.post(base + "/v1/chat/completions", json=body,
                                        timeout=aiohttp.ClientTimeout(total=1800)) as r:
                    j = await r.json()
                    if r.status != 200:
                        raise RuntimeError(str(j)[:200])
                    msg = j["choices"][0]["message"]
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    content = msg.get("content") or ""
                    if reasoning and "<think>" not in content:
                        text = f"<think>\n{reasoning}\n</think>\n\n" + content
                    elif prepend_think and not content.lstrip().startswith("<think>"):
                        # the generation prompt ends with "<think>\n": the model's text starts inside the think block
                        text = "<think>\n" + content
                    else:
                        text = content
                    usage = j.get("usage", {})
                    out = {k: v for k, v in row.items() if k != "conversations"}
                    out.update({"source": source,
                                "conversations": [{"role": "user", "content": user["content"]},
                                                  {"role": "assistant", "content": text}],
                                "gen_tokens": usage.get("completion_tokens"),
                                "finish_reason": j["choices"][0].get("finish_reason")})
                    out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
                    out_f.flush()
                    stats["done"] += 1
                    stats["tokens"] += usage.get("completion_tokens") or 0
                    return
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    stats["failed"] += 1
                    sys.stderr.write(f"FAILED {row['id']}: {str(e)[:120]}\n")
                await asyncio.sleep(2)


async def run(a):
    import aiohttp

    done_ids = set()
    try:
        for line in open(a.out):
            done_ids.add(json.loads(line)["id"])
    except FileNotFoundError:
        pass
    rows = [json.loads(line) for line in open(a.inp)]
    if a.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    if a.limit:
        rows = rows[: a.limit]
    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"rows {len(rows)} already {len(done_ids)} todo {len(todo)}", flush=True)
    stats = {"done": 0, "failed": 0, "skipped": 0, "tokens": 0}
    sem = asyncio.Semaphore(a.concurrency)
    base = f"http://{a.host}:{a.port}"
    t0 = time.time()
    with open(a.out, "a") as out_f:
        # no connection cap: the default aiohttp limit (100) would starve a data-parallel server
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, limit_per_host=0)) as client:
            tasks = [one(client, sem, base, a.model, r, a.max_tokens, out_f, stats, a.source, not a.no_prepend_think)
                     for r in todo]

            async def reporter():
                while True:
                    await asyncio.sleep(60)
                    el = time.time() - t0
                    print(f"[{el / 60:.0f} min] done {stats['done']} failed {stats['failed']} | "
                          f"{stats['tokens'] / max(el, 1):.0f} tok/s | "
                          f"eta {(len(todo) - stats['done']) * el / max(stats['done'], 1) / 60:.0f} min", flush=True)

            rep = asyncio.create_task(reporter())
            await asyncio.gather(*tasks)
            rep.cancel()
    print(f"finished: done {stats['done']} failed {stats['failed']} skipped {stats['skipped']} "
          f"tokens {stats['tokens']} in {(time.time() - t0) / 60:.0f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="prompt JSONL")
    ap.add_argument("--out", required=True, help="output JSONL (appended; existing ids are skipped)")
    ap.add_argument("--model", required=True, help="model name as served by vLLM (--served-model-name)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--source", default="self-distill-qwen3.8-27b", help="value of the 'source' field of output rows")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (0: all)")
    ap.add_argument("--no-prepend-think", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.shard < max(a.num_shards, 1):
        ap.error("--shard must be in [0, --num-shards)")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
