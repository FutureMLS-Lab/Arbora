#!/usr/bin/env python3
"""Serving client for Qwen3-8B with our drafters: sends every prompt of an eval file to /v1/chat/completions
(greedy, thinking on unless --disable-thinking) and records each request's latency, completion tokens and response.

Throughput = completion tokens / measured wall-clock time. The acceptance length is not computed here: the server
writes one line per draft block to <trace dir>/acceptance.jsonl (SGLANG_DFLASH_BENCH_TRACE_DIR) for requests whose
id starts with the measured prefix, and bench_result.py pools it.

Outputs in --output-dir: requests.jsonl, summary.json, manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

WARMUP_MESSAGES = [{"role": "user", "content": "Reply with exactly: ready"}]
# must match SGLANG_DFLASH_BENCH_RID_PREFIX of the server (its default)
MEASURED_RID_PREFIX = "bench-eval:"


def _http_json(url: str, *, payload: dict | None = None, timeout: float = 30.0) -> dict:
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method="POST" if body else "GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"request to {url} failed: {error}") from error
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"expected a JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _wait_healthy(server_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{server_url}/health", timeout=5.0) as response:
                if response.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError) as error:
            last_error = error
        time.sleep(2.0)
    raise RuntimeError(f"server did not become healthy within {timeout}s: {last_error}")


def _load_eval(path: Path) -> list[dict]:
    """Rows with "id", "domain" and "conversations"; the trailing assistant message (reference answer or empty
    placeholder) is never sent, everything before it is the request."""
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank eval row at line {line_number}")
            row = json.loads(line)
            messages = row.get("conversations")
            body = messages[1:] if isinstance(messages, list) and messages and messages[0].get("role") == "system" else messages
            if not isinstance(messages, list) or len(body) < 2 or len(body) % 2 != 0:
                raise ValueError(f"invalid conversations at eval line {line_number}")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"invalid conversations at eval line {line_number}")
            rows.append({
                "prompt_id": row["id"],
                "domain": row["domain"],
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages[:-1]],
            })
    return rows


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[rank]


def _usage(response: dict, key: str) -> int:
    value = (response.get("usage") or {}).get(key, 0)
    return int(value) if isinstance(value, (int, float)) else 0


def _payload(request_id: str, model: str, messages: list[dict], max_tokens: int, enable_thinking: bool,
             temperature: float = 0.0) -> dict:
    return {
        "rid": request_id,
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--model", required=True, help="model string sent to /v1/chat/completions")
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--contract", type=Path, help="optional eval contract (arbora/data/public/make_public_contract.py writes one for any eval file)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="", help="free-text label stored in the manifest")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--warmup-count", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="requests in flight; 1 sends them one after another")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--health-timeout", type=float, default=600.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.max_tokens <= 0 or args.warmup_count < 0:
        raise SystemExit("--max-tokens must be positive and --warmup-count nonnegative")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any((output_dir / n).exists() for n in ("requests.jsonl", "summary.json")):
        raise SystemExit(f"refusing to overwrite recorder outputs in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    contract_result = None
    if args.contract:
        verifier = Path(__file__).with_name("verify_eval_contract.py")
        out = subprocess.run([sys.executable, str(verifier), "--eval", str(args.eval), "--contract", str(args.contract)],
                             check=True, text=True, capture_output=True)
        contract_result = json.loads(out.stdout)
    prompts = _load_eval(args.eval)

    server_url = args.server_url.rstrip("/")
    _wait_healthy(server_url, args.health_timeout)
    enable_thinking = not args.disable_thinking
    for i in range(args.warmup_count):
        _http_json(f"{server_url}/v1/chat/completions",
                   payload=_payload(f"warmup-{i}", args.model, WARMUP_MESSAGES, min(args.max_tokens, 16), enable_thinking),
                   timeout=args.request_timeout)
        print(f"warmup {i + 1}/{args.warmup_count}", flush=True)

    def measured(order: int, prompt: dict) -> dict:
        payload = _payload(f"{MEASURED_RID_PREFIX}{prompt['prompt_id']}", args.model, prompt["messages"],
                           args.max_tokens, enable_thinking, args.temperature)
        t0 = time.monotonic()
        response = _http_json(f"{server_url}/v1/chat/completions", payload=payload, timeout=args.request_timeout)
        return {
            "order": order,
            "prompt_id": prompt["prompt_id"],
            "domain": prompt["domain"],
            "latency_seconds": time.monotonic() - t0,
            "prompt_tokens": _usage(response, "prompt_tokens"),
            "completion_tokens": _usage(response, "completion_tokens"),
            "response": response,
        }

    records: list[dict] = []
    requests_path = output_dir / "requests.jsonl"
    start = time.monotonic()
    if args.concurrency == 1:
        with requests_path.open("x", encoding="utf-8") as handle:
            for order, prompt in enumerate(prompts):
                record = measured(order, prompt)
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                records.append(record)
                print(f"request {order + 1}/{len(prompts)} id={prompt['prompt_id']} "
                      f"latency={record['latency_seconds']:.3f}s completion_tokens={record['completion_tokens']}", flush=True)
        seconds = time.monotonic() - start
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for record in pool.map(lambda item: measured(*item), enumerate(prompts)):
                records.append(record)
                if len(records) % 50 == 0 or len(records) == len(prompts):
                    print(f"completed {len(records)}/{len(prompts)} concurrency={args.concurrency}", flush=True)
        seconds = time.monotonic() - start
        with requests_path.open("x", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    latencies = [r["latency_seconds"] for r in records]
    tokens = sum(r["completion_tokens"] for r in records)
    summary = {
        "prompt_count": len(records),
        "completion_token_count": tokens,
        "measured_wallclock_seconds": seconds,
        "request_throughput_per_second": len(records) / seconds,
        "output_token_throughput_per_second": tokens / seconds,
        "concurrency": args.concurrency,
        "latency_seconds": {"mean": sum(latencies) / len(latencies), "p50": _percentile(latencies, 0.50),
                            "p95": _percentile(latencies, 0.95)},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "label": args.label,
        "server_url": server_url,
        "model": args.model,
        "eval_path": str(args.eval.resolve()),
        "contract_result": contract_result,
        "measured_rid_prefix": MEASURED_RID_PREFIX,
        "concurrency": args.concurrency,
        "warmup_count": args.warmup_count,
        "warmup_prompt": WARMUP_MESSAGES,
        "generation": {"max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": 1.0,
                       "enable_thinking": enable_thinking},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
