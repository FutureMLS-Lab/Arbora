#!/usr/bin/env python3
"""Serving client for the SGLang /generate endpoint (Qwen3.8-27B, GLM-5.3-Flash, MiniMax-M3.1-Flash, the released
drafters and the n-gram reference).

Every prompt of the eval file is rendered with the target's chat template (thinking on) and sent greedily
(temperature 0, top_p 1); 10 uncounted warm-up requests come first. Per request the trace keeps the completion
tokens, the number of verify steps (spec_verify_ct), the latency, the generated text and the output token ids.

  AL   = sum(completion_tokens) / sum(spec_verify_ct)          (pooled over requests; reported at concurrency 1)
  tok/s = completion tokens of successful requests / measured wall-clock time

Outputs in --out: acceptance_trace.jsonl, acceptance_summary.json. Exit code 5 when not every request completed
(with --no-spec: succeeded).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

WARMUP_MESSAGES = [{"role": "user", "content": "Reply with exactly: ready"}]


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
    if isinstance(parsed, list):
        if not parsed or not isinstance(parsed[0], dict):
            raise RuntimeError(f"expected a JSON object from {url}, got list")
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise RuntimeError(f"expected a JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _load_eval(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank eval row at line {line_number}")
            row = json.loads(line)
            messages = row.get("conversations")
            if (
                not isinstance(messages, list)
                or len(messages) < 2
                or len(messages) % 2 != 0
            ):
                raise ValueError(f"invalid conversations at eval line {line_number}")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"invalid conversations at eval line {line_number}")
            rows.append(
                {
                    "prompt_id": row["id"],
                    "domain": row["domain"],
                    "messages": [
                        {"role": message["role"], "content": message["content"]}
                        for message in messages[:-1]
                    ],
                }
            )
    return rows


def _scrape_spec_accept_length(metrics_url: str, timeout: float = 30.0) -> float | None:
    request = Request(metrics_url, method="GET")
    with urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    value = None
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith("sglang:spec_accept_length"):
            continue
        parts = line.replace("\t", " ").rsplit(" ", 1)
        if len(parts) != 2:
            continue
        value = float(parts[1])
    return value


def _per_request_al(completion_tokens: int, spec_verify_ct: int) -> float | None:
    """completion_tokens / spec_verify_ct; None (request not counted as completed) without a verify count."""
    if spec_verify_ct > 0:
        return completion_tokens / spec_verify_ct
    return None


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive int")
    return parsed


def _generate_payload(text: str, max_new_tokens: int, rid: str) -> dict:
    return {
        "text": text,
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": max_new_tokens,
        },
        "rid": rid,
    }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[rank]


def _row_from_meta(
    order: int,
    prompt: dict,
    meta: dict,
    latency: float,
    error: str | None,
) -> dict:
    completion_tokens = int(meta["completion_tokens"]) if "completion_tokens" in meta else None
    spec_verify_ct = int(meta["spec_verify_ct"]) if "spec_verify_ct" in meta else None
    accept_length = None
    if completion_tokens is not None:
        vc = spec_verify_ct if spec_verify_ct is not None else 0
        accept_length = _per_request_al(completion_tokens, vc)
    return {
        "order": order,
        "prompt_id": prompt["prompt_id"],
        "domain": prompt["domain"],
        "completion_tokens": completion_tokens,
        "spec_verify_ct": spec_verify_ct,
        "accept_length": accept_length,
        "meta_info_spec_accept_length": meta.get("spec_accept_length"),
        "latency_seconds": latency,
        "error": error,
    }


def _execute_request(
    generate_url: str,
    payload: dict,
    timeout: float,
    order: int,
    prompt: dict,
) -> dict:
    t0 = time.monotonic()
    error = None
    meta: dict = {}
    response: dict = {}
    try:
        response = _http_json(generate_url, payload=payload, timeout=timeout)
        meta = response.get("meta_info") or {}
    except RuntimeError as exc:
        error = str(exc)
    latency = time.monotonic() - t0
    row = _row_from_meta(order, prompt, meta, latency, error)
    row["output_text"] = response.get("text")
    row["output_ids"] = response.get("output_ids")
    return row


def _al_aggregates(rows: list[dict]) -> tuple[int, int, int, list[float], int, int]:
    n_completed = 0
    total_completion_tokens = 0
    total_verify_ct = 0
    per_request_als: list[float] = []
    n_successful = 0
    successful_completion_tokens = 0
    for row in rows:
        completion_tokens = row["completion_tokens"]
        spec_verify_ct = row["spec_verify_ct"]
        accept_length = row["accept_length"]
        if row["error"] is None and completion_tokens is not None:
            n_successful += 1
            successful_completion_tokens += completion_tokens
        if row["error"] is None and accept_length is not None:
            n_completed += 1
            total_completion_tokens += completion_tokens
            total_verify_ct += spec_verify_ct if spec_verify_ct is not None else 0
            per_request_als.append(accept_length)
    return (
        n_completed,
        total_completion_tokens,
        total_verify_ct,
        per_request_als,
        n_successful,
        successful_completion_tokens,
    )


def _build_summary(
    rows: list[dict],
    *,
    concurrency: int,
    measured_seconds: float,
    n_prompts: int,
    server_metric: float | None,
    spec_algorithm: str,
    spec_num_steps: int,
    spec_eagle_topk: int,
    spec_num_draft_tokens: int,
    draft: str,
    target: str,
    eval_path: str,
    warmup_count: int,
    max_tokens: int,
) -> dict:
    (
        n_completed,
        total_completion_tokens,
        total_verify_ct,
        per_request_als,
        n_successful,
        successful_completion_tokens,
    ) = _al_aggregates(rows)
    if concurrency > 1:
        pooled_accept_length = None
        mean_of_per_request_ratios = None
    else:
        pooled_accept_length = (
            total_completion_tokens / total_verify_ct if total_verify_ct else None
        )
        mean_of_per_request_ratios = (
            sum(per_request_als) / len(per_request_als) if per_request_als else None
        )
    latencies = [row["latency_seconds"] for row in rows]
    output_tok_s = (
        successful_completion_tokens / measured_seconds if measured_seconds > 0 else None
    )
    return {
        "n_prompts": n_prompts,
        "n_completed": n_completed,
        "n_successful": n_successful,
        "pooled_accept_length": pooled_accept_length,
        "mean_of_per_request_ratios": mean_of_per_request_ratios,
        "server_metric_accept_length": server_metric,
        "total_completion_tokens": total_completion_tokens,
        "total_verify_ct": total_verify_ct,
        "successful_completion_tokens": successful_completion_tokens,
        "measured_wallclock_seconds": measured_seconds,
        "output_token_throughput_per_second": output_tok_s,
        "latency_p50_seconds": _percentile(latencies, 0.50),
        "latency_p95_seconds": _percentile(latencies, 0.95),
        "concurrency": concurrency,
        "speculative_algorithm": spec_algorithm,
        "speculative_num_steps": spec_num_steps,
        "speculative_eagle_topk": spec_eagle_topk,
        "speculative_num_draft_tokens": spec_num_draft_tokens,
        "draft_checkpoint": draft,
        "target": target,
        "eval": eval_path,
        "warmup_count": warmup_count,
        "max_tokens": max_tokens,
        "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _coverage_status(concurrency: int, n_completed: int, n_successful: int, n_expected: int) -> int:
    if concurrency == 1:
        if n_completed != n_expected:
            print(f"COVERAGE FAIL: n_completed={n_completed}/{n_expected}", flush=True)
            return 5
        return 0
    if n_successful != n_expected:
        print(f"COVERAGE FAIL: n_successful={n_successful}/{n_expected}", flush=True)
        return 5
    return 0


def _write_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def _progress(order: int, n_prompts: int, prompt: dict, row: dict) -> None:
    if (order + 1) % 50 == 0 or (order + 1) == n_prompts:
        print(
            f"request {order + 1}/{n_prompts} "
            f"id={prompt['prompt_id']} "
            f"al={row['accept_length']} "
            f"error={row['error']}",
            flush=True,
        )


def _run_measured(
    items: list[tuple[int, dict, dict]],
    *,
    generate_url: str,
    timeout: float,
    concurrency: int,
    trace_path: Path,
) -> tuple[list[dict], float]:
    n_prompts = len(items)
    measured_start = time.monotonic()
    if concurrency == 1:
        rows: list[dict] = []
        with trace_path.open("w", encoding="utf-8") as handle:
            for order, prompt, payload in items:
                row = _execute_request(
                    generate_url, payload, timeout, order, prompt
                )
                _write_row(handle, row)
                rows.append(row)
                _progress(order, n_prompts, prompt, row)
        elapsed = time.monotonic() - measured_start
    else:
        from concurrent.futures import ThreadPoolExecutor

        def _worker(item: tuple[int, dict, dict]) -> dict:
            order, prompt, payload = item
            return _execute_request(generate_url, payload, timeout, order, prompt)

        rows = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            with trace_path.open("w", encoding="utf-8") as handle:
                for (order, prompt, _payload), row in zip(items, pool.map(_worker, items)):
                    _write_row(handle, row)
                    rows.append(row)
                    _progress(order, n_prompts, prompt, row)
        elapsed = time.monotonic() - measured_start
    return rows, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--warmup-count", type=int, default=10)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--spec-algorithm", default="EAGLE3")
    parser.add_argument("--spec-num-steps", type=int, default=6)
    parser.add_argument("--spec-eagle-topk", type=int, default=10)
    parser.add_argument("--spec-num-draft-tokens", type=int, default=32)
    parser.add_argument("--concurrency", type=_positive_int, default=1)
    parser.add_argument("--no-spec", action="store_true",
                        help="target-only server: no verify counts, coverage counts successful requests")
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (uncounted warm-up pass)")
    parser.add_argument("--flush-before", action="store_true",
                        help="POST /flush_cache after the warm-up requests, before the measured prompts (also resets "
                             "the n-gram table)")
    args = parser.parse_args()

    prompts = _load_eval(args.eval)
    if args.limit:
        prompts = prompts[: args.limit]
    n_prompts = len(prompts)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)

    def render(messages: list[dict]) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    server_url = args.server_url.rstrip("/")
    generate_url = f"{server_url}/generate"
    metrics_url = f"{server_url}/metrics"

    for warmup_index in range(args.warmup_count):
        payload = _generate_payload(
            render(WARMUP_MESSAGES),
            min(args.max_tokens, 16),
            f"warmup-{warmup_index}",
        )
        _http_json(generate_url, payload=payload, timeout=args.request_timeout)
        print(f"warmup {warmup_index + 1}/{args.warmup_count}", flush=True)

    if args.flush_before:
        urlopen(Request(f"{server_url}/flush_cache", method="POST"), timeout=120).read()
        print("flushed cache", flush=True)

    items = [
        (
            order,
            prompt,
            _generate_payload(
                render(prompt["messages"]),
                args.max_tokens,
                f"eval:{prompt['prompt_id']}",
            ),
        )
        for order, prompt in enumerate(prompts)
    ]

    trace_path = out / "acceptance_trace.jsonl"
    rows, measured_seconds = _run_measured(
        items,
        generate_url=generate_url,
        timeout=args.request_timeout,
        concurrency=args.concurrency,
        trace_path=trace_path,
    )

    server_metric = _scrape_spec_accept_length(metrics_url)
    # pooled AL = sum(completion_tokens) / sum(spec_verify_ct), not the mean of per-request ratios; at concurrency > 1
    # the summary leaves it empty and the trace keeps the per-request counts.
    summary = _build_summary(
        rows,
        concurrency=args.concurrency,
        measured_seconds=measured_seconds,
        n_prompts=n_prompts,
        server_metric=server_metric,
        spec_algorithm=args.spec_algorithm,
        spec_num_steps=args.spec_num_steps,
        spec_eagle_topk=args.spec_eagle_topk,
        spec_num_draft_tokens=args.spec_num_draft_tokens,
        draft=args.draft,
        target=args.target,
        eval_path=str(args.eval.resolve()),
        warmup_count=args.warmup_count,
        max_tokens=args.max_tokens,
    )
    (out / "acceptance_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return _coverage_status(
        2 if args.no_spec else args.concurrency, summary["n_completed"], summary["n_successful"], n_prompts
    )


if __name__ == "__main__":
    raise SystemExit(main())
