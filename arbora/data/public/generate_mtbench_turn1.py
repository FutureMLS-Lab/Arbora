#!/usr/bin/env python3
"""Generate the frozen MT-Bench turn-1 answers of a target on a running target-only server.

    generate_mtbench_turn1.py --public arbora/data/public/source --server-url http://127.0.0.1:31000 \
        --model <served model> --target-path <target id or dir> --enable-thinking true --max-tokens 512 \
        --output arbora/data/public/frozen/mtbench_turn1_<target>_thinkon.jsonl

Greedy (temperature 0, top_p 1), one request at a time through /v1/chat/completions. The mt_bench_turn2 rows reuse
these answers, so every method sees the same second-turn context. Writes <output> ({"id", "answer",
"finish_reason", "completion_tokens"} per prompt) and <output>.manifest.json recording the target and thinking
setting, which build_public_eval.py checks.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_PUBLIC = Path(__file__).resolve().parent / "source"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public", type=Path, default=DEFAULT_PUBLIC,
                        help="staged parquet directory (default: arbora/data/public/source)")
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    # recorded in the manifest so that the builder can refuse a mismatched target or thinking setting
    parser.add_argument("--enable-thinking", required=True, choices=("true", "false"))
    parser.add_argument("--target-path", required=True,
                        help="target model directory, recorded for provenance")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    args = parser.parse_args()
    import pyarrow.parquet as pq

    THINKING = args.enable_thinking == "true"

    output = args.output
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    parquet_path = args.public / "mt_bench" / "prompts.parquet"
    if not parquet_path.is_file():
        raise SystemExit(f"missing parquet: {parquet_path}")
    table = pq.read_table(parquet_path)
    columns = table.to_pydict()
    prompt_ids = [str(value) for value in columns["prompt_id"]]
    prompts = columns["prompt"]

    server_url = args.server_url.rstrip("/")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for index, (item_id, turns) in enumerate(zip(prompt_ids, prompts)):
            try:
                turn1 = turns[0]
            except (TypeError, IndexError) as error:
                raise SystemExit(
                    f"mt_bench id={item_id}: prompt[0] is missing"
                ) from error
            if not isinstance(turn1, str) or not turn1:
                raise SystemExit(f"mt_bench id={item_id}: invalid user prompt")
            response = _http_json(
                f"{server_url}/v1/chat/completions",
                payload={
                    "rid": f"mtbench-turn1:{item_id}",
                    "model": args.model,
                    "messages": [{"role": "user", "content": turn1}],
                    "max_tokens": args.max_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": THINKING},
                },
                timeout=args.request_timeout,
            )
            choice = response["choices"][0]
            message = choice.get("message") or {}
            usage = response.get("usage") or {}
            completion_tokens = usage.get("completion_tokens", 0)
            record = {
                "id": item_id,
                "answer": message.get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": int(completion_tokens)
                if isinstance(completion_tokens, (int, float))
                else 0,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"turn1 {index + 1}/{len(prompt_ids)} id={item_id} "
                f"finish_reason={record['finish_reason']} "
                f"completion_tokens={record['completion_tokens']}",
                flush=True,
            )

    manifest = {
        "server_url": server_url,
        "model": args.model,
        "target_path": args.target_path,
        "enable_thinking": THINKING,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": THINKING},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
