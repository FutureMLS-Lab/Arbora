#!/usr/bin/env python3
"""Parse SGLang request log (level=2) and extract per-request accept_length.

SGLang with `--log-requests --log-requests-level 2` emits one log line per
completed request that includes timing, accept_length, and other fields.
The exact format depends on SGLang version, so we use a robust regex-based
parser that searches each line for `accept_length` and friends.

This parser is designed to work with sglang fork commit 0f2df937 (the version
pinned by Aurora's tools/build_conda.sh). Two classes of lines mention
"accept_length":
  - Per-request finish events (request_logger): carry `output_tokens` /
    `completion_tokens` on the same line. We KEEP these.
  - Scheduler periodic stats: `avg_spec_accept_length=`, `running_req=`,
    `gen throughput`, `prefill`, `decode batch`, etc. We REJECT these.

Output CSV columns:
    req_idx,t_unix,accept_length,output_tokens,prompt_tokens,latency_s

req_idx is 0-based across kept rows (the order requests completed in).
t_unix comes from the log line timestamp if parseable; otherwise approximated
from the file's mtime backwards.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import re
import sys
from pathlib import Path

# Patterns we recognize for the metric fields. SGLang has changed format across
# versions; these regex are forgiving and accept:
#   * key=value, key: value, key=, "key": v, 'key': v
#   * optional spec_ prefix (request_logger emits 'spec_accept_length' in the
#     pinned commit 0f2df937; older builds use bare 'accept_length').
KEYS = {
    "accept_length": re.compile(
        r"['\"]?(?:spec_)?accept[_ ]length['\"]?[\s=:,]+([0-9]+\.?[0-9]*)"
    ),
    "output_tokens": re.compile(
        r"['\"]?(?:output[_ ]tokens|completion_tokens|num_output_tokens)['\"]?[\s=:,]+([0-9]+)"
    ),
    "prompt_tokens": re.compile(
        r"['\"]?(?:prompt[_ ]tokens|input_tokens|num_input_tokens)['\"]?[\s=:,]+([0-9]+)"
    ),
    "latency_s": re.compile(
        r"['\"]?(?:e2e_latency|latency)['\"]?[\s=:,]+([0-9]+\.?[0-9]*)"
    ),
}

# Scheduler periodic stat lines also contain `accept_length` substrings (e.g.
# `avg_spec_accept_length=2.5`, `running_req=N, ... accept_length=...`). To
# isolate per-request finish events we require:
#   1. line MUST NOT contain any aggregate markers (`avg_`, `running_req`,
#      `#token`, `#queue-req`, `gen throughput`)
#   2. line MUST contain at least one per-request signature (output_tokens
#      key — scheduler aggregate stats don't carry this on the same line).
AGGREGATE_MARKERS = (
    "avg_",
    "running_req",
    "#token",
    "#queue-req",
    "gen throughput",
    "prefill",  # SGLang prefill stats
    "decode batch",
)
# (Filter is applied inline in main() — see the n_aggregate_skipped /
# n_no_finish_marker_skipped counters there.)

TS_PATTERNS = [
    # 2026-04-27 13:15:23.456 ...
    re.compile(r"^\[?(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)"),
    # [13:15:23] ...
    re.compile(r"^\[(\d{2}:\d{2}:\d{2}(?:\.\d+)?)\]"),
]


def parse_ts(line: str, fallback_unix: float) -> float:
    """Best-effort timestamp extraction. Returns unix seconds; fallback if no match."""
    for pat in TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        s = m.group(1)
        try:
            if "-" in s:
                # full date
                fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in s else "%Y-%m-%d %H:%M:%S"
                if "T" in s:
                    fmt = fmt.replace(" ", "T")
                return datetime.datetime.strptime(s, fmt).timestamp()
            else:
                # time-of-day only; combine with today
                fmt = "%H:%M:%S.%f" if "." in s else "%H:%M:%S"
                t = datetime.datetime.strptime(s, fmt).time()
                today = datetime.date.today()
                return datetime.datetime.combine(today, t).timestamp()
        except (ValueError, OverflowError):
            continue
    return fallback_unix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--log",
        type=Path,
        required=True,
        help="SGLang server log file (the one that --log-requests writes to). "
        "In our setup this is the file run.sh sets via SGLANG_LOG.",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output CSV path")
    ap.add_argument(
        "--fallback-mtime",
        action="store_true",
        help="If timestamps cannot be parsed from log lines, use file mtime "
        "as a uniform fallback (all rows get the same t_unix; req_idx "
        "is still ordered).",
    )
    args = ap.parse_args()

    if not args.log.exists():
        print(f"FATAL: log file not found: {args.log}", file=sys.stderr)
        return 1

    fallback_unix = args.log.stat().st_mtime if args.fallback_mtime else 0.0

    rows = []
    req_idx = 0
    n_lines = 0
    n_aggregate_skipped = 0
    n_no_finish_marker_skipped = 0
    with args.log.open(errors="replace") as f:
        for line in f:
            n_lines += 1
            m_al = KEYS["accept_length"].search(line)
            if not m_al:
                continue

            # Filter out scheduler aggregate / non-request lines BEFORE counting
            # toward the request index. Otherwise we mix `avg_spec_accept_length=...`
            # scheduler stats into the live trace.
            low = line.lower()
            if any(marker in low for marker in (m.lower() for m in AGGREGATE_MARKERS)):
                n_aggregate_skipped += 1
                continue
            if not KEYS["output_tokens"].search(line):
                n_no_finish_marker_skipped += 1
                continue

            try:
                accept = float(m_al.group(1))
            except ValueError:
                continue
            t_unix = parse_ts(line, fallback_unix)
            row = {
                "req_idx": req_idx,
                "t_unix": round(t_unix, 3) if t_unix else None,
                "accept_length": accept,
                "output_tokens": None,
                "prompt_tokens": None,
                "latency_s": None,
            }
            for k in ("output_tokens", "prompt_tokens", "latency_s"):
                m = KEYS[k].search(line)
                if m:
                    try:
                        row[k] = (
                            float(m.group(1)) if "." in m.group(1) else int(m.group(1))
                        )
                    except ValueError:
                        pass
            rows.append(row)
            req_idx += 1

    print(
        f"  filtered {n_aggregate_skipped} aggregate-stat lines, "
        f"{n_no_finish_marker_skipped} lines without output_tokens marker",
        file=sys.stderr,
    )

    if not rows:
        print(
            f"FATAL: scanned {n_lines} lines, found 0 requests with accept_length. "
            f"Check that SGLang log level was 2 and that the regex matches your "
            f"SGLang version's request log format.",
            file=sys.stderr,
        )
        # Still write an empty CSV so downstream scripts can detect emptiness explicitly.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            csv.DictWriter(
                f,
                fieldnames=[
                    "req_idx",
                    "t_unix",
                    "accept_length",
                    "output_tokens",
                    "prompt_tokens",
                    "latency_s",
                ],
            ).writeheader()
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=(
                list(rows[0].keys())
                if rows
                else [
                    "req_idx",
                    "t_unix",
                    "accept_length",
                    "output_tokens",
                    "prompt_tokens",
                    "latency_s",
                ]
            ),
        )
        w.writeheader()
        w.writerows(rows)

    print(
        f"Wrote {len(rows)} rows from {n_lines} log lines → {args.out}", file=sys.stderr
    )
    if rows:
        first, last = rows[0]["accept_length"], rows[-1]["accept_length"]
        print(f"  AL trajectory: first={first:.3f}  last={last:.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
