#!/usr/bin/env python3
"""Emit a stable per-record ID for an onlinesd-style JSONL.

ID = sha1(canonical_full_record).hexdigest()[:16]

The canonical form joins all user turn contents (or falls back to whole record
JSON with sort_keys) so that two records with the same first user turn but
different subsequent turns get distinct IDs.

Used by preflight.sh for leakage check between traffic and eval splits.
Records without any extractable text are skipped (warned to stderr).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def canonical_text(record: dict) -> str | None:
    """Return a canonical string representation of the record content.

    Concatenates all user/human turn contents in order, separated by a sentinel.
    If no user turns are found, falls back to scalar fields, then to a sorted-
    keys JSON dump as last resort.
    """
    convs = record.get("conversations") or record.get("messages")
    if isinstance(convs, list):
        user_texts = []
        for turn in convs:
            if isinstance(turn, dict) and turn.get("role") in ("user", "human"):
                content = turn.get("content")
                if isinstance(content, str) and content.strip():
                    user_texts.append(content)
        if user_texts:
            return "\x1f".join(user_texts)  # ASCII unit separator

    for k in ("prompt", "text", "input", "question"):
        v = record.get(k)
        if isinstance(v, str) and v.strip():
            return v

    try:
        return json.dumps(record, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def stable_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", type=Path, required=True)
    ap.add_argument("--out", dest="out_path", type=Path, required=True)
    args = ap.parse_args()

    skipped = 0
    written = 0
    with args.in_path.open() as fin, args.out_path.open("w") as fout:
        for ln, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            text = canonical_text(rec)
            if text is None:
                skipped += 1
                continue
            fout.write(stable_id(text) + "\n")
            written += 1

    print(f"{args.in_path}: wrote {written} ids, skipped {skipped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
