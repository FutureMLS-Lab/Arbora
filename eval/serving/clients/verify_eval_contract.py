#!/usr/bin/env python3
"""Fail unless the eval file matches the contract: file SHA-256, row count, roles, unique ids and prompts, domain
counts, and the SHA-256 of the ordered (id, prompt) pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    args = parser.parse_args()

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    actual_file_sha = sha256_file(args.eval)
    expected_file_sha = contract["eval_dataset_fingerprint"]
    if actual_file_sha != expected_file_sha:
        raise SystemExit(
            f"eval SHA256 mismatch: expected {expected_file_sha}, got {actual_file_sha}"
        )

    rows = []
    with args.eval.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise SystemExit(f"blank eval row at line {line_number}")
            rows.append(json.loads(line))

    expected_count = int(contract["prompt_count"])
    if len(rows) != expected_count:
        raise SystemExit(f"expected {expected_count} eval rows, got {len(rows)}")

    expected_roles = contract["required_roles"]
    ids: list[str] = []
    prompts: list[str] = []
    domains: Counter[str] = Counter()
    ordered_digest = hashlib.sha256()
    for line_number, row in enumerate(rows, 1):
        messages = row.get("conversations")
        roles = [message.get("role") for message in messages or []]
        if roles != expected_roles:
            raise SystemExit(
                f"line {line_number} roles mismatch: expected {expected_roles}, got {roles}"
            )
        else:
            prompt = messages[0].get("content")
        row_id = row.get("id")
        domain = row.get("domain")
        if not isinstance(row_id, str) or not row_id:
            raise SystemExit(f"line {line_number} has invalid id")
        if not isinstance(prompt, str) or not prompt:
            raise SystemExit(f"line {line_number} has invalid user prompt")
        if domain not in contract["domain_counts"]:
            raise SystemExit(f"line {line_number} has unexpected domain {domain!r}")
        ids.append(row_id)
        prompts.append(prompt)
        domains[domain] += 1
        record = json.dumps(
            {"id": row_id, "prompt": prompt},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        ordered_digest.update(record + b"\n")

    if len(set(ids)) != expected_count:
        raise SystemExit("eval IDs are not unique")
    if len(set(prompts)) != expected_count:
        raise SystemExit("eval user prompts are not unique")
    if dict(sorted(domains.items())) != contract["domain_counts"]:
        raise SystemExit(
            f"domain counts mismatch: expected {contract['domain_counts']}, got {dict(domains)}"
        )
    ordered_sha = f"sha256:{ordered_digest.hexdigest()}"
    if ordered_sha != contract["ordered_id_prompt_sha256"]:
        raise SystemExit(
            "ordered ID/prompt SHA256 mismatch: expected "
            f"{contract['ordered_id_prompt_sha256']}, got {ordered_sha}"
        )

    print(
        json.dumps(
            {
                "status": "PASS",
                "prompt_count": expected_count,
                "domain_counts": dict(sorted(domains.items())),
                "eval_dataset_fingerprint": actual_file_sha,
                "ordered_id_prompt_sha256": ordered_sha,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
