#!/usr/bin/env python3
"""Write the contract of an evaluation JSONL whose rows share one role sequence (e.g. the evaluation prompt file).

    make_public_contract.py <eval.jsonl> <contract.json>

Contract: whole-file sha256, the sha256 over json.dumps({"id", "prompt"}, ensure_ascii=False,
separators=(",", ":")) + "\\n" per row (prompt = first user turn), the number of rows per domain and the role
sequence shared by all rows. The serving client refuses an evaluation file that does not match its contract.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_path", type=Path)
    ap.add_argument("out_path", type=Path)
    a = ap.parse_args()
    eval_path, out_path = a.eval_path, a.out_path
    file_digest = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    ordered = hashlib.sha256()
    domains: Counter[str] = Counter()
    roles = None
    n = 0
    with eval_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["conversations"]
            row_roles = [m["role"] for m in messages]
            if roles is None:
                roles = row_roles
            elif row_roles != roles:
                raise SystemExit(f"roles differ across rows: {roles} vs {row_roles}")
            record = json.dumps(
                {"id": row["id"], "prompt": messages[0]["content"]},
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")
            ordered.update(record + b"\n")
            domains[row["domain"]] += 1
            n += 1
    contract = {
        "domain_counts": dict(sorted(domains.items())),
        "eval_dataset_fingerprint": f"sha256:{file_digest}",
        "ordered_id_prompt_sha256": f"sha256:{ordered.hexdigest()}",
        "prompt_count": n,
        "required_roles": roles,
        "schema_version": 1,
    }
    out_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    print(f"{eval_path.name}: {n} rows, domains={dict(domains)}, roles={roles}")


if __name__ == "__main__":
    main()
