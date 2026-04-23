"""Compute vocab stats for extra datasets (sharegpt/aurora/sample*) with
demo2-compatible token extraction.

Compared with one-off README snippets, this script is:
1) reusable;
2) robust to multiple jsonl schemas;
3) easy to invoke without manual filename edits.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


DEFAULT_KEYWORDS = ("sharegpt", "aurora", "sample", "sampled")


def _extract_texts(row):
    """Return textual segments from a row.

    Priority:
      1) conversations[] assistant turns
      2) messages[] assistant turns
      3) text/response/output/completion fields
    """
    out = []

    convs = row.get("conversations")
    if isinstance(convs, list):
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            if turn.get("role") == "assistant":
                c = turn.get("content", "")
                if isinstance(c, str) and c:
                    out.append(c)

    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "assistant":
                c = msg.get("content", "")
                if isinstance(c, str) and c:
                    out.append(c)

    if out:
        return out

    for k in ("text", "response", "output", "completion"):
        v = row.get(k)
        if isinstance(v, str) and v:
            out.append(v)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="./cache/dataset")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    ap.add_argument("--keywords", nargs="+", default=list(DEFAULT_KEYWORDS))
    args = ap.parse_args()

    root = Path(args.dataset_dir)
    kws = tuple(k.lower() for k in args.keywords)
    files = sorted(
        p for p in root.glob("*.jsonl")
        if any(k in p.name.lower() for k in kws)
    )
    if not files:
        raise SystemExit(
            f"[ERR] no matching jsonl found under {root}; "
            f"keywords={','.join(kws)}"
        )

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    print("file\trows\tassistant_like_texts\tunique\ttokens\ttop32k_cov")
    for fp in files:
        cnt = Counter()
        n_rows = 0
        n_texts = 0
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                texts = _extract_texts(row)
                for text in texts:
                    cnt.update(tok(text, add_special_tokens=False)["input_ids"])
                    n_texts += 1
                n_rows += 1

        total = sum(cnt.values())
        top32 = sum(v for _, v in cnt.most_common(32000))
        cov = top32 / total if total else 0.0
        print(
            f"{fp.name}\t{n_rows}\t{n_texts}\t{len(cnt)}\t{total}\t{cov:.4%}"
        )


if __name__ == "__main__":
    main()
