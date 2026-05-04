"""Vocab coverage matrix for draft-demo2.

Answers the question: if we train a specialist on domain A, the draft model's
top-32k output vocab is derived from A's training-token frequency. How well
does that top-32k vocab cover domain B's actual token distribution?

Intuition: math's top-32k is heavy on digits/operators/LaTeX — does it cover
chat's "please/sorry/really" kind of tokens at all? This matrix disentangles
"vocab coverage" from "model capability" in the v1 accept_length matrix.

Output:
  figures_v1/vocab_coverage_matrix.png
  figures_v1/vocab_coverage_matrix.csv

How it relates to accept_length:
  * vocab coverage is an UPPER BOUND on draft accept probability at each
    position: if target's next token is NOT in A's top-32k, draft cannot
    possibly match — that position's accept = 0.
  * Low cross-domain coverage => some of the accept_length drop is
    "structural" (can't be fixed by more training). F5 (shared vocab_mapping)
    removes this variable.

Usage (login node, ~5 min CPU):
  python experiments/draft-demo2/analysis/vocab_coverage_matrix.py
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

# Point HF client at the mirror BEFORE importing transformers — otherwise
# huggingface_hub caches the default endpoint (huggingface.co) at import time
# and the HEAD refresh check retries for ~2.5min on the login node (no DNS to
# huggingface.co). The mirror resolves fine from the login node.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

TRAIN_DOMAINS = [
    "chat",
    "code",
    "commonsense",
    "finance",
    "math",
    "mixed",
    "mix_no_math",
]
EVAL_DOMAINS = ["chat", "code", "commonsense", "finance", "math"]
DRAFT_VOCAB_SIZE = 32000
TARGET = "Qwen/Qwen3-4B"


def count_assistant_tokens(jsonl_path, tokenizer, batch_size=128, max_samples=None):
    """Tokenize the assistant turns of every row and return a Counter of token
    ids. Uses HF fast tokenizer in batches so it's CPU-bound but fast."""
    texts = []
    n_rows = 0
    with open(jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            for turn in row.get("conversations", []):
                if turn.get("role") == "assistant":
                    content = turn.get("content", "")
                    if content:
                        texts.append(content)
            n_rows += 1
            if max_samples is not None and n_rows >= max_samples:
                break
    counter = Counter()
    # Batch encode for speed (fast tokenizer is ~100x faster than slow)
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, add_special_tokens=False, return_tensors=None)
        for ids in enc["input_ids"]:
            counter.update(ids)
    return counter, len(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="./cache/dataset")
    ap.add_argument("--dataset-suffix", default="_50k_with_resp.jsonl")
    ap.add_argument("--tokenizer", default=TARGET)
    ap.add_argument("--out-dir", default="./experiments/draft-demo2/figures_v1")
    ap.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="subsample each domain for speed (default: use all)",
    )
    args = ap.parse_args()

    print(
        f"loading tokenizer {args.tokenizer} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT','default')}) ..."
    )
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    # Tokenize each domain's assistant turns -> token freq Counter
    domain_counter = {}
    for d in TRAIN_DOMAINS:
        path = os.path.join(args.dataset_dir, f"onlinesd_{d}{args.dataset_suffix}")
        if not os.path.exists(path):
            print(f"  {d:12s} SKIP (missing {path})")
            continue
        print(f"  tokenizing {d} ...", flush=True)
        cnt, n = count_assistant_tokens(path, tok, max_samples=args.max_samples)
        domain_counter[d] = cnt
        n_unique = len(cnt)
        n_total = sum(cnt.values())
        # Self-coverage sanity (should match training log's 99.5-100%)
        self_top = set(t for t, _ in cnt.most_common(DRAFT_VOCAB_SIZE))
        self_cov = sum(f for t, f in cnt.items() if t in self_top) / n_total
        print(
            f"  {d:12s} rows={n:6d} unique_tokens={n_unique:6d} "
            f"total_tokens={n_total:10d} self_top32k_cov={self_cov:.4%}"
        )

    # Derive top-32k vocab set per domain (= SpecForge's vocab_mapping, without
    # going through build_eagle3_dataset; equivalent for our purpose)
    domain_vocab = {
        d: set(t for t, _ in cnt.most_common(DRAFT_VOCAB_SIZE))
        for d, cnt in domain_counter.items()
    }

    # Only render rows that actually loaded (handles mix_no_math being absent
    # until the ablation is run)
    train_domains = [d for d in TRAIN_DOMAINS if d in domain_vocab]

    # Coverage matrix[A, B] = sum freq_B(t) for t in A.top32k / sum freq_B(t)
    m = np.full((len(train_domains), len(EVAL_DOMAINS)), np.nan)
    for i, A in enumerate(train_domains):
        vA = domain_vocab[A]
        for j, B in enumerate(EVAL_DOMAINS):
            if B not in domain_counter:
                continue
            cntB = domain_counter[B]
            total_B = sum(cntB.values())
            covered = sum(f for t, f in cntB.items() if t in vA)
            m[i, j] = covered / total_B if total_B else 0.0

    # CSV
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "vocab_coverage_matrix.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train\\eval"] + EVAL_DOMAINS)
        for i, A in enumerate(train_domains):
            row = [A] + [
                f"{m[i,j]:.6f}" if not np.isnan(m[i, j]) else ""
                for j in range(len(EVAL_DOMAINS))
            ]
            w.writerow(row)
    print(f"\nwrote {csv_path}")

    # Figure
    fig, ax = plt.subplots(figsize=(9, max(7, 1.1 * len(train_domains))))
    # Clip color range to [0.9, 1.0] to emphasize cross-domain deltas
    vmin = max(0.9, float(np.nanmin(m)) - 0.005)
    vmax = 1.0
    im = ax.imshow(m, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(EVAL_DOMAINS)))
    ax.set_yticks(range(len(train_domains)))
    ax.set_xticklabels(EVAL_DOMAINS, rotation=30, ha="right")
    ax.set_yticklabels(train_domains)
    ax.set_xlabel("eval domain (whose token distribution is being covered)")
    ax.set_ylabel("train domain (whose top-32k vocab is the coverer)")
    ax.set_title(
        f"Vocab coverage matrix: (train top-{DRAFT_VOCAB_SIZE}) vs (eval token freq)\n"
        "diag = self-coverage, off-diag = cross-domain coverage\n"
        "(100% - cell) = fraction of eval tokens that draft CANNOT predict (OOV)"
    )
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            if np.isnan(v):
                label = "—"
            else:
                label = f"{v*100:.2f}%"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=(
                    "white" if (not np.isnan(v) and v < (vmin + vmax) / 2) else "black"
                ),
                fontsize=10,
            )
    fig.colorbar(im, ax=ax, label="coverage")
    fig.tight_layout()
    png_path = out_dir / "vocab_coverage_matrix.png"
    fig.savefig(png_path)
    plt.close(fig)
    print(f"wrote {png_path}")

    # Summary print
    print("\n=== vocab coverage matrix (diag = self, off-diag = cross-domain) ===")
    header = f"{'':<14s}" + "".join(f"{e:>12s}" for e in EVAL_DOMAINS)
    print(header)
    for i, A in enumerate(train_domains):
        line = f"{A:<14s}"
        for j in range(len(EVAL_DOMAINS)):
            v = m[i, j]
            line += f"{v*100:11.2f}%" if not np.isnan(v) else "          —"
        print(line)


if __name__ == "__main__":
    main()
