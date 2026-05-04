"""[F5] Pre-compute a SHARED draft vocab_mapping from the mixed training jsonl
and place it at every per-domain cache_key path so all 6 training runs use
the same d2t / t2d buffers.

Why
---
SpecForge's trainer generates vocab_mapping per-run from that run's own
training data (top-N token frequencies → draft vocab subset). With domain
specialists, each run picks DIFFERENT top-N tokens (code takes code-heavy
tokens, math takes digits / LaTeX, etc.). This artificially handicaps
specialists in cross-domain eval: a math draft's `t2d` mask may not cover
chat tokens at all, so accept_length at math→chat is double-penalised by
both capability and vocab coverage.

Using a SHARED vocab_mapping computed from the MIXED 50K data gives every
specialist the same token universe — isolating "capability" as the only
thing that varies across the 6×5 matrix. Closer to a clean
distribution-shift experiment (plan §11.6 caveat).

How it works
------------
1. Tokenize the mixed jsonl via `build_eagle3_dataset` (same pipeline trainer
   uses → cache is reused by the mixed run later).
2. Call `generate_vocab_mapping_file` to produce the shared mapping .pt.
3. For each of the 6 domains, compute that run's cache_key (md5 of train
   data path + max_length + chat_template + target_model — identical to
   scripts/train_eagle3.py:456-462) and COPY the shared mapping file to
   `<cache_dir>/vocab_mapping/<cache_key>.pt`.
4. Trainer's `generate_vocab_mapping_file` is idempotent (returns early if
   file exists → specforge/data/preprocessing.py:704), so each run just
   loads the shared mapping and skips its own.

Usage
-----
Run ONCE before submitting the 6 training jobs:

    python experiments/draft-demo2/prepare_shared_vocab_mapping.py

Default args match the demo2 training config. Needs ~15-30 min CPU time on
the mixed 50K jsonl (mostly tokenization in `build_eagle3_dataset`).
"""

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# Ensure SpecForge package is importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from transformers import AutoTokenizer

from datasets import Dataset
from specforge import AutoDraftModelConfig
from specforge.data import build_eagle3_dataset, generate_vocab_mapping_file
from specforge.utils import safe_conversations_generator

DOMAINS = ["chat", "code", "commonsense", "finance", "math", "mixed", "mix_no_math"]


def compute_cache_key(train_data_path, max_length, chat_template, target_model_path):
    """Replicates scripts/train_eagle3.py:456-462."""
    s = f"{train_data_path}-{max_length}-{chat_template}-{target_model_path}"
    return hashlib.md5(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--draft-config", default="./configs/qwen3-4b-eagle3.json")
    ap.add_argument("--chat-template", default="qwen")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--cache-dir", default="./cache")
    ap.add_argument(
        "--dataset-suffix",
        default="_50k_with_resp.jsonl",
        help="suffix appended after onlinesd_<domain>",
    )
    ap.add_argument(
        "--dataset-dir",
        default="./cache/dataset",
        help="directory where onlinesd_<domain>_<suffix> jsonls live",
    )
    ap.add_argument(
        "--mixed-data",
        default=None,
        help="path to mixed jsonl (default: <dataset-dir>/onlinesd_mixed<suffix>)",
    )
    ap.add_argument(
        "--num-proc",
        type=int,
        default=64,
        help="num workers for tokenization (build_eagle3_dataset)",
    )
    args = ap.parse_args()

    mixed_data = args.mixed_data or os.path.join(
        args.dataset_dir, f"onlinesd_mixed{args.dataset_suffix}"
    )
    if not os.path.exists(mixed_data):
        sys.exit(
            f"ERROR: mixed data not found: {mixed_data}\n"
            f"Run generate_responses.sh full first."
        )

    print(f"[step 1] tokenize mixed data via build_eagle3_dataset")
    print(f"         {mixed_data}")

    draft_cfg = AutoDraftModelConfig.from_file(args.draft_config)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    mixed_cache_key = compute_cache_key(
        mixed_data, args.max_length, args.chat_template, args.target_model
    )
    print(f"         cache_key (mixed) = {mixed_cache_key}")

    mixed_dataset = Dataset.from_generator(
        generator=safe_conversations_generator,
        gen_kwargs={"file_path": mixed_data},
    )

    processed = build_eagle3_dataset(
        dataset=mixed_dataset,
        tokenizer=tokenizer,
        chat_template=args.chat_template,
        max_length=args.max_length,
        cache_dir=os.path.join(args.cache_dir, "processed_dataset"),
        cache_key=mixed_cache_key,
        is_vlm=False,
        is_preformatted=False,
        processor=None,
        num_proc=args.num_proc,
        train_only_last_turn=False,
    )
    print(f"         tokenized {len(processed)} examples")

    print(f"[step 2] generate shared vocab_mapping from mixed")
    vocab_mapping_dir = os.path.join(args.cache_dir, "vocab_mapping")
    shared_path = generate_vocab_mapping_file(
        dataset=processed,
        target_vocab_size=draft_cfg.vocab_size,
        draft_vocab_size=draft_cfg.draft_vocab_size,
        cache_dir=vocab_mapping_dir,
        cache_key=mixed_cache_key,
    )
    print(f"         shared mapping: {shared_path}")

    print(f"[step 3] copy shared mapping to the other 5 domains' cache_key paths")
    os.makedirs(vocab_mapping_dir, exist_ok=True)
    for d in DOMAINS:
        if d == "mixed":
            continue  # already has the shared file (its own cache_key == mixed_cache_key)
        train_data = os.path.join(
            args.dataset_dir, f"onlinesd_{d}{args.dataset_suffix}"
        )
        if not os.path.exists(train_data):
            print(f"  [warn] missing {train_data} — skipping {d}")
            continue
        domain_key = compute_cache_key(
            train_data, args.max_length, args.chat_template, args.target_model
        )
        domain_path = os.path.join(vocab_mapping_dir, f"{domain_key}.pt")
        if os.path.exists(domain_path):
            if os.path.samefile(domain_path, shared_path):
                print(f"  [skip] {d} already points at shared mapping")
                continue
            backup = domain_path + ".per-run-backup"
            print(f"  [backup] {d} had a per-run mapping; move to {backup}")
            shutil.move(domain_path, backup)
        shutil.copyfile(shared_path, domain_path)
        print(f"  [ok]   {d}  ->  {domain_path}")

    print(f"\nall domains share vocab_mapping from mixed data.")
    print(f"submit the 6 training runs normally — trainer will reuse the file.")


if __name__ == "__main__":
    main()
