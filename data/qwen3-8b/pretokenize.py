#!/usr/bin/env python3
"""Optional: tokenize the filtered Qwen3-8B training file through the training loader and record the effective row count.

    pretokenize.py --train train.jsonl --cache-dir <cache_dir of the training config> --target Qwen/Qwen3-8B \
        --output effective_counts.json

Runs torchspec's load_conversation_dataset with the training settings (template qwen3-8b-target-trajectory-v1,
max_seq_length 3072, min_loss_tokens 32, last_turn_loss_only auto) and writes the tokenized cache under
<cache-dir>/tokenized_dataset/. The training run builds the same cache itself when it is missing; the cache is
reused only when --cache-dir, --train and --target equal the config's cache_dir, dataset.train_data_path and
target model path. The output records the rows the loader keeps (rows with no supervised token or fewer than
min_loss_tokens supervised tokens are dropped), that their order is a subsequence of the file, and the steps per
data epoch at the global batch size 60; loader-accepted-ids.txt is written next to it. Exit 3 if a check fails.
"""
import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

BATCH = 60
DOMAIN_MAP = {"code": 0, "math": 1, "factual_qa": 2, "creative_writing": 3, "general": 4}
TEMPLATE = "qwen3-8b-target-trajectory-v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target", default="Qwen/Qwen3-8B", help="target model (HF id or local directory)")
    ap.add_argument("--training-root", type=Path, default=Path(__file__).resolve().parents[2] / "training" / "aurora",
                    help="directory holding the torchspec package (default: training/aurora)")
    ap.add_argument("--max-seq-length", type=int, default=3072)
    ap.add_argument("--min-loss-tokens", type=int, default=32)
    ap.add_argument("--last-turn-loss-only", default="auto")
    ap.add_argument("--num-proc", type=int, default=32)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"refusing to overwrite {a.output}")
    a.cache_dir.mkdir(parents=True, exist_ok=True)

    source_ids = [json.loads(line)["id"] for line in a.train.open(encoding="utf-8") if line.strip()]
    sys.path.insert(0, str(a.training_root))
    from torchspec.data.dataset import load_conversation_dataset

    args = SimpleNamespace(train_data_path=str(a.train), target_model_path=a.target,
                           max_seq_length=a.max_seq_length, prompt_key="conversations", chat_template=TEMPLATE,
                           last_turn_loss_only=a.last_turn_loss_only, min_loss_tokens=a.min_loss_tokens,
                           defer_tokenization=False, train_with_decode=False, num_proc=a.num_proc,
                           cache_dir=str(a.cache_dir), domain_map=DOMAIN_MAP)
    dataset = load_conversation_dataset(args)

    def data_id_of(row):
        v = row["data_id"] if isinstance(row, dict) else row.data_id
        return str(v.item() if hasattr(v, "item") else v)

    ids = [data_id_of(r) for r in dataset]
    n = len(ids)
    del dataset
    gc.collect()
    pos = {}
    for k, i in enumerate(source_ids):
        pos.setdefault(i, k)
    last, subseq = -1, True
    for i in ids:
        p = pos.get(i)
        if p is None or p <= last:
            subseq = False
            break
        last = p
    dropped = sorted(set(source_ids) - set(ids), key=pos.get)
    cache_files = sorted(p.name for p in (a.cache_dir / "tokenized_dataset").glob("*.pt"))
    steps_per_epoch = n // BATCH
    evidence = {
        "train": str(a.train), "filtered_rows": len(source_ids), "loader_rows": n,
        "dropped_by_loader_min_loss_or_length": len(dropped), "dropped_ids_head": dropped[:50],
        "unique_ids": len(set(ids)) == n, "order_is_source_subsequence": subseq,
        "global_batch_size": BATCH, "steps_per_data_epoch": steps_per_epoch,
        "cache_dir": str(a.cache_dir), "tokenized_cache_files": cache_files, "chat_template": TEMPLATE,
        "target_model_path": a.target, "max_seq_length": a.max_seq_length, "min_loss_tokens": a.min_loss_tokens,
    }
    a.output.write_text(json.dumps(evidence, indent=2) + "\n")
    (a.output.parent / "loader-accepted-ids.txt").write_text("\n".join(ids) + "\n")
    print(json.dumps({k: evidence[k] for k in ("filtered_rows", "loader_rows", "dropped_by_loader_min_loss_or_length",
                                               "unique_ids", "order_is_source_subsequence", "steps_per_data_epoch",
                                               "tokenized_cache_files")}))
    sys.exit(0 if (evidence["unique_ids"] and subseq and n > 0) else 3)


if __name__ == "__main__":
    main()
