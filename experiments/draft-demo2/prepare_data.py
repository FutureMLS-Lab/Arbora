"""Prepare onlinesd data for draft-demo2 experiment.

Produces (under ./cache/dataset/):
  - onlinesd_{chat,code,commonsense,finance,math}_50k.jsonl  (specialist train)
  - onlinesd_mixed_50k.jsonl                                 (10K x 5 mixed)
  - onlinesd_eval_{chat,code,commonsense,finance,math}.jsonl (eval prompts)

Usage:
    python experiments/draft-demo2/prepare_data.py \\
        --cache-dir ./cache

All sampling is done with seed=42 and written to disk ONCE, so downstream
training loads a fixed jsonl (not re-samples the HF dataset).
"""

import argparse
import json
import os
from pathlib import Path

# Use HF mirror by default (China network). Caller can override.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from datasets import concatenate_datasets, load_dataset

SEED = 42
N_TRAIN = 50_000
N_PER_DOMAIN_MIXED = 10_000  # 50K / 5 (equal-share mixed)

DOMAINS = ["chat", "code", "commonsense", "finance", "math"]

# finance uses `eval` split, others use `test` split
EVAL_SPLIT = {
    "chat": "test",
    "code": "test",
    "commonsense": "test",
    "finance": "eval",
    "math": "test",
}

REPO_ID = "zelc/onlinesd"


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def normalize_conversations(example):
    """Keep only {id, conversations} and ensure conversations is a list of
    {role, content} dicts. Drop samples that fail basic sanity checks."""
    convs = example.get("conversations")
    if not isinstance(convs, list) or len(convs) == 0:
        return None
    cleaned = []
    for turn in convs:
        role = turn.get("role") or turn.get("from")
        content = turn.get("content") or turn.get("value")
        if role is None or content is None:
            return None
        # onlinesd uses {"human", "gpt", "system"} occasionally
        role = {
            "human": "user",
            "gpt": "assistant",
        }.get(role, role)
        cleaned.append({"role": role, "content": content})
    return {"id": example.get("id", ""), "conversations": cleaned}


def dump_jsonl(ds, path: Path):
    """Write dataset to jsonl using only {id, conversations}."""
    with path.open("w") as f:
        for ex in ds:
            out = normalize_conversations(ex)
            if out is None:
                continue
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def build_train_specialist(cache_ds_dir: Path, domain: str):
    out = cache_ds_dir / f"onlinesd_{domain}_50k.jsonl"
    if out.exists():
        print(f"[skip] {out} already exists")
        return
    ds = load_dataset(
        REPO_ID,
        data_files=f"merged/merged_{domain}_train_shuffled.jsonl",
        split="train",
    )
    n = min(N_TRAIN, len(ds))
    sub = ds.shuffle(seed=SEED).select(range(n))
    print(f"[train] {domain}: sampled {n} / {len(ds)}")
    dump_jsonl(sub, out)
    print(f"[train] wrote {out}")


def build_train_mixed(cache_ds_dir: Path):
    out = cache_ds_dir / "onlinesd_mixed_50k.jsonl"
    if out.exists():
        print(f"[skip] {out} already exists")
        return
    parts = []
    for d in DOMAINS:
        ds = load_dataset(
            REPO_ID,
            data_files=f"merged/merged_{d}_train_shuffled.jsonl",
            split="train",
        )
        n = min(N_PER_DOMAIN_MIXED, len(ds))
        parts.append(ds.shuffle(seed=SEED).select(range(n)))
        print(f"[mixed] {d}: took {n}")
    mixed = concatenate_datasets(parts).shuffle(seed=SEED)
    print(f"[mixed] total {len(mixed)} samples")
    dump_jsonl(mixed, out)
    print(f"[mixed] wrote {out}")


def build_eval(cache_ds_dir: Path, domain: str):
    split = EVAL_SPLIT[domain]
    out = cache_ds_dir / f"onlinesd_eval_{domain}.jsonl"
    if out.exists():
        print(f"[skip] {out} already exists")
        return
    # onlinesd eval files live under `{domain}/{split}/*.jsonl`
    ds = load_dataset(
        REPO_ID,
        data_files=f"{domain}/{split}/*.jsonl",
        split="train",
    )
    print(f"[eval]  {domain}/{split}: {len(ds)} samples")
    dump_jsonl(ds, out)
    print(f"[eval]  wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default="./cache")
    parser.add_argument(
        "--skip-train", action="store_true", help="only rebuild eval jsonls"
    )
    parser.add_argument(
        "--skip-eval", action="store_true", help="only rebuild train jsonls"
    )
    args = parser.parse_args()

    cache_ds_dir = Path(args.cache_dir) / "dataset"
    ensure_dir(cache_ds_dir)

    if not args.skip_train:
        for d in DOMAINS:
            build_train_specialist(cache_ds_dir, d)
        build_train_mixed(cache_ds_dir)

    if not args.skip_eval:
        for d in DOMAINS:
            build_eval(cache_ds_dir, d)

    print("done.")


if __name__ == "__main__":
    main()
