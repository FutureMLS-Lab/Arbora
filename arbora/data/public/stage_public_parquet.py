#!/usr/bin/env python3
"""Download the five public evaluation datasets from the Hugging Face Hub as parquet files.

    stage_public_parquet.py --public arbora/data/public/source

Writes, in the datasets' native row order (row counts asserted):
  gsm8k/test.parquet       openai/gsm8k, config main, split test (1,319)
  math500/test.parquet     HuggingFaceH4/MATH-500, split test (500)
  humaneval/test.parquet   openai/openai_humaneval, split test (164)
  mbpp/full_test.parquet   google-research-datasets/mbpp, config full, split test (500)
  mt_bench/prompts.parquet HuggingFaceH4/mt_bench_prompts, split train (80)
"""
import argparse
from pathlib import Path

SOURCES = {
    # out file                 (hf repo, config, split, expected rows)
    "gsm8k/test.parquet":      ("openai/gsm8k", "main", "test", 1319),
    "math500/test.parquet":    ("HuggingFaceH4/MATH-500", None, "test", 500),
    "humaneval/test.parquet":  ("openai/openai_humaneval", None, "test", 164),
    "mbpp/full_test.parquet":  ("google-research-datasets/mbpp", "full", "test", 500),
    "mt_bench/prompts.parquet": ("HuggingFaceH4/mt_bench_prompts", None, "train", 80),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public", type=Path, default=Path(__file__).resolve().parent / "source",
                    help="output directory (default: arbora/data/public/source)")
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset

    for rel, (repo, cfg, split, n) in SOURCES.items():
        out = args.public / rel
        if out.exists() and pq.read_metadata(out).num_rows == n:
            print("ok (exists)", rel, n)
            continue
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        assert len(ds) == n, (rel, len(ds), n)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(ds.to_pandas(), preserve_index=False), out)
        print("staged", rel, len(ds), "rows, columns", ds.column_names)


if __name__ == "__main__":
    main()
