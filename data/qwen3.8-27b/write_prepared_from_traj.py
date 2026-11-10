#!/usr/bin/env python3
"""Write a speculators-format traj.jsonl as the prepared dataset directory the speculators trainer reads.

    write_prepared_from_traj.py <traj.jsonl> <prepared dir> [--seq-length 8192] [--seed 42] [--shards 80]

Same on-disk layout as speculators' scripts/prepare_data.py: columns input_ids / loss_mask / seq_len, rows clipped
to --seq-length, rows without any supervised token dropped, shuffled with --seed, saved with datasets'
save_to_disk in --shards shards. Rows are streamed from the file, so memory stays bounded for large files.
token_freq.pt is written separately by token_freq_from_traj.py into the same directory.
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="traj.jsonl from clean_trajectory.py")
    ap.add_argument("out", help="prepared dataset directory (the trainer's --data-path)")
    ap.add_argument("--seq-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shards", type=int, default=80)
    a = ap.parse_args()

    from datasets import Dataset, Features, Sequence, Value

    stats = {"rows_in": 0, "rows_out": 0, "dropped_unsupervised": 0, "clipped": 0}

    def gen():
        with open(a.src) as f:
            for line in f:
                r = json.loads(line)
                stats["rows_in"] += 1
                ids, mask = r["input_ids"][: a.seq_length], r["loss_mask"][: a.seq_length]
                if len(r["input_ids"]) > a.seq_length:
                    stats["clipped"] += 1
                if sum(mask) == 0:
                    stats["dropped_unsupervised"] += 1
                    continue
                stats["rows_out"] += 1
                yield {"input_ids": ids, "loss_mask": mask, "seq_len": len(ids)}

    features = Features({"input_ids": Sequence(Value("int64")), "loss_mask": Sequence(Value("int64")),
                         "seq_len": Value("int64")})
    ds = Dataset.from_generator(gen, features=features, keep_in_memory=False)
    print(json.dumps({"built": len(ds), **stats}), flush=True)
    ds = ds.shuffle(seed=a.seed).with_format("torch")  # the trainer calls .tolist() on input_ids
    ds.save_to_disk(a.out, num_shards=a.shards)
    print(json.dumps({"saved": a.out, "rows": len(ds), "shards": a.shards}), flush=True)


if __name__ == "__main__":
    main()
