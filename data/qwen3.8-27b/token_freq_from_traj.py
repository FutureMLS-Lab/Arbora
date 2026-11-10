#!/usr/bin/env python3
"""Write token_freq.pt (dict token id -> count over loss_mask == 1 tokens) from a speculators-format traj.jsonl.

    token_freq_from_traj.py <traj.jsonl> <prepared dir>/token_freq.pt [--workers 16] [--vocab 248320]

Same content as the token_freq.pt that speculators' scripts/prepare_data.py writes, counted with numpy in parallel.
"""
import argparse
import json
from multiprocessing import Pool

VOCAB = 248320


def count_chunk(args):
    import numpy as np

    lines, vocab = args
    c = np.zeros(vocab, dtype=np.int64)
    for line in lines:
        r = json.loads(line)
        ids = np.asarray(r["input_ids"])
        m = np.asarray(r["loss_mask"], dtype=bool)
        c += np.bincount(ids[m], minlength=vocab)
    return c


def chunks(f, vocab, n=2000):
    buf = []
    for line in f:
        buf.append(line)
        if len(buf) == n:
            yield buf, vocab
            buf = []
    if buf:
        yield buf, vocab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=VOCAB, help="target vocabulary size (Qwen3.8-27B: 248320)")
    a = ap.parse_args()

    import numpy as np
    import torch

    total = np.zeros(a.vocab, dtype=np.int64)
    with open(a.src) as f, Pool(a.workers) as pool:
        for c in pool.imap_unordered(count_chunk, chunks(f, a.vocab)):
            total += c
    nz = np.nonzero(total)[0]
    torch.save({int(k): int(total[k]) for k in nz}, a.out)
    print(json.dumps({"out": a.out, "distinct_tokens": int(len(nz)), "supervised_tokens": int(total.sum())}))


if __name__ == "__main__":
    main()
