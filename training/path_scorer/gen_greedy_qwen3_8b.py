#!/usr/bin/env python3
"""Greedy Qwen3-8B outputs for training the Qwen3-8B path scorer (torchrun, one process per GPU).

Draws --num-prompts user prompts (seed 5) from the drafter's training file, drops every prompt equal to an
evaluation prompt or whose chat-templated length exceeds --max-prompt, and lets the target answer each greedily
(thinking on) for up to --max-new tokens with HF generate. Rank 0 first writes the drawn prompts to
<out>/prompts.jsonl; rank r answers prompts r, r + world, ... not answered by an earlier run and appends
{"id", "p": prompt ids, "o": output ids (ending with the stop token if the target stopped)} to
<out>/gen-w<world>-r<r>.jsonl. A rerun continues where the last one stopped.

usage: torchrun --nproc-per-node 8 gen_greedy_qwen3_8b.py --corpus <train.jsonl> --eval-prompts <eval.jsonl>
         --out <dir> [--num-prompts 32000]
Training-file and evaluation-file rows: {"id", "conversations": [{"role", "content"}, ...]}.
"""
import argparse


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True, help="training file jsonl of the drafter")
    ap.add_argument("--eval-prompts", required=True, help="evaluation prompt file jsonl (its prompts are excluded)")
    ap.add_argument("--target", default="Qwen/Qwen3-8B")
    ap.add_argument("--num-prompts", type=int, default=32000,
                    help="prompts drawn from the training file (all of them if it has fewer)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--max-prompt", type=int, default=1536)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this long (0 = no limit); a rerun continues")
    return ap.parse_args()


def main():
    a = parse_args()
    import datetime
    import json
    import os
    import random
    import time

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"gen-w{world}-r{rank}.jsonl")
    done = {json.loads(line)["id"] for f in os.listdir(a.out) if f.startswith("gen-") and f.endswith(".jsonl")
            for line in open(os.path.join(a.out, f))}

    plist = os.path.join(a.out, "prompts.jsonl")
    if rank == 0 and not os.path.exists(plist):
        ev = {json.loads(line)["conversations"][0]["content"] for line in open(a.eval_prompts)}
        rows = []
        for line in open(a.corpus):
            r = json.loads(line)
            c = r["conversations"]
            if c[0]["role"] == "user" and c[0]["content"] not in ev:
                rows.append((r["id"], c[0]["content"]))
        with open(plist + ".tmp", "w") as f:
            for pid, text in random.Random(a.seed).sample(rows, min(a.num_prompts, len(rows))):  # all rows if fewer
                f.write(json.dumps({"id": pid, "text": text}, ensure_ascii=False) + "\n")
        os.rename(plist + ".tmp", plist)
    dist.barrier()
    pick = [(r["id"], r["text"]) for r in map(json.loads, open(plist))]
    tok = AutoTokenizer.from_pretrained(a.target)
    mine = []
    for pid, text in pick[rank::world]:
        if pid in done:
            continue
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      enable_thinking=True, tokenize=True)
        if len(ids) <= a.max_prompt:
            mine.append((pid, list(ids)))
    mine.sort(key=lambda x: len(x[1]))
    print(f"rank {rank}: {len(mine)} prompts to answer ({len(done)} already done)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    with open(path, "a") as f:
        for s in range(0, len(mine), a.batch):
            if a.max_minutes and time.time() - t0 > 60 * a.max_minutes:
                print(f"rank {rank}: time limit, {s} of {len(mine)} answered", flush=True)
                break
            chunk = mine[s: s + a.batch]
            L = max(len(x[1]) for x in chunk)
            inp = torch.full((len(chunk), L), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, (_, ids) in enumerate(chunk):          # left padding
                inp[i, L - len(ids):] = torch.tensor(ids)
                att[i, L - len(ids):] = 1
            with torch.inference_mode():
                out = model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev), do_sample=False,
                                     max_new_tokens=a.max_new, eos_token_id=sorted(stop), pad_token_id=pad)
            for (pid, ids), row in zip(chunk, out[:, L:].tolist()):
                o = []
                for t in row:
                    o.append(t)
                    if t in stop:
                        break
                f.write(json.dumps({"id": pid, "p": ids, "o": o}) + "\n")
            f.flush()
            print(f"rank {rank}: {min(s + a.batch, len(mine))}/{len(mine)} {time.time() - t0:.0f} s", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
