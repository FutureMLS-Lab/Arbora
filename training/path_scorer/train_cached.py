#!/usr/bin/env python3
"""Train the path scorer on cached lattice dumps, or evaluate path scorers offline.

Inputs are request files written by dump_lattice.sh with SCORER_DUMP_HIDDEN=1 (hid, cand, unary per anchor). The drafter
is frozen, so only the three candidate_selector tensors are trained. The whole training set is held on one GPU.

Training (--runs: a JSON list of {"name", "loss", "lr", "steps"[, "nodes", "temperature", "ce_weight", "seed"]}):
  AdamW (weight decay 0.01), batches of --batch random anchors, 0.5% linear warm-up then cosine to 0. loss "ce" is the
  DFlash2 selector CE alone; "tree" (the paper's loss), "boundary", "smooth" and "blockers" add ce_weight x CE
  (defaults: nodes [16], temperature 1.0, ce_weight 0.1). --holdout of the request files (random, seed 0) are held
  out; every --eval-every steps the held-out AL at N = 16 picks the step. Each run writes <out>/<name>.json and, with
  --save, <out>/<name>.safetensors (bf16, candidate_selector.{predecessor_codebook, successor_codebook,
  hidden_projection.weight}) of the chosen step.

Evaluation only (--eval-weights name=path[@prefix] ...): offline AL of each listed scorer on --eval, <out>/<name>.json.
The tensors are read under <prefix> (default candidate_selector.), e.g. a speculators checkpoint's model.safetensors.
"""
import argparse
import json
import math
import os
import time


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", help="dump directories with the training requests, comma-separated")
    ap.add_argument("--eval", required=True, help="dump directory of the evaluation requests")
    ap.add_argument("--init", help="safetensors with candidate_selector.* to start from (the drafter's model.safetensors)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", help="JSON list of runs")
    ap.add_argument("--eval-weights", nargs="*", default=[], metavar="NAME=PATH[@PREFIX]")
    ap.add_argument("--holdout", type=float, default=0.05, help="fraction of training requests held out")
    ap.add_argument("--batch", type=int, default=2048, help="anchors per step")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save", action="store_true", help="write <name>.safetensors of the chosen step")
    return ap.parse_args()


def split(files, holdout, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    n_h = max(1, int(round(holdout * len(files))))
    return sorted(files[i] for i in order[:n_h]), sorted(files[i] for i in order[n_h:])


def train_one(run, init, data, args):
    import torch

    import scorer_common as sc

    torch.manual_seed(run.get("seed", 0))
    P = tuple(torch.nn.Parameter(t.clone()) for t in init)
    opt = torch.optim.AdamW(P, lr=run["lr"], weight_decay=0.01)
    steps = run["steps"]
    warm = max(1, int(0.005 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    tr, held = data["train"], data["held"]
    n = tr["cand"].shape[0]
    gen = torch.Generator(device=tr["cand"].device).manual_seed(run.get("seed", 0))
    curve, best = [], (-1.0, 0, None)
    t0 = time.time()
    for step in range(steps + 1):
        if step % args.eval_every == 0 or step == steps:
            h = sc.evaluate(P, held)
            curve.append({"step": step, "held_al16": h["selector"][16], "held": h, "sec": round(time.time() - t0, 1)})
            print(f"  {run['name']} step {step}: held-out AL N=16 {h['selector'][16]:.4f}", flush=True)
            if h["selector"][16] > best[0]:
                best = (h["selector"][16], step, tuple(p.detach().clone() for p in P))
        if step == steps:
            break
        idx = torch.randint(0, n, (args.batch,), device=tr["cand"].device, generator=gen)
        first, trans, proj, succ, unary = sc.tables(P, tr, idx)
        ce = sc.ce_loss(P, tr, idx, proj, succ, unary)
        if run["loss"] == "ce":
            loss = ce
        else:
            per, _ = sc.tree_losses(run, first, trans, tr["tidx"][idx], tr["depth"][idx])
            loss = per.mean() + run["ce_weight"] * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return best, curve


def main():
    a = parse_args()
    import torch

    import scorer_common as sc

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    def show(name, r):
        print(name, "AL", sc.al(r), "DFlash2 chain", {N: round(r["dflash2"][N], 4) for N in (8, 16)}, flush=True)

    if a.eval_weights:
        ev = sc.build(sc.request_files(a.eval), dev)
        for item in a.eval_weights:
            name, spec = item.split("=", 1)
            path, prefix = spec.split("@") if "@" in spec else (spec, "candidate_selector.")
            r = {"weights": path, "prefix": prefix, "eval": sc.evaluate(sc.load_scorer(path, dev, prefix), ev)}
            json.dump(r, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
            show(name, r["eval"])
        return
    if not (a.train and a.init and a.runs):
        raise SystemExit("training needs --train, --init and --runs")
    init = sc.load_scorer(a.init, dev)
    held_files, train_files = split(sc.request_files(a.train), a.holdout)
    data = {"held": sc.build(held_files, dev), "train": sc.build(train_files, dev)}
    for part, d in data.items():
        print(f"{part}: {d['files']} requests, {d['cand'].shape[0]} anchors", flush=True)
    ev = sc.build(sc.request_files(a.eval), dev)
    orig = os.path.join(a.out, "original.json")
    if not os.path.exists(orig):
        r = {"eval": sc.evaluate(init, ev), "held": sc.evaluate(init, data["held"])}
        json.dump(r, open(orig, "w"), indent=1)
        show("initial scorer, evaluation:", r["eval"])
    for run in json.load(open(a.runs)):
        path = os.path.join(a.out, run["name"] + ".json")
        if os.path.exists(path):
            continue
        run = {"nodes": [16], "temperature": 1.0, "ce_weight": 0.1, **run}
        print(f"=== {run}", flush=True)
        (held_best, step, P), curve = train_one(run, init, data, a)
        res = {"run": run, "best_step": step, "held_al16": held_best, "eval": sc.evaluate(P, ev), "curve": curve,
               "batch": a.batch, "train_requests": data["train"]["files"], "held_requests": data["held"]["files"]}
        json.dump(res, open(path, "w"), indent=1)
        show(f"  {run['name']}: best step {step}, evaluation", res["eval"])
        if a.save:
            sc.save_scorer(P, os.path.join(a.out, run["name"] + ".safetensors"))


if __name__ == "__main__":
    main()
