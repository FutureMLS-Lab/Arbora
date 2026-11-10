#!/usr/bin/env python3
"""Train a path scorer on the batched dump of a released DFlash2 drafter (dump_batched.sh): GLM-5.3-Flash,
MiniMax-M3.1-Flash and the three more targets of Appendix D.2 (Qwen3.6-35B-A3B, Muse-Glimmer-30B, Gemma-4-31B-it).

Same scorer, scores, tree search, objectives and offline evaluation as train_cached.py (scorer_common.py): "tree" =
the tree loss with per-prefix thresholds + 0.1 x CE, "ce" = the CE alone. Only the three candidate_selector tensors
train, from the released path selector (--init). Differences from train_cached.py:
- the training data do not fit in one GPU (20,000 prompts @128, about 2.5M anchors), so they are read from the dump
  directory in groups of --group requests (least-used files first), each group trained on for (its anchors / --batch)
  steps with random batches;
- training requests store the draft hidden states as int8 with one scale per 128 elements (dequantised on load);
- each training request is used at most --max-uses times (default once); the run stops when every request has been
  used (between 1,100 and 1,200 steps for 20,000 prompts). Files that appear while training are picked up at the next
  group: the trainer waits for at least --min-files training files, and when fewer than a group of unused requests
  exist it waits for new ones for --idle seconds, then uses what is left. The paper's runs started after the dump had
  finished; start there too, since the held-out requests are fixed at start;
- held-out requests: every training file whose crc32(name) % 20 == 0 (5%, up to --held-max); every --eval-every steps
  the held-out AL at N = 16 is measured, and the trained step with the best held-out AL is saved and evaluated on
  --eval, also when it is below the released path selector (step 0 of the curve, never saved);
- constant learning rate after a linear warm-up of 0.5% of --steps (150 steps at the default 30,000; --steps is also a
  cap that the paper's runs never reach).
Every other default is the paper's setting; the paper runs one learning rate per run (--lr 1e-5, 3e-5, 1e-4, 3e-4)
and select_lr.py takes the run with the best held-out AL.
Stops after --steps steps, when every request has been used, or when <out>/STOP exists. Writes <out>/<name>.json
(curve, best step, evaluation AL of the best), <out>/<name>.safetensors (bf16, candidate_selector.* of the best step)
and <out>/<name>.log.
"""
import argparse
import json
import os
import random
import time
import zlib


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="dump directory of the training requests (train_*.npz)")
    ap.add_argument("--eval", required=True, help="dump directory of the evaluation requests")
    ap.add_argument("--init", required=True, help="safetensors with candidate_selector.* (the released drafter)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--loss", choices=("tree", "ce"), required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--group", type=int, default=400)
    ap.add_argument("--held-max", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--min-files", type=int, default=1, help="wait until this many training requests exist")
    ap.add_argument("--max-uses", type=int, default=1)
    ap.add_argument("--idle", type=int, default=60)
    return ap.parse_args()


def listing(train_dir):
    return sorted(os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.startswith("train_") and f.endswith(".npz"))


def is_held(path):
    return zlib.crc32(os.path.basename(path).encode()) % 20 == 0


def main():
    a = parse_args()
    import torch

    import scorer_common as SC

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, a.name + ".log"), "a")

    def say(*x):
        s = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    while len(listing(a.train)) < a.min_files:
        say(f"waiting for {a.min_files} training requests, have {len(listing(a.train))}")
        time.sleep(300)
    init = SC.load_scorer(a.init, dev)
    run = {"name": a.name, "loss": a.loss, "lr": a.lr, "nodes": [16], "temperature": 1.0, "ce_weight": 0.1}
    ev = SC.build(SC.request_files(a.eval), dev)
    held_files = [f for f in listing(a.train) if is_held(f)][:a.held_max] or listing(a.train)[:1]
    held = SC.build(held_files, dev)
    say(f"evaluation {ev['files']} requests {ev['cand'].shape[0]} anchors; held-out {held['files']} requests "
        f"{held['cand'].shape[0]} anchors")
    res = {"run": run, "args": vars(a), "held_files": len(held_files)}
    res["original"] = {"eval": SC.evaluate(init, ev), "held": SC.evaluate(init, held)}
    say("original: evaluation AL", SC.al(res["original"]["eval"]), "held-out", SC.al(res["original"]["held"]))

    P = tuple(torch.nn.Parameter(t.clone()) for t in init)
    opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.01)
    warm = max(1, int(0.005 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    uses = {}
    rng = random.Random(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    # the kept scorer is the trained step with the best held-out AL, even when no step beats the released selector
    res["curve"] = [{"step": 0, "held_al16": res["original"]["held"]["selector"][16]}]
    best = (float("-inf"), 0)
    step, t0 = 0, time.time()
    n_seen, last_new = 0, time.time()
    while step < a.steps and not os.path.exists(os.path.join(a.out, "STOP")):
        pool = [f for f in listing(a.train) if not is_held(f)]
        fresh = [f for f in pool if uses.get(f, 0) < a.max_uses]
        if len(fresh) < a.group:   # wait for the dump; after --idle seconds without new files use what is left, or stop
            if time.time() - last_new < a.idle:
                if len(pool) > n_seen:
                    n_seen, last_new = len(pool), time.time()
                time.sleep(60)
                continue
            if not fresh:
                say(f"no new training requests for {a.idle} s, every request used {a.max_uses} time(s)")
                break
        n_seen, last_new = max(n_seen, len(pool)), time.time() if len(pool) > n_seen else last_new
        rng.shuffle(fresh)
        fresh.sort(key=lambda f: uses.get(f, 0))
        group = fresh[:a.group]
        for f in group:
            uses[f] = uses.get(f, 0) + 1
        tr = SC.build(group, dev)
        n = tr["cand"].shape[0]
        for _ in range(max(1, n // a.batch)):
            idx = torch.randint(0, n, (a.batch,), device=dev, generator=gen)
            first, trans, proj, succ, unary = SC.tables(P, tr, idx)
            ce = SC.ce_loss(P, tr, idx, proj, succ, unary)
            if a.loss == "ce":
                loss = ce
            else:
                per, _ = SC.tree_losses(run, first, trans, tr["tidx"][idx], tr["depth"][idx])
                loss = per.mean() + 0.1 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % a.eval_every == 0:
                h = SC.evaluate(P, held)
                pt = {"step": step, "held_al16": h["selector"][16], "train_files": len(pool),
                      "min_uses": min(uses.get(f, 0) for f in pool), "sec": round(time.time() - t0)}
                msg = f"step {step}: held-out AL N=16 {h['selector'][16]:.4f} (best {best[0]:.4f} at {best[1]}), " \
                      f"{len(pool)} training requests"
                if h["selector"][16] > best[0]:
                    best = (h["selector"][16], step)
                    fx = SC.evaluate(P, ev)
                    pt["eval"] = fx
                    res.update(best_step=step, held_al16=best[0], eval=fx)
                    SC.save_scorer(P, os.path.join(a.out, a.name + ".safetensors"))
                    msg += f"; new best, evaluation AL {SC.al(fx)} DFlash2 chain {fx['dflash2'][16]:.4f}"
                res["curve"].append(pt)
                json.dump(res, open(os.path.join(a.out, a.name + ".json"), "w"), indent=1)
                say(msg)
            if step >= a.steps:
                break
        del tr
    json.dump(res, open(os.path.join(a.out, a.name + ".json"), "w"), indent=1)
    say(f"done at step {step}; best held-out AL {best[0]:.4f} at step {best[1]}")


if __name__ == "__main__":
    main()
