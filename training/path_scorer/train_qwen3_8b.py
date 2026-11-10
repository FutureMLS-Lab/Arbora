#!/usr/bin/env python3
"""Train the Qwen3-8B path scorer online on the frozen Qwen3-8B DFlash drafter (torchrun, one process per GPU).

The Qwen3-8B drafter has no selector. This adds the DFlash2 candidate selector (rank 256, top-k 16; predecessor and
successor codebooks 151,936 x 256, hidden projection 256 x 4,096), initialised as upstream (normal, std 0.02), and
trains only it; drafter and target are frozen, so the 16 candidates of every position never change.

Each step every GPU takes --seqs sequences of the greedy training set (gen_greedy_qwen3_8b.py: prompt + the target's
own greedy output), runs the target (HF Qwen3-8B, bf16) and the drafter over every anchor of the output (anchor b =
output position 0 .. O - 2; the block drafts output positions b + 1 .. b + 15) and builds per anchor the scorer's
inputs: draft hidden states [15, 4096] (after the final norm), the top-16 candidates and their draft logits, the anchor
token and the target path. Scores, tree search, objectives and the offline AL are scorer_common.py / tree_loss.py.

Objectives (--runs, a JSON list of {"name", "loss", "lr", "steps"[, "nodes", "temperature", "ce_weight",
"save_steps", "seed"]}): "ce" = the DFlash2 selector CE (a correct token outside the 16 candidates replaces the 16th,
with its draft logit, as upstream); any tree objective of scorer_common.tree_losses adds ce_weight x that CE.
Gradients are averaged over the GPUs; AdamW (weight decay 0.01), 0.5% warm-up, cosine to 0. Every --eval-every steps
rank 0 computes the offline AL at N = 16 on --holdout held-out greedy sequences (and, if given, on the evaluation prompts) and keeps
the step with the highest held-out AL; the scorers at "save_steps" are saved too. Each run writes <out>/<name>.json and
<out>/<name>.safetensors (bf16, candidate_selector.*), plus <out>/<name>-s<step>.safetensors for each save step.

Evaluation prompts (optional, reporting only): --eval <evaluation prompt file> and --eval-trace <requests.jsonl of a serving run of
the same drafter> (the served outputs are re-scored). --dump-eval <dir> also writes those inputs as request files
(eval_<i>.npz) for train_cached.py --eval-weights.

usage: torchrun --nproc-per-node 4 train_qwen3_8b.py --draft <drafter hf dir> --target <Qwen3-8B dir>
         --gen <greedy dir> --runs runs/qwen3-8b-tree.json --out <dir>
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aurora-src", default=os.environ.get("AURORA_SRC", os.path.join(REPO, "training", "aurora")),
                    help="directory holding the torchspec package (default: training/aurora of this repository)")
    ap.add_argument("--draft", required=True, help="drafter dir (config.json + model.safetensors, Aurora HF export)")
    ap.add_argument("--target", default="Qwen/Qwen3-8B")
    ap.add_argument("--gen", required=True, help="gen_greedy_qwen3_8b.py output dir")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", help="evaluation prompt file jsonl (optional, reporting only)")
    ap.add_argument("--eval-trace", help="requests.jsonl of a serving run of the drafter on --eval")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=100, help="greedy sequences held out to pick the step")
    ap.add_argument("--seqs", type=int, default=4, help="sequences per GPU per step")
    ap.add_argument("--ctx-pad", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=512, help="draft blocks per forward (>= longest output)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dump-eval")
    ap.add_argument("--init-seed", type=int, default=0)
    return ap.parse_args()


a = parse_args()
sys.path.insert(0, a.aurora_src)
sys.path.insert(0, HERE)

import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import scorer_common as SC  # noqa: E402
import torchspec.models.draft.token_level_moe as tlm  # noqa: E402
from torchspec.models.dflash import _create_dflash_mask_mod  # noqa: E402
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel  # noqa: E402
from torchspec.models.ops.flex_attention import compile_friendly_create_block_mask  # noqa: E402
from torchspec.models.ops.masked_flash_attention import DFlashAttentionMask  # noqa: E402

BLOCK, MASK_ID, G, K, RANK = 16, 151669, SC.G, SC.K, 256
assert G == BLOCK - 1
RENAMES = {"fc.weight": "context_proj.weight", "hidden_norm.weight": "context_norm.weight",
           "norm.weight": "final_norm.weight"}

dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(a.out, exist_ok=True)


def log(msg):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- models
target = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
for prm in target.parameters():
    prm.requires_grad_(False)
lm_w = target.lm_head.weight
cfg = DFlashConfig.from_pretrained(a.draft)
assert not cfg.token_moe, "the path scorer is trained on the single drafter"
TARGET_LAYERS = tuple(json.load(open(os.path.join(a.draft, "config.json")))["target_layer_ids"])
draft = DFlashDraftModel(cfg).to(dev, torch.bfloat16).eval()
state = load_file(os.path.join(a.draft, "model.safetensors"))
for old, new in RENAMES.items():
    if old in state:
        state[new] = state.pop(old)
state["embed_tokens.weight"] = target.model.embed_tokens.weight
missing, unexpected = draft.load_state_dict(state, strict=False)
assert not missing and not unexpected, (missing, unexpected)
for prm in draft.parameters():
    prm.requires_grad_(False)
FEATS = {}


def _hook(k):
    def fn(module, inputs, output):
        FEATS[k] = output[0] if isinstance(output, tuple) else output
    return fn


for k in TARGET_LAYERS:
    target.model.layers[k].register_forward_hook(_hook(k))
ARANGE_BLOCK = torch.arange(BLOCK, device=dev)
NB = a.blocks


@torch.no_grad()
def features(ids, P, O):
    """Scorer inputs of the O - 1 anchors of one sequence (prompt P tokens + output O tokens)."""
    t = torch.tensor(ids, device=dev)
    FEATS.clear()
    target.model(input_ids=t[None], use_cache=False)
    hs = [F.pad(FEATS[k][0], (0, 0, 0, a.ctx_pad - len(ids)))[None] for k in TARGET_LAYERS]
    FEATS.clear()
    na = O - 1
    anchors = torch.zeros(1, NB, dtype=torch.long, device=dev)
    anchors[0, :na] = torch.arange(P, P + na, device=dev)
    keep = torch.zeros(1, NB, dtype=torch.bool, device=dev)
    keep[0, :na] = True
    noise = torch.full((1, NB * BLOCK), MASK_ID, dtype=torch.long, device=dev)
    noise[0, torch.arange(na, device=dev) * BLOCK] = t[P: P + na]
    mask_mod = _create_dflash_mask_mod(anchors, keep, a.ctx_pad, BLOCK, safe_invalid_rows=True)
    bm = compile_friendly_create_block_mask(mask_mod=mask_mod, B=1, H=None, Q_LEN=NB * BLOCK,
                                            KV_LEN=a.ctx_pad + NB * BLOCK, device=dev)
    attn = DFlashAttentionMask(block_mask=bm, anchor_positions=anchors, block_keep_mask=keep,
                               ctx_len=a.ctx_pad, block_size=BLOCK)
    out = draft(draft_input_ids=None, context_feature=draft.extract_context_feature(hs),
                draft_position_ids=(anchors[:, :, None] + ARANGE_BLOCK).view(1, -1),
                context_position_ids=torch.arange(a.ctx_pad, device=dev)[None], block_mask=attn,
                noise_embedding=draft.embed_tokens(noise),
                dispatch_mask=tlm.dispatch_mask_from_block_keep(keep, BLOCK), router_mode="hard_eval")
    hid = out.hidden_states[0].view(NB, BLOCK, -1)[:na, 1:]                # [na, 15, H], the rows the lm_head reads
    o = t[P:]
    pos = torch.arange(na, device=dev)[:, None] + torch.arange(1, BLOCK, device=dev)[None]
    ref = torch.where(pos < O, o[pos.clamp(max=O - 1)], torch.full_like(pos, -1))
    cand, unary, utgt = [], [], []
    for s in range(0, na, 128):
        lg = F.linear(hid[s: s + 128], lm_w)                               # [n, 15, V] bf16, as served
        v, i = lg.topk(K, dim=-1)
        cand.append(i)
        unary.append(v.float())
        utgt.append(lg.gather(-1, ref[s: s + 128].clamp_min(0)[..., None]).squeeze(-1).float())
    return {"hid": hid.clone(), "cand": torch.cat(cand), "unary": torch.cat(unary), "utgt": torch.cat(utgt),
            "anchor": o[:na].clone(), "ref": ref, "n_out": O}


# ---------------------------------------------------------------- data
seqs = []
for f in sorted(os.listdir(a.gen)):
    if f.startswith("gen-") and f.endswith(".jsonl"):
        seqs += [json.loads(line) for line in open(os.path.join(a.gen, f))]
seqs = list({s["id"]: s for s in seqs}.values())
seqs = [s for s in seqs if len(s["o"]) >= 2 and len(s["p"]) + len(s["o"]) <= a.ctx_pad and len(s["o"]) <= NB]
seqs.sort(key=lambda s: s["id"])
random.Random(5).shuffle(seqs)
held_seqs, train_seqs = seqs[: a.holdout], seqs[a.holdout:]
log(f"greedy sequences: {len(train_seqs)} train, {len(held_seqs)} held out, "
    f"{sum(len(s['o']) - 1 for s in train_seqs)} training anchors")

held = ev = None
if rank == 0:
    held = SC.assemble([features(s["p"] + s["o"], len(s["p"]), len(s["o"])) for s in held_seqs])
    if a.eval and a.eval_trace:
        tok = AutoTokenizer.from_pretrained(a.target)
        req = {r["prompt_id"]: r for r in map(json.loads, open(a.eval_trace))}
        rows = [json.loads(line) for line in open(a.eval)]
        if a.eval_limit:
            rows = rows[: a.eval_limit]
        parts = []
        if a.dump_eval:
            os.makedirs(a.dump_eval, exist_ok=True)
        for i, row in enumerate(rows):
            msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
            p_ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True))
            ch = req[row["id"]]["response"]["choices"][0]
            o_ids = tok.encode(ch["message"]["content"], add_special_tokens=False)
            if ch["finish_reason"] == "stop":
                o_ids.append(int(ch["matched_stop"]))
            p = features(p_ids + o_ids, len(p_ids), len(o_ids))
            parts.append(p)
            if a.dump_eval:
                np.savez(os.path.join(a.dump_eval, f"eval_{i:04d}.npz"), output_ids=np.array(o_ids, np.int64),
                         anchor=p["anchor"].cpu().numpy(), cand=p["cand"].cpu().numpy().astype(np.int32),
                         unary=p["unary"].cpu().numpy(), hid=p["hid"].to(torch.float16).cpu().numpy(),
                         prompt_id=np.array(row["id"]), domain=np.array(row["domain"]))
        ev = SC.assemble(parts)
        log(f"evaluation prompts: {len(parts)} prompts, {ev['cand'].shape[0]} anchors")
    log(f"held out: {held['cand'].shape[0]} anchors")
dist.barrier()


def init_params():
    g = torch.Generator().manual_seed(a.init_seed)
    V, H = lm_w.shape
    return [torch.randn(V, RANK, generator=g) * 0.02, torch.randn(V, RANK, generator=g) * 0.02,
            torch.randn(RANK, H, generator=g) * 0.02]


def run_one(run):
    P = tuple(torch.nn.Parameter(t.to(dev)) for t in init_params())
    opt = torch.optim.AdamW(P, lr=run["lr"], weight_decay=0.01)
    steps = run["steps"]
    warm = max(1, int(0.005 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    rng = random.Random(run.get("seed", 0) * 1000 + rank)
    order, cursor = [], 0
    curve, best = [], (-1.0, 0, None)
    t0 = time.time()
    for step in range(steps + 1):
        if step % a.eval_every == 0 or step == steps:
            if rank == 0:
                h = SC.evaluate(P, held)
                point = {"step": step, "held_al16": h["selector"][16], "held": h, "sec": round(time.time() - t0, 1)}
                msg = f"  {run['name']} step {step}: AL N=16 held-out {h['selector'][16]:.4f}"
                if ev is not None:
                    fx = SC.evaluate(P, ev)
                    point["eval"] = fx
                    msg += f", evaluation {fx['selector'][16]:.4f} (DFlash2 chain {fx['dflash2'][16]:.4f})"
                curve.append(point)
                log(f"{msg}, {time.time() - t0:.0f} s")
                if h["selector"][16] > best[0]:
                    best = (h["selector"][16], step, tuple(p.detach().clone() for p in P))
                if step in run.get("save_steps", ()):
                    SC.save_scorer(P, os.path.join(a.out, f"{run['name']}-s{step}.safetensors"))
            dist.barrier()
        if step == steps:
            break
        parts = []
        for _ in range(a.seqs):
            if cursor >= len(order):
                order = list(range(rank, len(train_seqs), world))
                rng.shuffle(order)
                cursor = 0
            s = train_seqs[order[cursor]]
            cursor += 1
            parts.append(features(s["p"] + s["o"], len(s["p"]), len(s["o"])))
        d = SC.assemble(parts)
        idx = torch.arange(d["cand"].shape[0], device=dev)
        first, trans, proj, succ, unary = SC.tables(P, d, idx)
        ce = SC.ce_loss_full(P, d, proj)
        if run["loss"] == "ce":
            loss = ce
        else:
            per, _ = SC.tree_losses(run, first, trans, d["tidx"], d["depth"])
            loss = per.mean() + run["ce_weight"] * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in P:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        opt.step()
        sched.step()
        if step % 50 == 0:
            log(f"  {run['name']} step {step}: loss {loss.item():.4f} ce {ce.item():.4f}, {time.time() - t0:.0f} s")
    return best, curve


for run in json.load(open(a.runs)):
    path = os.path.join(a.out, run["name"] + ".json")
    if os.path.exists(path):
        continue
    run = {"nodes": [16], "temperature": 1.0, "ce_weight": 0.1, **run}
    log(f"=== {run}")
    (held_best, step, P), curve = run_one(run)
    if rank == 0:
        res = {"run": run, "best_step": step, "held_al16": held_best, "curve": curve, "gpus": world,
               "seqs_per_gpu": a.seqs, "train_seqs": len(train_seqs), "held_seqs": len(held_seqs)}
        if ev is not None:
            init = tuple(t.to(dev) for t in init_params())
            res["eval"], res["eval_init"] = SC.evaluate(P, ev), SC.evaluate(init, ev)
        json.dump(res, open(path, "w"), indent=1)
        log(f"  {run['name']}: best step {step}" + (
            f", evaluation AL {SC.al(res['eval'])}" if ev is not None else ""))
        SC.save_scorer(P, os.path.join(a.out, run["name"] + ".safetensors"))
    dist.barrier()
dist.destroy_process_group()
