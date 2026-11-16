#!/usr/bin/env python3
"""Online learning of the Qwen3-8B drafters from a request stream (the paper's appendix section Learning a New Domain Online).

The server serves requests and hands each finished request (prompt ids + output ids) to this trainer; the trainer recomputes
the target's features on its own GPUs (HF Qwen3-8B with forward hooks on the drafter's target layers), trains asynchronously,
and every --sync-sec seconds writes the trainable weights to --sync-dir/v<k> and asks the server to load them in place
(--reload-url).

--mode arbora   the frozen drafter and the 8 Arbora experts stay frozen. Trained:
                - the path scorer (start: --path-scorer), with L_tree + 0.1 L_CE on the frozen drafter's candidates
                  (--scorer-on new: the new Arbora expert's candidates instead);
                - --new-experts new Arbora experts for the new domain (experts 8.., eighth width in all 5 layers, random
                  start as the trained experts). The multiple-choice loss trains, per block, the trainable expert that
                  drafts longest (ties: the lower expert index, argmax; this matters only with --new-experts > 1, which
                  no paper run uses); the frozen experts are not candidates. With one new expert it therefore trains on
                  every block: the decay-weighted CE (gamma 7).
--mode dflash2  DFlash2's online learning as in Aurora: the whole drafter (the DFlash loss, gamma 7; embeddings and lm_head
                are the target's, frozen) and its path selector (DFlash2's selector CE).

Data (--stream, JSONL, one finished request per line with i, prompt_ids and output_ids; ref_ids when output_ids is absent):
live, the file grows while the server serves, and rank r takes the requests with i % GPUs == r. With --sim-chunk C the
stream is replayed without the server: C requests arrive, ceil(C x --max-uses / (--seqs x GPUs)) steps run, a snapshot is
taken, the next C arrive. Each step every GPU takes --seqs requests: unseen ones first (stream order), then requests drawn
uniformly among those used fewer than --max-uses times; with none left it waits.
Test, then train: before its first training use a request is scored with the current weights (offline AL of the serving
chain at 16 verified tokens) and written to <out>/prequential.r<rank>.jsonl (decode steps per method; tokens = output
tokens). Methods: arbora mode: arbora8 (Arbora with its 8 experts, start path scorer), arbora9 (8 + the new experts, current
path scorer = online), arbora8_cur (8, current path scorer), arbora2 (the frozen drafter + the new experts, current path
scorer), new_alone (the new experts only), arbora1 (the frozen drafter alone, start path scorer), dflash2 (the frozen drafter,
DFlash2's chain); dflash2 mode: dflash2_online (current drafter and path selector), dflash2 (start drafter and path selector).
--test / --other (JSONL with prompt_ids, output_ids[, domain]) are scored the same way by rank 0 every --eval-every snapshots
(0: never) and at the end.

usage: torchrun --nproc-per-node N online_trainer.py --mode arbora|dflash2 --target <Qwen3-8B dir> --stream <jsonl>
         --out <dir> --selector <safetensors> (arbora: --experts <dir> --path-scorer <safetensors>; dflash2: --drafter <dir>)
         [--sim-chunk C | --sync-dir D --reload-url U]
"""
import argparse
import datetime
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../.."))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=("arbora", "dflash2"), required=True)
ap.add_argument("--tree", default=os.environ.get("AURORA_SRC", REPO),
                help="directory holding the torchspec package (default: this repository)")
ap.add_argument("--stream", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--target", required=True, help="local Qwen3-8B directory")
ap.add_argument("--drafter", help="dflash2 mode: the drafter (HF export directory)")
ap.add_argument("--experts", help="arbora mode: the drafter with its 8 Arbora experts (HF export directory)")
ap.add_argument("--path-scorer", help="arbora mode: the trained path scorer (safetensors)")
ap.add_argument("--selector", required=True, help="DFlash2's path selector of the drafter (safetensors)")
ap.add_argument("--new-experts", type=int, default=1)
ap.add_argument("--train-drafter", type=int, default=0,
                help="arbora: also train the drafter (everything but the embeddings, the 8 experts and the historical "
                     "token_router keys) with the DFlash loss on the drafter without experts, as DFlash2's online "
                     "learning does; the new experts' loss also reaches the drafter's weights (the paper's runs)")
ap.add_argument("--scorer-on", choices=("drafter", "new"), default="drafter")
ap.add_argument("--train-scorer", type=int, default=1,
                help="arbora: 0 = the path scorer stays --path-scorer (only the new experts learn)")
ap.add_argument("--lr-draft", type=float, default=1e-3, help="arbora: the new experts; dflash2: the whole drafter")
ap.add_argument("--lr-sel", type=float, default=1e-4, help="the path scorer / the path selector")
ap.add_argument("--lr-drafter", type=float, default=0.0, help="arbora --train-drafter: the drafter (0: --lr-draft)")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--seqs", type=int, default=4)
ap.add_argument("--max-uses", type=int, default=4)
ap.add_argument("--ctx-pad", type=int, default=3584)
ap.add_argument("--limit", type=int, default=0, help="only the first N stream requests")
ap.add_argument("--sim-chunk", type=int, default=0)
ap.add_argument("--sync-sec", type=float, default=120.0)
ap.add_argument("--sync-dir")
ap.add_argument("--reload-url")
ap.add_argument("--save-every", type=int, default=5, help="copy every k-th snapshot to <out>/snap")
ap.add_argument("--test")
ap.add_argument("--other", help="held-out set of the other domains")
ap.add_argument("--eval-every", type=int, default=0)
ap.add_argument("--eval-stride", type=int, default=1, help="score every k-th row of the held-out sets")
ap.add_argument("--score", type=int, default=1, help="score requests before their first use (test, then train)")
ap.add_argument("--score-every", type=int, default=1, help="score only requests with i %% k == 0")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
need = ("experts", "path_scorer") if a.mode == "arbora" else ("drafter",)
missing = [n for n in need if not getattr(a, n)]
if missing:
    ap.error(f"--mode {a.mode} needs " + ", ".join("--" + n.replace("_", "-") for n in missing))

sys.path.insert(0, a.tree)
for p in (HERE, os.path.join(REPO, "arbora", "path_scorer")):
    sys.path.insert(0, p)
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import scorer_common as SC  # noqa: E402
from online_lib import (SEL_KEYS, Features, chain_accepted, chain_steps, load_draft, selector_tables,  # noqa: E402
                        tree_accepted)
from scorer_common import assemble  # noqa: E402
from scorer_common import ce_loss_full as ce_loss  # noqa: E402

dist.init_process_group("nccl", timeout=datetime.timedelta(hours=6))
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(a.seed + rank)
os.makedirs(os.path.join(a.out, "snap"), exist_ok=True)
T0 = time.time()


def log(msg):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- models
target = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
for prm in target.parameters():
    prm.requires_grad_(False)


def load_sel(path, trainable):
    with safe_open(path, "pt") as f:
        ts = [f.get_tensor("candidate_selector." + k).float().to(dev) for k in SEL_KEYS]
    return tuple(torch.nn.Parameter(t) for t in ts) if trainable else tuple(t.to(torch.bfloat16) for t in ts)


if a.mode == "arbora":
    NE = 8
    CKPT = a.experts
    draft, layers, NAMES, ADDED, EXPORT = load_draft(a.experts, target, dev, NE + a.new_experts, a.seed)
    NEW = list(range(NE, NE + a.new_experts))
    SEL = load_sel(a.path_scorer, True)                     # trained: the path scorer
    SEL0 = load_sel(a.path_scorer, False)                   # the start path scorer (Arbora that does not learn)
    CESEL = load_sel(a.selector, False)                     # DFlash2's path selector (the DFlash2 chain reference)
    for n, p in draft.named_parameters():
        p.requires_grad_(n in ADDED or bool(a.train_drafter and n != "embed_tokens.weight" and ".specialists." not in n
                                           and ".token_router." not in n))
    draft_fz = draft
    if a.train_drafter:                                     # the start drafter and experts (Arbora that does not learn)
        draft_fz = load_draft(a.experts, target, dev, NE + a.new_experts, a.seed)[0].eval()
        for p in draft_fz.parameters():
            p.requires_grad_(False)
else:
    CKPT = a.drafter
    draft, layers, NAMES, ADDED, EXPORT = load_draft(a.drafter, target, dev)
    SEL = load_sel(a.selector, True)
    SEL0 = load_sel(a.selector, False)
    draft0 = load_draft(a.drafter, target, dev)[0]          # the start drafter (DFlash2 that does not learn)
    draft0.eval()
    for p in draft0.parameters():
        p.requires_grad_(False)
    draft.embed_tokens.weight.requires_grad_(False)
TRAIN_NAMES = [n for n, p in draft.named_parameters() if p.requires_grad]
DRAFT_PARAMS = [p for n, p in draft.named_parameters() if p.requires_grad]
MASTER = [torch.nn.Parameter(p.detach().float()) for p in DRAFT_PARAMS]
assert all(n in NAMES for n in TRAIN_NAMES)
FX = Features(target, layers, a.ctx_pad, dev)
log(f"mode {a.mode}: drafter {sum(p.numel() for p in DRAFT_PARAMS):,} trainable parameters, "
    f"{'path scorer' if a.mode == 'arbora' else 'path selector'} {sum(p.numel() for p in SEL):,}")
RUN = {"name": "online", "loss": "tree", "nodes": [16], "temperature": 1.0, "ce_weight": 0.1}


def cur_sel():
    return tuple(p.detach().to(torch.bfloat16) for p in SEL)


# ---------------------------------------------------------------- data
class Stream:
    def __init__(self):
        self.f = open(a.stream)
        self.tail = ""
        self.unseen, self.pool = deque(), []
        self.n_in = self.n_skip = 0
        self.sim_rows = []
        if a.sim_chunk:
            for line in self.f:
                r = json.loads(line)
                if a.limit and r["i"] >= a.limit:
                    break
                self.sim_rows.append(r)
            self.sim_next = 0

    def _accept(self, r):
        if a.limit and r["i"] >= a.limit:
            return
        if r["i"] % world != rank:
            return
        o = r.get("output_ids") or r["ref_ids"]
        p = r["prompt_ids"]
        self.n_in += 1
        if len(o) < 2 or len(p) + len(o) > a.ctx_pad or len(o) - 1 > 512:
            self.n_skip += 1
            return
        self.unseen.append({"i": r["i"], "p": p, "o": o, "uses": 0})

    def release(self, n):
        """sim: the next n stream requests arrive; returns False at the end of the stream."""
        if self.sim_next >= len(self.sim_rows):
            return False
        for r in self.sim_rows[self.sim_next: self.sim_next + n]:
            self._accept(r)
        self.sim_next += n
        return True

    def poll(self):
        """Live: read the complete lines appended since the last poll. On shared storage a line can be visible before all
        of its bytes are, so a line that does not parse stops this poll and is read again from its start on the next."""
        if a.sim_chunk:
            return
        if not hasattr(self, "pos"):
            self.f = open(a.stream, "rb")
            self.pos = 0
        self.f.seek(self.pos)
        data = self.f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        start = 0
        while start <= end:
            stop = data.index(b"\n", start)
            line = data[start:stop]
            if line.strip():
                try:
                    r = json.loads(line)
                except ValueError:
                    fails = self.bad.get(self.pos + start, 0) + 1 if hasattr(self, "bad") else 1
                    self.bad = {self.pos + start: fails}
                    if fails < 60:                               # about a minute of polls, then skip the line
                        break
                    print(f"rank {rank}: skipping an unreadable stream line at byte {self.pos + start}", flush=True)
                    start = stop + 1
                    continue
                self._accept(r)
            start = stop + 1
        self.pos += start

    def pick(self, n):
        """Unseen requests first, then uniform among those used fewer than --max-uses times (lazily dropped)."""
        batch, ids = [], set()
        while len(batch) < n and self.unseen:
            r = self.unseen.popleft()
            batch.append(r)
            ids.add(r["i"])
        tries = 0
        while len(batch) < n and self.pool and tries < 8 * n:
            tries += 1
            j = random.randrange(len(self.pool))
            r = self.pool[j]
            if r["uses"] >= a.max_uses:
                self.pool[j] = self.pool[-1]
                self.pool.pop()
                continue
            if r["i"] not in ids:
                batch.append(r)
                ids.add(r["i"])
        for r in batch:
            if r["uses"] == 0 and a.max_uses > 1:
                self.pool.append(r)
            r["uses"] += 1
        return batch


S = Stream()
PREQ = open(os.path.join(a.out, f"prequential.r{rank}.jsonl"), "a")


# ---------------------------------------------------------------- one request
@torch.no_grad()
def score_arbora(s, f0, fnew, sel):
    """Offline accepted tokens per anchor of every arbora-mode method; f0 / fnew: heads of the drafter without experts
    and of the new experts (current weights)."""
    ref = s["ref"]
    fx = []
    ctx = draft.extract_context_feature(s["hs"])
    for e in range(NE):
        fx.append(FX.heads(FX.draft(draft, s, force=e, ctx=ctx), s)[0])
    fz, f0z = fx, f0
    if draft_fz is not draft:                              # --train-drafter: the frozen references on the start drafter
        ctz = draft_fz.extract_context_feature(s["hs"])
        fz = [FX.heads(FX.draft(draft_fz, s, force=e, ctx=ctz), s)[0] for e in range(NE)]
        f0z = FX.heads(FX.draft(draft_fz, s, off=True, ctx=ctz), s)[0]
    acc = {"arbora8": tree_accepted([selector_tables(f, SEL0) for f in fz], ref),
           "arbora8_cur": tree_accepted([selector_tables(f, sel) for f in fx], ref),
           "arbora9": tree_accepted([selector_tables(f, sel) for f in fx + fnew], ref),
           "arbora2": tree_accepted([selector_tables(f, sel) for f in [f0] + fnew], ref)}
    if fnew:  # --new-experts 0 has no new experts
        acc["new_alone"] = tree_accepted([selector_tables(f, sel) for f in fnew], ref)
    acc["arbora1"] = tree_accepted([selector_tables(f0z, SEL0)], ref)
    acc["dflash2"] = chain_accepted(*selector_tables(f0z, CESEL), ref)
    return acc


def move_grads():
    """Add the bf16 drafter gradients of one backward to the fp32 master gradients."""
    for p, m in zip(DRAFT_PARAMS, MASTER):
        if p.grad is not None:
            g = p.grad.float()
            m.grad = g if m.grad is None else m.grad.add_(g)
            p.grad = None


def step(batch):
    """Backward of this rank's batch one request at a time (each request weighted 1 / len(batch), gradients summed in
    fp32); records the first-use scores. Returns the mean draft loss, the mean selector loss and the records."""
    n = len(batch)
    parts, records, l_draft_sum, l_sel_sum = [], [], 0.0, 0.0
    sel = cur_sel()
    for r in batch:
        s = FX.sequence(r["p"] + r["o"], len(r["p"]), len(r["o"]))
        first = r["uses"] == 1 and a.score and r["i"] % a.score_every == 0
        if a.mode == "arbora":
            if a.train_drafter:                                  # the drafter itself, as DFlash2's online learning;
                f0, n0, d0 = FX.heads(FX.draft(draft, s, off=True), s, ce=True)   # its own backward, so only one
                l_d0 = n0 / d0.clamp_min(1e-6)                    # full-vocabulary graph is alive at a time
                (l_d0 / n).backward()
                move_grads()
                l_draft_sum += l_d0.item()
                f0 = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in f0.items()}
                ctx = draft.extract_context_feature(s["hs"])
            with torch.no_grad():
                if not a.train_drafter:
                    ctx = draft.extract_context_feature(s["hs"])
                    if (a.train_scorer and a.scorer_on == "drafter") or first or not NEW:
                        f0 = FX.heads(FX.draft(draft, s, off=True, ctx=ctx), s)[0]
                if len(NEW) > 1:                                 # the multiple-choice loss among the new experts
                    runs = []
                    for e in NEW:
                        fe = FX.heads(FX.draft(draft, s, force=e, ctx=ctx), s)[0]
                        runs.append(fe["cand"][..., 0].eq(fe["ref"]).long().cumprod(-1).sum(-1))
                    win = torch.stack(runs, -1).argmax(-1)
                    force = torch.full((s["nb"],), -1, dtype=torch.long, device=dev)
                    force[: s["na"]] = torch.tensor(NEW, device=dev)[win]
                elif NEW:
                    force = NEW[0]
            if NEW:                                              # --new-experts 0: only the path scorer learns
                fn, n_, d_ = FX.heads(FX.draft(draft, s, force=force, ctx=ctx), s, ce=True)
                l_d = n_ / d_.clamp_min(1e-6)
                (l_d / n).backward()
                move_grads()
                l_draft_sum += l_d.item()
                fn_det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in fn.items()}
                del fn
            if a.train_scorer:
                parts.append(f0 if a.scorer_on == "drafter" or not NEW else fn_det)
            if first:
                fnew = [fn_det] if len(NEW) == 1 else [
                    FX.heads(FX.draft(draft, s, force=e, ctx=ctx.detach()).detach(), s)[0] for e in NEW]
                acc = score_arbora(s, f0, fnew, sel)
        else:
            hid = FX.draft(draft, s)
            f, n_, d_ = FX.heads(hid, s, ce=True)
            l_d = n_ / d_.clamp_min(1e-6)
            dd = assemble([f])
            proj = SC.tables(SEL, dd, torch.arange(dd["cand"].shape[0], device=dev))[2]
            l_c = ce_loss(SEL, dd, proj)
            ((l_d + l_c) / n).backward()
            move_grads()
            l_draft_sum += l_d.item()
            l_sel_sum += l_c.item()
            fd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in f.items()}
            del f, dd, proj, hid
            if first:
                with torch.no_grad():
                    f0 = FX.heads(FX.draft(draft0, s), s)[0]
                    acc = {"dflash2_online": chain_accepted(*selector_tables(fd, sel), s["ref"]),
                           "dflash2": chain_accepted(*selector_tables(f0, SEL0), s["ref"])}
        if first:
            records.append({"i": r["i"], "n_out": s["n_out"], "v": VERSION, "step": STEP,
                            "steps": {k: chain_steps(v, s["n_out"]) for k, v in acc.items()}})
    if a.mode == "arbora" and a.train_scorer:                    # the path scorer on the batch's frozen candidates
        d = assemble(parts)
        first_t, trans, proj, succ, unary = SC.tables(SEL, d, torch.arange(d["cand"].shape[0], device=dev))
        per, _ = SC.tree_losses(RUN, first_t, trans, d["tidx"], d["depth"])
        l_sel = per.mean() + RUN["ce_weight"] * ce_loss(SEL, d, proj)
        l_sel.backward()
        l_sel_sum = l_sel.item() * n
    return l_draft_sum / n, l_sel_sum / n, records


# ---------------------------------------------------------------- held-out sets
def load_set(path):
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if len(r["output_ids"]) >= 2 and len(r["prompt_ids"]) + len(r["output_ids"]) <= a.ctx_pad]
    return rows[:: a.eval_stride]


@torch.no_grad()
def evaluate(rows):
    sel = cur_sel()
    tok, steps, dom = 0, {}, {}
    draft.eval()
    for r in rows:
        s = FX.sequence(r["prompt_ids"] + r["output_ids"], len(r["prompt_ids"]), len(r["output_ids"]))
        if a.mode == "arbora":
            ctx = draft.extract_context_feature(s["hs"])
            f0 = FX.heads(FX.draft(draft, s, off=True, ctx=ctx), s)[0]
            fnew = [FX.heads(FX.draft(draft, s, force=e, ctx=ctx), s)[0] for e in NEW]
            acc = score_arbora(s, f0, fnew, sel)
        else:
            f = FX.heads(FX.draft(draft, s), s)[0]
            f0 = FX.heads(FX.draft(draft0, s), s)[0]
            acc = {"dflash2_online": chain_accepted(*selector_tables(f, sel), s["ref"]),
                   "dflash2": chain_accepted(*selector_tables(f0, SEL0), s["ref"])}
        n = s["n_out"]
        tok += n
        dk = r.get("domain", "all")
        dom.setdefault(dk, [0, {}])
        dom[dk][0] += n
        for k, v in acc.items():
            st = chain_steps(v, n)
            steps[k] = steps.get(k, 0) + st
            dom[dk][1][k] = dom[dk][1].get(k, 0) + st
    draft.train()
    res = {k: tok / v for k, v in steps.items()}
    if len(dom) > 1:
        res["by_domain"] = {dk: {k: t / v for k, v in st.items()} for dk, (t, st) in dom.items()}
    return res


TEST = load_set(a.test) if (a.test and rank == 0) else None
OTHER = load_set(a.other) if (a.other and rank == 0) else None


def run_evals(tag):
    if rank != 0:
        return None
    out = {"tag": tag, "version": VERSION, "step": STEP, "seen": SEEN, "sec": round(time.time() - T0, 1)}
    for name, rows in (("test", TEST), ("other", OTHER)):
        if rows:
            t = time.time()
            out[name] = evaluate(rows)
            out[name + "_sec"] = round(time.time() - t, 1)
    with open(os.path.join(a.out, "evals.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    log(f"eval {tag}: " + json.dumps({k: v for k, v in out.items() if k in ("test", "other")}))
    return out


# ---------------------------------------------------------------- snapshots
def save_snapshot(d, full=False):
    """Trainable weights in export names (bf16) + the path scorer / path selector; full: the whole draft export (the
    server's starting checkpoint). File names are the ones the server's arbora_online reload reads."""
    os.makedirs(d, exist_ok=True)
    if full:
        full_sd = {k: v.contiguous() for k, v in EXPORT.items()}
        for k, t in zip(SEL_KEYS, SEL):                       # the server reads the path scorer from the drafter file
            if "candidate_selector." + k in full_sd:
                full_sd["candidate_selector." + k] = t.detach().to(full_sd["candidate_selector." + k].dtype).cpu().contiguous()
        save_file(full_sd, os.path.join(d, "model.safetensors"))
        cfg = json.load(open(os.path.join(CKPT, "config.json")))
        if a.mode == "arbora":
            cfg["num_specialists"] = cfg["num_experts"] = NE + len(NEW)
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)
        if os.path.exists(os.path.join(CKPT, "export_manifest.json")):
            shutil.copyfile(os.path.join(CKPT, "export_manifest.json"), os.path.join(d, "export_manifest.json"))
    else:
        sd = {NAMES[n]: m.detach().to(torch.bfloat16).cpu().contiguous() for n, m in zip(TRAIN_NAMES, MASTER)}
        if a.mode == "arbora":
            ex = {k: v for k, v in sd.items() if ".specialists." in k}
            if ex:
                save_file(ex, os.path.join(d, "experts.safetensors"))
            if len(ex) < len(sd):                                # --train-drafter: the drafter without its experts
                save_file({k: v for k, v in sd.items() if k not in ex}, os.path.join(d, "shared.safetensors"))
        else:
            save_file(sd, os.path.join(d, "model.safetensors"))
    if full or a.mode != "arbora" or a.train_scorer:          # a frozen path scorer is not written again
        save_file({"candidate_selector." + k: p.detach().to(torch.bfloat16).cpu().contiguous() for k, p in zip(SEL_KEYS, SEL)},
                  os.path.join(d, "selector.safetensors"))


def sync():
    """A new weight version: rank 0 writes it (live: to --sync-dir, then POSTs --reload-url); every --save-every-th is
    kept in <out>/snap."""
    global VERSION
    VERSION += 1
    if rank != 0:
        return
    rec = {"version": VERSION, "step": STEP, "seen": SEEN, "sec": round(time.time() - T0, 1)}
    t = time.time()
    if a.sync_dir:
        d = os.path.join(a.sync_dir, f"v{VERSION}")
        save_snapshot(d)
        rec["write_sec"] = round(time.time() - t, 2)
        if a.reload_url:
            body = json.dumps({"model_path": d, "load_format": "arbora_online",
                               "flush_cache": False, "weight_version": f"v{VERSION}"}).encode()
            req = urllib.request.Request(a.reload_url, data=body, headers={"Content-Type": "application/json"})
            t1 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    rec["reload"] = json.loads(resp.read().decode() or "{}")
            except Exception as exc:                                # the server keeps serving the previous version
                rec["reload_error"] = f"{type(exc).__name__}: {exc}"
            rec["reload_sec"] = round(time.time() - t1, 2)
        for old in sorted(os.listdir(a.sync_dir), key=lambda x: int(x[1:]) if x[1:].isdigit() else -1)[:-2]:
            if old.startswith("v") and old[1:].isdigit() and old != "v0":   # v0: the server's start checkpoint
                shutil.rmtree(os.path.join(a.sync_dir, old), ignore_errors=True)
    if VERSION % a.save_every == 0:
        save_snapshot(os.path.join(a.out, "snap", f"v{VERSION}"))
    with open(os.path.join(a.out, "versions.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- train
TRAIN_SEL = a.mode != "arbora" or bool(a.train_scorer)
groups = [{"params": [m for n, m in zip(TRAIN_NAMES, MASTER) if a.mode != "arbora" or n in ADDED],
           "weight_decay": 0.0, "lr": a.lr_draft},
          {"params": list(SEL) if TRAIN_SEL else [], "weight_decay": 0.01, "lr": a.lr_sel}]
if a.mode == "arbora" and a.train_drafter:
    groups.append({"params": [m for n, m in zip(TRAIN_NAMES, MASTER) if n not in ADDED], "weight_decay": 0.0,
                   "lr": a.lr_drafter or a.lr_draft})
opt = torch.optim.AdamW([g for g in groups if g["params"]])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
VERSION, STEP, SEEN = 0, 0, 0
if rank == 0:
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    if a.sync_dir:
        save_snapshot(os.path.join(a.sync_dir, "v0"), full=True)     # the server starts from v0
        open(os.path.join(a.sync_dir, "v0", "READY"), "w").close()
if a.eval_every and (a.test or a.other):
    run_evals("start")
dist.barrier()
draft.train()
steps_left = 0
last_sync, last_sync_step = time.time(), 0
while True:
    if a.sim_chunk:
        if steps_left == 0:
            if STEP > 0:
                sync()
                if a.eval_every and VERSION % a.eval_every == 0:
                    run_evals(f"v{VERSION}")
                dist.barrier()
            if not S.release(a.sim_chunk):
                break
            steps_left = math.ceil(a.sim_chunk * a.max_uses / (a.seqs * world))
    else:
        S.poll()
        flag = torch.tensor([float(rank == 0 and time.time() - last_sync >= a.sync_sec and STEP > last_sync_step),
                             float(os.path.exists(a.stream + ".done"))], device=dev)
        dist.broadcast(flag, 0)
        if flag[1].item():                                           # live: the stream is over, the server is idle
            break
        if flag[0].item():
            sync()
            last_sync, last_sync_step = time.time(), STEP
    batch = S.pick(a.seqs)
    have = torch.tensor([float(len(batch) > 0), float(sum(r["uses"] == 1 for r in batch))], device=dev)
    dist.all_reduce(have)
    if have[0].item() == 0:
        if a.sim_chunk:
            steps_left = 0
            continue
        time.sleep(1.0)
        continue
    for m in MASTER:
        m.grad = None
    for p in SEL:
        p.grad = None
    records = []
    if batch:
        l_draft, l_sel, records = step(batch)
    scale = 1.0 / have[0].item()
    for m in MASTER:
        g = m.grad if m.grad is not None else torch.zeros_like(m)
        dist.all_reduce(g)
        m.grad = g * scale
    for p in (SEL if TRAIN_SEL else ()):
        if p.grad is None or not batch:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad)
        p.grad.mul_(scale)
    opt.step()
    sched.step()
    with torch.no_grad():
        for p, m in zip(DRAFT_PARAMS, MASTER):
            p.copy_(m)
    STEP += 1
    SEEN += int(have[1].item())
    steps_left = max(0, steps_left - 1)
    for rec in records:
        PREQ.write(json.dumps(rec) + "\n")
    PREQ.flush()
    if STEP % 20 == 0 and batch:
        log(f"step {STEP}: seen {SEEN}, pool {len(S.pool)}, unseen {len(S.unseen)}, skipped {S.n_skip}/{S.n_in}; "
            f"loss draft {l_draft:.4f} sel {l_sel:.4f}; {time.time() - T0:.0f} s")
if not a.sim_chunk:
    sync()
if (a.test or a.other) and not (a.eval_every and VERSION % a.eval_every == 0):
    run_evals("end")
dist.barrier()
log(f"done: {STEP} steps, {SEEN} requests, {VERSION} versions")
dist.destroy_process_group()
