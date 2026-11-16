"""Shared pieces of the path-scorer trainers: cached inputs, scores, objectives and the offline AL.

The drafter is frozen, so for every anchor the draft hidden states, the 16 candidates per position and their draft
logits do not change; only the path scorer's scores do. The path scorer has a predecessor codebook A and a successor
codebook B (vocab x 256 each) and a hidden projection W (256 x hidden). With h_i the draft hidden state of position i
(the row the lm_head reads) and z_i(c) the draft logit of candidate c:
    s_i(p, c) = z_i(c) + <A[p] * W h_i, B[c]>,   pi_i(. | p) = softmax of s_i over the 16 candidates,
    S_k = sum_{i <= k} log pi_i(x_i | x_{i-1}).
The tree search and the per-prefix thresholds are tree_loss.py, the same functions as torchspec/models/ops/selector_tree.py.

Cached inputs: one npz per request with output_ids [O], anchor [T], cand [T, 15, 16], unary [T, 15, 16] and either
hid [T, 15, H] fp16 or hid_i8 [T, 15, H] int8 with hid_scale [T, 15, H / 128] (one scale per 128 elements). Anchor t
of a request has the target path output_ids[t + 1 : t + 16].
"""
import os

import numpy as np
import torch
from torch.nn import functional

from tree_loss import selector_tree_search as search
from tree_loss import selector_tree_thresholds as thresholds

CAPS = (8, 16, 32, 64)
G = 15  # drafted positions per block (block 16)
K = 16  # candidates per position
KEYS = ("predecessor_codebook", "successor_codebook", "hidden_projection.weight")
REQUEST_PREFIXES = ("eval_", "train_")


def request_files(dirs):
    """Request files of one or more comma-separated dump directories, sorted."""
    return sorted(os.path.join(d, f) for d in dirs.split(",") for f in os.listdir(d)
                  if f.startswith(REQUEST_PREFIXES) and f.endswith(".npz"))


def build(files, dev):
    """Concatenated anchors of the request files; per request the slice of its anchors and its output length."""
    hid, cand, unary, anchor, ref, reqs = [], [], [], [], [], []
    n = 0
    for f in files:
        z = np.load(f)
        o = z["output_ids"].astype(np.int64)
        T = z["cand"].shape[0]
        r = np.full((T, G), -1, np.int64)
        for t in range(T):
            seg = o[t + 1: t + 1 + G]
            r[t, :len(seg)] = seg
        if "hid_i8" in z:   # int8, one scale per 128 elements
            h = torch.from_numpy(z["hid_i8"]).to(dev).float().view(T, G, -1, 128)
            h = (h * torch.from_numpy(z["hid_scale"]).to(dev).float().unsqueeze(-1)).flatten(-2).to(torch.float16)
        else:
            h = torch.from_numpy(z["hid"]).to(dev)
        hid.append(h)
        cand.append(torch.from_numpy(z["cand"].astype(np.int64)))
        unary.append(torch.from_numpy(z["unary"].astype(np.float32)))
        anchor.append(torch.from_numpy(z["anchor"].astype(np.int64)))
        ref.append(torch.from_numpy(r))
        reqs.append((n, T, len(o)))
        n += T
    d = {"hid": torch.cat(hid), "cand": torch.cat(cand).to(dev), "unary": torch.cat(unary).to(dev),
         "anchor": torch.cat(anchor).to(dev), "ref": torch.cat(ref).to(dev), "reqs": reqs, "files": len(files)}
    return derive(d)


def derive(d):
    """Target indices, usable depth and CE predecessors from cand / ref / anchor."""
    match = d["cand"].eq(d["ref"].unsqueeze(-1)) & d["ref"].ge(0).unsqueeze(-1)
    d["found"] = match.any(-1)                                         # correct token among the 16 candidates
    d["tidx"] = match.to(torch.int64).argmax(-1)
    d["depth"] = d["found"].to(torch.int64).cumprod(-1).sum(-1)       # leading positions usable for the tree
    # predecessor of position i for the CE: the anchor, then the correct previous token
    d["pred"] = torch.cat([d["anchor"][:, None], d["ref"][:, :-1]], 1)
    return d


def assemble(parts):
    """Concatenate per-sequence features (online trainer) and add the derived fields of build()."""
    d = {k: torch.cat([p[k] for p in parts]) for k in ("hid", "cand", "unary", "utgt", "anchor", "ref")}
    reqs, n = [], 0
    for p in parts:
        T = p["cand"].shape[0]
        reqs.append((n, T, p["n_out"]))
        n += T
    d["reqs"], d["files"] = reqs, len(parts)
    return derive(d)


def tables(P, d, idx):
    """first [B, K] = log pi_1(. | anchor), trans [B, G - 1, K, K] = log pi_{i+1}(c | p), CE logits [B, G, K]."""
    A, Bc, W = P
    cand = d["cand"][idx]
    proj = d["hid"][idx].float() @ W.T                                     # [B, G, r]
    succ = Bc[cand]                                                        # [B, G, K, r]
    unary = d["unary"][idx]
    first = unary[:, 0] + torch.einsum("br,bkr->bk", A[d["anchor"][idx]] * proj[:, 0], succ[:, 0])
    parents = A[cand[:, :-1]] * proj[:, 1:].unsqueeze(-2)
    trans = unary[:, 1:].unsqueeze(-2) + torch.einsum("bgpr,bgcr->bgpc", parents, succ[:, 1:])
    return first.log_softmax(-1), trans.log_softmax(-1), proj, succ, unary


def ce_loss(P, d, idx, proj, succ, unary):
    """DFlash2 selector CE over the 16 candidates, predecessor = the correct previous token, weight exp(-(i - 1) / 7);
    a correct token outside the 16 candidates is skipped (cached inputs hold only the 16 candidates)."""
    A = P[0]
    pred = d["pred"][idx]
    ok = d["found"][idx] & pred.ge(0)
    logits = unary + torch.einsum("bgr,bgcr->bgc", A[pred.clamp_min(0)] * proj, succ)
    ce = functional.cross_entropy(logits.flatten(0, 1), d["tidx"][idx].flatten(), reduction="none").view_as(ok)
    w = torch.exp(-torch.arange(G, device=ce.device, dtype=ce.dtype) / 7.0)
    return (ce * w * ok).sum() / ok.sum().clamp_min(1)


def ce_loss_full(P, d, proj):
    """DFlash2 selector CE with a correct token outside the 16 candidates swapped into the 16th slot, with its draft
    logit (upstream selector_training_candidates); needs d["utgt"], the draft logit of the correct token."""
    A, Bc, _ = P
    ref, pred = d["ref"], d["pred"]
    ok = ref.ge(0) & pred.ge(0)
    swap = ok & ~d["found"]
    cand = d["cand"].clone()
    cand[..., -1] = torch.where(swap, ref, cand[..., -1])
    unary = d["unary"].clone()
    unary[..., -1] = torch.where(swap, d["utgt"], unary[..., -1])
    tidx = torch.where(d["found"], d["tidx"], K - 1)
    logits = unary + torch.einsum("bgr,bgcr->bgc", A[pred.clamp_min(0)] * proj, Bc[cand])
    ce = functional.cross_entropy(logits.flatten(0, 1), tidx.flatten(), reduction="none").view_as(ok)
    w = torch.exp(-torch.arange(G, device=ce.device, dtype=ce.dtype) / 7.0)
    return (ce * w * ok).sum() / ok.sum().clamp_min(1)


def prefix_scores(first, trans, tidx):
    top_k = first.shape[-1]
    rows = trans.gather(2, tidx[:, :-1, None, None].expand(-1, -1, 1, top_k)).squeeze(2)
    edges = torch.cat([first.gather(-1, tidx[:, :1]), rows.gather(-1, tidx[:, 1:, None]).squeeze(-1)], -1)
    return edges.cumsum(-1)                                                # S_k, k = 1..G


def tree_losses(run, first, trans, tidx, depth):
    """Per-block loss of run["loss"], averaged over run["nodes"], and accepted prefixes at the largest N.

    tree      the paper's loss: -sum_k log sigmoid((S_k - tau_k) / T), tau_k the per-prefix threshold
    boundary  the same terms only up to the first target prefix outside the tree
    smooth    -sum_k sigmoid((S_k - tau_k) / T)
    blockers  -sum_k log [e^{S_k/T} / (e^{S_k/T} + sum_b e^{S_b/T})] over the prefixes b that block x_{1:k}
    """
    nodes = run["nodes"]
    T = run["temperature"]
    scores, branch, best, accepted = search(first, trans, max(nodes), tidx, depth)
    S = prefix_scores(first, trans, tidx)
    ks = torch.arange(G, device=S.device)
    total = 0.0
    for N in nodes:
        tau, counted = thresholds(scores, branch, best, N, G)
        usable = ks.lt(depth.unsqueeze(-1)) & counted
        margin = (S - tau) / T
        if run["loss"] == "tree":
            per = -functional.logsigmoid(margin) * usable
        elif run["loss"] == "boundary":
            inside = (S > tau) & usable
            acc = inside.to(torch.int64).cumprod(-1).sum(-1)
            per = -functional.logsigmoid(margin) * (usable & ks.le(acc.unsqueeze(-1)))
        elif run["loss"] == "smooth":
            per = -torch.sigmoid(margin) * usable
        elif run["loss"] == "blockers":
            per = []
            for k in range(1, G + 1):
                comp = torch.where(branch.le(k), scores, scores.new_tensor(float("-inf")))
                vals = comp.sort(-1, descending=True).values[:, max(N - k, 1) - 1:]
                sk = S[:, k - 1:k]
                pos = torch.arange(vals.shape[1], device=vals.device)
                block = torch.isfinite(vals) & (pos.eq(0) | vals.gt(sk.detach()))
                lse = torch.logsumexp(torch.cat([sk, vals.masked_fill(~block, float("-inf"))], -1) / T, -1)
                per.append(lse - sk.squeeze(-1) / T)
            per = torch.stack(per, -1) * usable
        else:
            raise ValueError(run["loss"])
        total = total + per.sum(-1)
    return total / len(nodes), accepted


@torch.no_grad()
def evaluate(P, d, chunk=4096):
    """Offline AL of the scorer-built tree ("selector") and of the DFlash2 chain (the scorer's greedy walk) at
    N = 8 / 16 / 32 / 64, with the weights rounded to bf16 as served. AL = output tokens / decoding steps, replayed
    per request: a step at anchor b accepts min(accepted, remaining) tokens plus one."""
    Pq = tuple(p.detach().to(torch.bfloat16).float() for p in P)
    n = d["cand"].shape[0]
    acc = {("selector", N): torch.empty(n, dtype=torch.int64, device=d["cand"].device) for N in CAPS}
    acc.update({("dflash2", N): None for N in CAPS})
    lead_all = torch.empty(n, dtype=torch.int64, device=d["cand"].device)
    for s in range(0, n, chunk):
        idx = torch.arange(s, min(n, s + chunk), device=d["cand"].device)
        first, trans, *_ = tables(Pq, d, idx)
        tidx, depth = d["tidx"][idx], d["depth"][idx]
        for N in CAPS:
            acc[("selector", N)][idx] = search(first, trans, N, tidx, depth)[3]
        cur = first.argmax(-1)
        walk = [cur]
        for g in range(1, G):
            cur = trans[:, g - 1].gather(1, cur[:, None, None].expand(-1, 1, trans.shape[-1])).squeeze(1).argmax(-1)
            walk.append(cur)
        tok = d["cand"][idx].gather(-1, torch.stack(walk, 1).unsqueeze(-1)).squeeze(-1)
        lead_all[idx] = tok.eq(d["ref"][idx]).to(torch.int64).cumprod(-1).sum(-1)
    for N in CAPS:
        acc[("dflash2", N)] = lead_all.clamp_max(N - 1)
    acc = {k: v.cpu().numpy() for k, v in acc.items()}
    res = {}
    for v in ("selector", "dflash2"):
        res[v] = {}
        for N in CAPS:
            a = acc[(v, N)]
            tok, steps = 0, 0
            for start, T, n_out in d["reqs"]:
                b = 0
                while b < n_out - 1:
                    rem = n_out - 2 - b
                    r = int(min(a[start + b], G, rem)) if b < T else 0
                    b += r + 1
                    steps += 1
                tok += n_out
            res[v][N] = tok / steps
    return res


def save_scorer(P, path):
    """bf16 safetensors with the three candidate_selector tensors."""
    from safetensors.torch import save_file

    save_file({"candidate_selector." + k: p.detach().to(torch.bfloat16).cpu().contiguous() for k, p in zip(KEYS, P)},
              path)


def load_scorer(path, dev, prefix="candidate_selector."):
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        return tuple(f.get_tensor(prefix + k).float().to(dev) for k in KEYS)


def al(r):
    return {N: round(r["selector"][N], 4) for N in CAPS}
