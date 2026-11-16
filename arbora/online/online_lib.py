"""Shared pieces of the online trainer: target features (HF Qwen3-8B, forward hooks on the drafter's target layers), the draft
over every anchor of the output, the drafters' top-16 heads, and the offline AL of the serving chain: DFlash2's chain (the
path selector's greedy walk) and the path-scorer tree of one or several drafters merged as the server merges them (each
drafter's own N - 1 best prefixes, equal prefixes' scores log-sum-exp'ed, the N - 1 best merged prefixes)."""
import json
import os

import torch
import torch.nn.functional as F

BLOCK, MASK_ID, G, K = 16, 151669, 15, 16
RENAMES = {"fc.weight": "context_proj.weight", "hidden_norm.weight": "context_norm.weight",
           "norm.weight": "final_norm.weight"}
SEL_KEYS = ("predecessor_codebook", "successor_codebook", "hidden_projection.weight")
NB_BUCKETS = (32, 64, 128, 256, 512)
MUL = 1000003


def nb_bucket(na):
    for nb in NB_BUCKETS:
        if na <= nb:
            return nb
    raise ValueError(f"{na} anchors > {NB_BUCKETS[-1]}")


class Features:
    """Target hooks and draft forwards over every anchor of one sequence (prompt P tokens + output O tokens)."""

    def __init__(self, target, layers, ctx_pad, dev):
        from torchspec.models.dflash import _create_dflash_mask_mod
        from torchspec.models.ops.flex_attention import compile_friendly_create_block_mask
        from torchspec.models.ops.masked_flash_attention import DFlashAttentionMask
        import torchspec.models.draft.token_level_moe as tlm
        self._mm, self._bm, self._mask, self.tlm = (_create_dflash_mask_mod, compile_friendly_create_block_mask,
                                                    DFlashAttentionMask, tlm)
        self.target, self.layers, self.ctx_pad, self.dev = target, tuple(layers), ctx_pad, dev
        self.lm_w = target.lm_head.weight
        self.ar = torch.arange(BLOCK, device=dev)
        self.feats = {}
        for k in self.layers:
            target.model.layers[k].register_forward_hook(
                lambda mod, i, o, k=k: self.feats.__setitem__(k, o[0] if isinstance(o, tuple) else o))

    @torch.no_grad()
    def sequence(self, ids, P, O):
        """Target features and the anchor layout of one sequence; returns a dict reused by every draft forward."""
        t = torch.tensor(ids, device=self.dev)
        self.feats.clear()
        self.target.model(input_ids=t[None], use_cache=False)
        hs = [F.pad(self.feats[k][0], (0, 0, 0, self.ctx_pad - len(ids)))[None] for k in self.layers]
        self.feats.clear()
        na = O - 1
        nb = nb_bucket(na)
        anchors = torch.zeros(1, nb, dtype=torch.long, device=self.dev)
        anchors[0, :na] = torch.arange(P, P + na, device=self.dev)
        keep = torch.zeros(1, nb, dtype=torch.bool, device=self.dev)
        keep[0, :na] = True
        noise = torch.full((1, nb * BLOCK), MASK_ID, dtype=torch.long, device=self.dev)
        noise[0, torch.arange(na, device=self.dev) * BLOCK] = t[P: P + na]
        mm = self._mm(anchors, keep, self.ctx_pad, BLOCK, safe_invalid_rows=True)
        bm = self._bm(mask_mod=mm, B=1, H=None, Q_LEN=nb * BLOCK, KV_LEN=self.ctx_pad + nb * BLOCK, device=self.dev)
        attn = self._mask(block_mask=bm, anchor_positions=anchors, block_keep_mask=keep, ctx_len=self.ctx_pad,
                          block_size=BLOCK)
        o = t[P:]
        pos = torch.arange(na, device=self.dev)[:, None] + torch.arange(1, BLOCK, device=self.dev)[None]
        ref = torch.where(pos < O, o[pos.clamp(max=O - 1)], torch.full_like(pos, -1))
        return {"hs": hs, "na": na, "nb": nb, "anchors": anchors, "keep": keep, "noise": noise, "attn": attn,
                "ref": ref, "anchor_tok": o[:na].clone(), "n_out": O}

    def draft(self, model, s, *, force=None, off=False, ctx=None):
        """Draft hidden rows [na, 15, H] (after the final norm). force: expert index at weight 1 in every layer;
        off: experts off (the drafter without experts). Gradients follow the caller's grad mode."""
        tlm = self.tlm
        tlm.FORCE_EXPERT[0], tlm.SPECIALISTS_OFF[0] = force, off
        try:
            if ctx is None:
                ctx = model.extract_context_feature(s["hs"])
            out = model(draft_input_ids=None, context_feature=ctx,
                        draft_position_ids=(s["anchors"][:, :, None] + self.ar).view(1, -1),
                        context_position_ids=torch.arange(self.ctx_pad, device=self.dev)[None], block_mask=s["attn"],
                        noise_embedding=model.embed_tokens(s["noise"]),
                        dispatch_mask=tlm.dispatch_mask_from_block_keep(s["keep"], BLOCK), router_mode="hard_eval")
        finally:
            tlm.FORCE_EXPERT[0], tlm.SPECIALISTS_OFF[0] = None, False
        return out.hidden_states[0].view(s["nb"], BLOCK, -1)[: s["na"], 1:]

    def heads(self, hid, s, *, ce=False):
        """Top-16 candidates of every drafted position (the served head) and, with ce, the decay-weighted draft CE
        numerator / denominator (the DFlash loss, gamma 7). Candidate logits keep the caller's gradients."""
        ref = s["ref"]
        w = torch.exp(-torch.arange(G, device=self.dev, dtype=torch.float32) / 7.0)
        cand, unary, utgt = [], [], []
        num = torch.zeros((), device=self.dev)
        den = torch.zeros((), device=self.dev)
        for a in range(0, s["na"], 128):
            lg = F.linear(hid[a: a + 128], self.lm_w)                                # [n, 15, V] bf16, as served
            r = ref[a: a + 128]
            i = lg.detach().topk(K, dim=-1).indices
            cand.append(i)
            unary.append(lg.gather(-1, i).float())
            utgt.append(lg.gather(-1, r.clamp_min(0)[..., None]).squeeze(-1).float())
            if ce:
                c = F.cross_entropy(lg.float().flatten(0, 1), r.clamp_min(0).flatten(), reduction="none").view_as(r)
                ww = w[None] * r.ge(0)
                num = num + (c * ww).sum()
                den = den + ww.sum()
        return {"hid": hid, "cand": torch.cat(cand), "unary": torch.cat(unary), "utgt": torch.cat(utgt),
                "anchor": s["anchor_tok"], "ref": ref, "n_out": s["n_out"]}, num, den


def load_draft(ckpt, target, dev, n_experts=0, new_seed=0):
    """A DFlash draft in bf16 from an export directory; with n_experts > the export's, the extra experts are added with
    the initialisation of the trained experts (gate / up N(0, 0.02), down N(0, 0.001)) and the historical token_router
    keys get zero rows (no router chooses an expert, arbora/docs/details.md). Returns (model, target layers, export key of
    every model key, names of the added experts' parameters, the export tensors)."""
    from safetensors.torch import load_file
    from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
    from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
    raw = json.load(open(os.path.join(ckpt, "config.json")))
    arch = (raw.get("architectures") or [None])[0]
    if arch in ("DFlash2DraftModel", "DFlash2ExDDraftModel"):
        # a DFlash2 export in the serving layout; DFlash2ExDDraftModel = with Arbora experts (num_specialists)
        raw.pop("architectures")
        if arch == "DFlash2ExDDraftModel":
            raw.update(token_moe=True, token_moe_shared=True, num_experts=raw["num_specialists"], num_domains=1,
                       specialist_full_width=True, router_top_k=1, specialist_dispatch="grouped")
        cfg, model_class = DFlash2Config(**raw), DFlash2DraftModel
    else:
        cfg, model_class = DFlashConfig.from_pretrained(ckpt), DFlashDraftModel
    base = int(getattr(cfg, "num_specialists", 0) or 0)
    if n_experts > base:
        cfg.num_specialists = cfg.num_experts = n_experts
    if getattr(cfg, "block_size", BLOCK) != BLOCK:
        raise ValueError(f"the online trainer drafts blocks of {BLOCK}, the drafter has {cfg.block_size}")
    model = model_class(cfg).to(dev, torch.bfloat16)
    if os.path.exists(os.path.join(ckpt, "model.safetensors")):
        state = load_file(os.path.join(ckpt, "model.safetensors"))
    else:   # an hf/ export of a DFlash2 run here (upstream TorchSpec writes pytorch_model.bin)
        state = torch.load(os.path.join(ckpt, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    names = {}
    for k in list(state):
        names[RENAMES.get(k, k)] = k
        if k in RENAMES:
            state[RENAMES[k]] = state.pop(k)
    state["embed_tokens.weight"] = target.model.embed_tokens.weight
    added = []
    if n_experts > base:
        g = torch.Generator().manual_seed(new_seed)
        for L in range(cfg.num_hidden_layers):
            for key in ("weight", "bias"):
                rk = f"layers.{L}.token_router.{key}"
                if rk in state:
                    t = state[rk]
                    state[rk] = torch.cat([t, t.new_zeros((n_experts - base,) + tuple(t.shape[1:]))])
                    names[rk] = rk
            for e in range(base, n_experts):
                pre = f"layers.{L}.specialists.{e}."
                for proj, std in (("gate_proj", 0.02), ("up_proj", 0.02), ("down_proj", 0.001)):
                    shape = tuple(state[f"layers.{L}.specialists.0.{proj}.weight"].shape)
                    state[pre + proj + ".weight"] = (torch.randn(shape, generator=g) * std).to(torch.bfloat16)
                    names[pre + proj + ".weight"] = pre + proj + ".weight"
                    added.append(pre + proj + ".weight")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    layers = list(cfg.target_layer_ids)
    export = {names[k]: v for k, v in state.items() if k != "embed_tokens.weight"}   # export names, export dtypes
    return model, layers, names, added, export


# ---------------------------------------------------------------- offline AL of the serving chain
def selector_scores(root, cand, vals, hid, A, B, W):
    """first [bs, K] = log pi_1(c | root), trans [bs, G - 1, K, K] = log pi_{i+1}(c | p-th candidate of position i), with
    s_i(p, c) = z_i(c) + <A[p] * W h_i, B[c]> and pi the softmax over the 16 candidates, in fp32 as served."""
    proj = torch.matmul(hid.float(), W.float().T)                          # [bs, G, r]
    succ = B[cand].float()                                                 # [bs, G, K, r]
    first = vals[:, 0].float() + torch.einsum("br,bkr->bk", A[root].float() * proj[:, 0], succ[:, 0])
    parents = A[cand[:, :-1]].float() * proj[:, 1:].unsqueeze(-2)          # [bs, G-1, K, r]
    trans = vals[:, 1:].float().unsqueeze(-2) + torch.einsum("bgpr,bgcr->bgpc", parents, succ[:, 1:])
    return first.log_softmax(-1), trans.log_softmax(-1)


def selector_tables(feat, sel):
    first, trans = selector_scores(feat["anchor"], feat["cand"], feat["unary"], feat["hid"].detach(), *sel)
    return feat["cand"], first.float(), trans.float()


def _source_lists(cand, first, trans, m):
    b = cand.shape[0]
    s, c = first.topk(min(m, K), dim=-1)
    h = cand[:, 0].gather(1, c) + 1
    S, H, D = [s], [h], [torch.zeros_like(c)]
    for d in range(1, G):
        w = s.shape[1]
        rows = trans[:, d - 1].gather(1, c[:, :, None].expand(-1, -1, K))
        s, flat = (s[:, :, None] + rows).reshape(b, w * K).topk(min(m, w * K), dim=-1)
        pi, c = flat // K, flat % K
        h = h.gather(1, pi) * MUL + cand[:, d].gather(1, c) + 1
        S.append(s)
        H.append(h)
        D.append(torch.full_like(c, d))
    S, H, D = torch.cat(S, 1), torch.cat(H, 1), torch.cat(D, 1)
    _, pick = (S - D.float() * 1e-6).topk(m, dim=-1)
    return S.gather(1, pick), H.gather(1, pick), D.gather(1, pick)


@torch.no_grad()
def tree_accepted(srcs, ref, nodes=16):
    """Accepted drafted tokens per anchor of the tree of `nodes` verified tokens built from one or several drafters
    (srcs: (cand, first, trans) per drafter over the same anchors)."""
    m = nodes - 1
    S, H, D = zip(*[_source_lists(c, f, t, m) for c, f, t in srcs])
    S, H, D = torch.cat(S, 1), torch.cat(H, 1), torch.cat(D, 1)
    if len(srcs) > 1:
        eq = H[:, :, None] == H[:, None, :]
        neg = torch.finfo(torch.float32).min
        mix = torch.logsumexp(torch.where(eq, S[:, None, :], torch.full_like(S[:, None, :], neg)), -1)
        E = H.shape[1]
        idx = torch.arange(E, device=H.device)
        firstocc = torch.where(eq, idx[None, None, :], E).amin(-1) == idx[None]
        key = torch.where(firstocc, mix - D.float() * 1e-6, torch.full_like(mix, neg))
        _, pick = key.topk(m, dim=-1)
        H = H.gather(1, pick)
    h = torch.zeros(ref.shape[0], dtype=torch.long, device=ref.device)
    member = []
    for d in range(G):
        h = h * MUL + ref[:, d] + 1 if d else ref[:, 0] + 1
        member.append((H == h[:, None]).any(-1) & ref[:, d].ge(0))
    return torch.stack(member, 1).long().cumprod(1).sum(1)


@torch.no_grad()
def chain_accepted(cand, first, trans, ref, nodes=16):
    """DFlash2's chain: the path selector's greedy walk through the candidates, accepted = leading matches."""
    cur = first.argmax(-1)
    walk = [cur]
    for g in range(1, G):
        cur = trans[:, g - 1].gather(1, cur[:, None, None].expand(-1, 1, trans.shape[-1])).squeeze(1).argmax(-1)
        walk.append(cur)
    tok = cand.gather(-1, torch.stack(walk, 1).unsqueeze(-1)).squeeze(-1)
    return tok.eq(ref).long().cumprod(-1).sum(-1).clamp_max(nodes - 1)


def chain_steps(acc, n_out):
    """Decode steps of the serving chain for one request (acc: accepted per anchor, list or 1-D tensor)."""
    acc = acc.tolist() if torch.is_tensor(acc) else acc
    b, steps = 0, 0
    while b < n_out - 1:
        r = int(min(acc[b], G, n_out - 2 - b))
        b += r + 1
        steps += 1
    return steps
