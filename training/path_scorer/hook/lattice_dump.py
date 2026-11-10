"""Lattice dump for offline tree measurement and path-scorer training (one request at a time).

Patches sglang.srt.speculative.dflash_worker_v2 at import time, in the server and in every TP worker. At every decode
step (batch size 1, eager draft, overlap scheduler off) it records the selector's candidates cand [15, 16], the lattice
scores sc [15, 16, 16] and the selector's greedy block chain [16]. The block sent to the target is then all mask
tokens, so the target accepts nothing and commits exactly its own greedy token: every output position becomes an
anchor once, and the output stays the target's greedy output.
  SCORER_DUMP_HIDDEN=1    also the path scorer's inputs: hid [15, H] fp16 (the draft hidden states the lm_head and the
                          selector read) and unary [15, 16] (the draft logits of the 16 candidates)
  SCORER_DUMP_MARGINAL=1  also each candidate's raw draft logit cand_logit [15, 16] and the full-vocabulary logsumexp
                          lse [15] per position (DDTree's per-position log-probabilities offline)
  SCORER_DUMP_VARIANTS=single:0,...,single:7   Arbora expert checkpoints: one extra draft forward per listed expert e
                          with expert e alone in every draft layer (output = frozen MLP(x) + expert_e(x), weight 1; the
                          token_router weights are not read), recorded as cand_single<e> [15, 16] int32 and
                          sc_single<e> [15, 16, 16] fp16. The rerun goes through the draft model runner with a copy of
                          the batch taken before the normal forward. Patches sglang.srt.models.dflash.exd_mlp_forward
                          for the forced passes.
Per request, TP rank 0 writes SCORER_DUMP_DIR/<rid>.npz when the next request starts (or at its last token when it
reaches max_new_tokens).
"""
import dataclasses
import importlib.abc
import importlib.machinery
import os
import re
import sys

import numpy as np
import torch

DUMP_DIR = os.environ.get("SCORER_DUMP_DIR", "")
HIDDEN = os.environ.get("SCORER_DUMP_HIDDEN", "0") == "1"
MARGINAL = os.environ.get("SCORER_DUMP_MARGINAL", "0") == "1"
VARIANTS = [
    (v, int(e))
    for item in os.environ.get("SCORER_DUMP_VARIANTS", "").split(",")
    if item
    for v, e in [item.split(":")]
]
for _v, _ in VARIANTS:
    if _v != "single":
        raise ValueError(f"SCORER_DUMP_VARIANTS: unknown variant {_v!r} (only single:<expert>)")
FORCE = None


def _patch_model(m):
    orig = getattr(m, "exd_mlp_forward", None)
    if orig is None:
        return

    def forced(hidden_states, shared, router, specialists, *, router_reads_shared=False, gate_mode="confidence",
               specialist_top_k=2, specialist_top_k_tau=0.9, **kw):
        if FORCE is None:
            return orig(hidden_states, shared, router, specialists, router_reads_shared=router_reads_shared,
                        gate_mode=gate_mode, specialist_top_k=specialist_top_k,
                        specialist_top_k_tau=specialist_top_k_tau, **kw)
        if kw.get("specialist_conditioning", "none") != "none":
            raise RuntimeError("forced experts: specialist_conditioning is not supported")
        _, e = FORCE
        leading, width = hidden_states.shape[:-1], hidden_states.shape[-1]
        x = hidden_states.reshape(-1, width)
        sh = shared(x)
        n = x.shape[0]
        corr = specialists[e](x)
        k1 = torch.full((n,), e, dtype=torch.int64, device=x.device)
        w = torch.tensor([[1.0, 0.0]], device=x.device).expand(n, 2)
        out = sh + corr.to(sh.dtype)
        return m.ExDMLPOutput(hidden_states=out.view(*leading, width), route_ids=k1, second_ids=k1,
                              top2_weights=w.float())

    m.exd_mlp_forward = forced


class _Dump:
    def __init__(self):
        self.req = None
        self.recs = []

    def flush(self, output_ids=None):
        if self.req is not None and self.recs and DUMP_DIR:
            req = self.req
            out = {
                "output_ids": np.asarray(list(req.output_ids) if output_ids is None else output_ids, np.int64),
                "prompt_len": np.int64(len(req.origin_input_ids)),
                "anchor": np.asarray([r["anchor"] for r in self.recs], np.int64),
                "seq_len": np.asarray([r["seq_len"] for r in self.recs], np.int64),
            }
            for k in self.recs[0]:
                if k not in ("anchor", "seq_len"):
                    out[k] = np.stack([r[k] for r in self.recs])
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(req.rid))
            os.makedirs(DUMP_DIR, exist_ok=True)
            part = os.path.join(DUMP_DIR, name + ".part")  # not *.npz, so an interrupted write is never read
            with open(part, "wb") as f:
                np.savez(f, **out)
            os.replace(part, os.path.join(DUMP_DIR, name + ".npz"))
        self.req, self.recs = None, []


def _marginals(draft_model, hid, cand):
    """Raw draft logits of the candidates [15, K] and the full-vocabulary logsumexp [15] of the draft's per-position
    distribution, over the target lm_head shards of this TP group (padded vocabulary rows excluded)."""
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.models import dflash

    lm = draft_model.lm_head
    shard = lm.shard_indices
    org, start = int(shard.num_org_elements), int(shard.org_vocab_start_index)
    logits = dflash._project_candidate_logits(hid, lm, num_org=org, use_quant_head=False).float()   # [15, V_local]
    group = get_tp_group().device_group if dist.is_initialized() else None
    m = logits.max(-1).values
    gm = m.clone()
    if group is not None:
        dist.all_reduce(gm, op=dist.ReduceOp.MAX, group=group)
    ssum = (logits - gm[:, None]).exp().sum(-1)
    local = cand.long() - start
    inside = (local >= 0) & (local < org)
    val = torch.where(inside, logits.gather(1, local.clamp(0, org - 1)),
                      torch.full_like(local, float("-inf"), dtype=torch.float32))
    if group is not None:
        dist.all_reduce(ssum, group=group)
        dist.all_reduce(val, op=dist.ReduceOp.MAX, group=group)
    return val.cpu().numpy(), (gm + ssum.log()).cpu().numpy()


def _rank0():
    from sglang.srt.distributed import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def _patch_worker(w):
    C = w.DFlashWorkerV2
    orig_fbg = C.forward_batch_generation
    orig_prop = C._propose_selector_block

    def fbg(self, batch, *a, **k):
        if not hasattr(self, "_ldump"):
            self._ldump = _Dump()
            self._ldump_rank0 = _rank0()
            if VARIANTS:
                runner = self.draft_model_runner
                self._ldump_forward = runner.forward

                def fwd(forward_batch, *fa, **fk):
                    # pristine copy taken before the forward, which may change the batch in place
                    clones = {f.name: getattr(forward_batch, f.name).clone()
                              for f in dataclasses.fields(forward_batch)
                              if torch.is_tensor(getattr(forward_batch, f.name))}
                    self._ldump_fb = (dataclasses.replace(forward_batch, **clones), fa, fk)
                    return self._ldump_forward(forward_batch, *fa, **fk)

                runner.forward = fwd
        st = self._ldump
        if not (batch.forward_mode.is_extend() or batch.is_extend_in_batch) and len(batch.reqs) == 1:
            req = batch.reqs[0]
            if req is not st.req:
                if self._ldump_rank0:
                    st.flush()
                st.req, st.recs = req, []
            st.seq_len = int(batch.seq_lens[0])
            st.active = True
        else:
            st.active = False
        result = orig_fbg(self, batch, *a, **k)
        if st.active and self._ldump_rank0:
            # last token of a max-length request: write now (no later request may come to flush it)
            req = st.req
            if len(req.output_ids) + 1 >= int(req.sampling_params.max_new_tokens):
                st.flush(list(req.output_ids) + [int(result.next_token_ids[0])])
        return result

    def prop(self, *, draft_logits_output, bs, lm_head, anchor_token_ids, sampling_info):
        global FORCE
        tokens = orig_prop(self, draft_logits_output=draft_logits_output, bs=bs, lm_head=lm_head,
                           anchor_token_ids=anchor_token_ids, sampling_info=sampling_info)
        st = getattr(self, "_ldump", None)
        if st is None or not st.active or bs != 1:
            return tokens
        nb = int(self.block_size)
        hid = draft_logits_output.hidden_states.view(bs, nb, -1)[:, 1:, :]
        cand, sc = w._selector_lattice(self.draft_model, hid, anchor_token_ids)
        rec = {"anchor": int(anchor_token_ids[0]), "seq_len": st.seq_len,
               "chain": tokens[0].to(torch.int32).cpu().numpy(),
               "cand": cand[0].to(torch.int32).cpu().numpy(), "sc": sc[0].float().cpu().numpy()}
        if MARGINAL:
            rec["cand_logit"], rec["lse"] = _marginals(self.draft_model, hid[0], cand[0])
        if HIDDEN:
            # every TP rank runs it (compute_candidates gathers over the lm_head shards); only rank 0 writes
            _, unary = self.draft_model.compute_candidates(hid.reshape(-1, hid.shape[-1]))
            rec["hid"] = hid[0].to(torch.float16).cpu().numpy()
            rec["unary"] = unary.view(hid.shape[1], -1).float().cpu().numpy()
        if VARIANTS:
            fb, fa, fk = self._ldump_fb
            for v, e in VARIANTS:
                FORCE = (v, e)
                try:
                    # every rerun gets its own copy of the snapshot (a forward changes its batch in place)
                    fresh = dataclasses.replace(fb, **{f.name: getattr(fb, f.name).clone()
                                                       for f in dataclasses.fields(fb)
                                                       if torch.is_tensor(getattr(fb, f.name))})
                    h = self._ldump_forward(fresh, *fa, **fk).logits_output.hidden_states
                finally:
                    FORCE = None
                h = h.view(bs, nb, -1)[:, 1:, :]
                c2, s2 = w._selector_lattice(self.draft_model, h, anchor_token_ids)
                rec[f"cand_{v}{e}"] = c2[0].to(torch.int32).cpu().numpy()
                rec[f"sc_{v}{e}"] = s2[0].to(torch.float16).cpu().numpy()
        if self._ldump_rank0:
            st.recs.append(rec)
        return torch.full_like(tokens, int(self._mask_token_id))

    C.forward_batch_generation = fbg
    C._propose_selector_block = prop


_TARGETS = {"sglang.srt.models.dflash": _patch_model, "sglang.srt.speculative.dflash_worker_v2": _patch_worker}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        loader_exec = spec.loader.exec_module

        def exec_module(module, _exec=loader_exec, _name=name):
            _exec(module)
            _TARGETS[_name](module)

        spec.loader.exec_module = exec_module
        return spec


def install():
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
