"""Batched path-scorer dump of a released DFlash2 drafter (several requests per step).

Patches sglang.srt.speculative.dflash_worker_v2 at import time, in the server and in every TP worker. At every decode
step (eager draft, overlap scheduler off) and for every request of the batch it records the path scorer's inputs at
the 15 drafted positions: hid [15, H] (the draft hidden states the lm_head and selector read), unary [15, K] (the
draft logits of the K candidates; K = 16, 32 on MiniMax-M3.1-Flash), cand [15, K], sc [15, K, K] (the released
selector's lattice scores), chain [16] (the selector's greedy block), anchor and seq_len. The block sent to the target
is then all mask tokens, so the target accepts nothing and commits exactly its own greedy token: every output position
becomes an anchor once and the output is the target's greedy output. Training requests (rid train_*) keep hid as int8
with one fp16 scale per 128 elements, unary as fp16 and no lattice scores; evaluation requests (rid eval_*) keep hid
fp16 and sc; other requests (the client's final flush request) are not written. TP rank 0 writes
SCORER_DUMP_DIR/<rid>.npz once a decode batch no longer holds the request (a prefill batch holds only new requests),
and only when the request has one anchor per output token except the last.
"""
import importlib.abc
import importlib.machinery
import os
import re
import sys

import numpy as np
import torch

DUMP_DIR = os.environ.get("SCORER_DUMP_DIR", "")
TRAIN_PREFIX = "train_"
WRITE_PREFIXES = ("eval_", TRAIN_PREFIX)


def _rank0():
    from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def _write(req, recs):
    if not (DUMP_DIR and recs) or not str(req.rid).startswith(WRITE_PREFIXES):
        return
    if len(recs) != len(req.output_ids) - 1:   # the anchors must be output_ids[:T]
        print(f"SCORER-DUMP-SKIP {req.rid}: {len(recs)} anchors, {len(req.output_ids)} output tokens", flush=True)
        return
    out = {"output_ids": np.asarray(list(req.output_ids), np.int64),
           "prompt_len": np.int64(len(req.origin_input_ids)),
           "anchor": np.asarray([r["anchor"] for r in recs], np.int64),
           "seq_len": np.asarray([r["seq_len"] for r in recs], np.int64)}
    for k in recs[0]:
        if k not in ("anchor", "seq_len"):
            out[k] = np.stack([r[k] for r in recs])
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(req.rid))
    os.makedirs(DUMP_DIR, exist_ok=True)
    part = os.path.join(DUMP_DIR, name + ".part")  # not *.npz, so an interrupted write is never read
    with open(part, "wb") as f:
        np.savez(f, **out)
    os.replace(part, os.path.join(DUMP_DIR, name + ".npz"))


def _patch_worker(w):
    C = w.DFlashWorkerV2
    orig_fbg = C.forward_batch_generation
    orig_prop = C._propose_selector_block

    def fbg(self, batch, *a, **k):
        if not hasattr(self, "_sdump"):
            self._sdump = {}            # rid -> (req, [records])
            self._sdump_rank0 = _rank0()
            self._sdump_rows = None
        if not (batch.forward_mode.is_extend() or batch.is_extend_in_batch):
            # a decode batch holds every running request, a prefill batch only the new ones: a request has finished
            # only when a decode batch no longer holds it
            live = {r.rid for r in batch.reqs}
            for rid in [rid for rid in self._sdump if rid not in live]:
                req, recs = self._sdump.pop(rid)
                if self._sdump_rank0:
                    _write(req, recs)
            self._sdump_rows = [(r, int(batch.seq_lens[i])) for i, r in enumerate(batch.reqs)]
            for r in batch.reqs:
                self._sdump.setdefault(r.rid, (r, []))
        else:
            self._sdump_rows = None
        return orig_fbg(self, batch, *a, **k)

    def prop(self, *, draft_logits_output, bs, lm_head, anchor_token_ids, sampling_info):
        tokens = orig_prop(self, draft_logits_output=draft_logits_output, bs=bs, lm_head=lm_head,
                           anchor_token_ids=anchor_token_ids, sampling_info=sampling_info)
        rows = getattr(self, "_sdump_rows", None)
        if rows is None or len(rows) != bs:
            return tokens
        nb = int(self.block_size)
        hid = draft_logits_output.hidden_states.view(bs, nb, -1)[:, 1:, :]
        cand, sc = w._selector_lattice(self.draft_model, hid, anchor_token_ids)
        # every TP rank runs it (compute_candidates gathers over the lm_head shards); only rank 0 keeps the records
        _, unary = self.draft_model.compute_candidates(hid.reshape(-1, hid.shape[-1]))
        unary = unary.view(bs, hid.shape[1], -1)
        if self._sdump_rank0:
            hid16, cand, sc, unary, chain = (hid.to(torch.float16).cpu().numpy(), cand.to(torch.int32).cpu().numpy(),
                                             sc.float().cpu().numpy(), unary.float().cpu().numpy(),
                                             tokens.to(torch.int32).cpu().numpy())
            anc = anchor_token_ids.long().cpu().numpy()
            h = hid.float().view(bs, hid.shape[1], -1, 128)
            hs = (h.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
            h8 = torch.round(h / hs).clamp(-127, 127).to(torch.int8).flatten(-2).cpu().numpy()
            hs = hs.squeeze(-1).to(torch.float16).cpu().numpy()
            for i, (req, seq_len) in enumerate(rows):
                rec = {"anchor": int(anc[i]), "seq_len": seq_len, "chain": chain[i], "cand": cand[i],
                       "unary": unary[i].astype(np.float16)}
                if str(req.rid).startswith(TRAIN_PREFIX):
                    rec["hid_i8"], rec["hid_scale"] = h8[i], hs[i]
                else:
                    rec["hid"], rec["sc"], rec["unary"] = hid16[i], sc[i], unary[i]
                self._sdump[req.rid][1].append(rec)
        return torch.full_like(tokens, int(self._mask_token_id))

    C.forward_batch_generation = fbg
    C._propose_selector_block = prop


_TARGETS = {"sglang.srt.speculative.dflash_worker_v2": _patch_worker}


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
