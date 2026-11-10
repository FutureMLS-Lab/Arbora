#!/usr/bin/env python3
"""Offline candidate dump of one or more Qwen3-8B drafters on the evaluation prompt file (GPU).

For every prompt: one bf16 target pass over prompt + recorded greedy output, then one forward per drafter over every
anchor of the output (anchor offsets b = 0 .. O - 2, one block of 16 positions per anchor, all blocks of a prompt in
one forward). The reference text is the target's greedy output from a served run (--ref-trace, --ref-acceptance). The
first drafter must be the frozen drafter; when the trace was served as its plain argmax chain, summary.json also holds a
reproduction check (offline blocks equal to served blocks >= 97%, simulated chain AL within 0.5% of the trace).

Drafters are given as name=<checkpoint dir> (an exported HF dir with config.json and model.safetensors; relative paths
are resolved against --ckpt-root). The type is read from config.json: a plain drafter, or a drafter with expert MLPs
(token_moe, the Arbora experts). --paths <name> additionally drafts every block of that drafter once per expert, with
the expert forced alone at weight 1 in every draft layer; these entries are stored as <name>@e0 .. <name>@e<E-1>. The
entry <name> itself is the checkpoint's default forward, which mixes the experts by its historical router tensors; no
number of the paper uses it.

Outputs in --out:
  meta.json     prompts (index, prompt_id, domain, prompt length P, output length O, token ids) and the arguments
  phase_a.npz   ref [prompts, O-1, 16] target tokens of each block (-1 past the output end; slot 0 is the anchor);
                <label>_pred / <label>_run   argmax tokens per block slot / accepted run of the argmax chain;
                <label>_tk / <label>_tkl     for every --topk label: top --topk-k token ids (int32) and their
                                             log-softmax values (float16) at every anchor and slot
  summary.json  chain AL per entry (mean over domains), per-anchor comparison against the first drafter,
                reproduction check
usage: compare_drafts.py --eval eval.jsonl --ref-trace <trace dir> --out <dir> \\
         --draft frozen=<dir> [--draft name=<dir> ...] [--paths name] [--topk label ...] [--topk-k 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

BLOCK, MASK_ID, NL = 16, 151669, 5
DOMAIN_ORDER = ("code", "math", "factual_qa", "creative_writing", "general")
RENAMES = {"fc.weight": "context_proj.weight", "hidden_norm.weight": "context_norm.weight",
           "norm.weight": "final_norm.weight"}
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--tree", default=os.environ.get("ARBORA_TRAINING_TREE", os.path.join(REPO, "training", "aurora")),
               help="directory holding the torchspec package used to build the drafters (default: training/aurora)")
p.add_argument("--target", default="Qwen/Qwen3-8B", help="target model (HF id or local dir)")
p.add_argument("--eval", required=True, help="evaluation prompt file, JSONL (id, domain, conversations)")
p.add_argument("--ref-trace", required=True,
               help="directory with requests.jsonl of a served run on the evaluation prompt file of the target with the first drafter "
                    "(eval/serving/clients/record_chat_serving.py)")
p.add_argument("--ref-acceptance", default=None,
               help="the server's acceptance.jsonl of the same run (default: <--ref-trace>/acceptance.jsonl)")
p.add_argument("--ckpt-root", default=".", help="base directory for relative --draft paths")
p.add_argument("--draft", action="append", required=True, help="name=<checkpoint dir>; the first is the frozen drafter")
p.add_argument("--pair", action="append", default=[], help="cand:ref (default: every drafter against the first)")
p.add_argument("--out", required=True)
p.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke test); 0 = all")
p.add_argument("--ctx-pad", type=int, default=1792)
p.add_argument("--max-out", type=int, default=128, help="max_tokens of the served trace")
p.add_argument("--thinking", choices=("on", "off"), default="on", help="chat template enable_thinking of the trace")
p.add_argument("--paths", action="append", default=[], help="name of a drafter with Arbora experts: also draft with each expert alone")
p.add_argument("--topk", action="append", default=[],
               help="entry label: store its top --topk-k token ids (<label>_tk) and log-softmax values (<label>_tkl)")
p.add_argument("--topk-k", type=int, default=8)
p.add_argument("--skip-mismatch", action="store_true",
               help="drop prompts whose re-tokenized output does not match the trace (listed in meta.json)")
a = p.parse_args()
OUT_TOKENS = a.max_out
NA, NB = OUT_TOKENS - 1, OUT_TOKENS        # anchors per prompt (b = 0 .. O - 2) and draft blocks per forward

DRAFTS = [tuple(d.split("=", 1)) for d in a.draft]
NAMES = [n for n, _ in DRAFTS]
assert len(set(NAMES)) == len(NAMES), NAMES
PAIRS = [tuple(x.split(":", 1)) for x in a.pair] or [(n, NAMES[0]) for n in NAMES[1:]]
assert all(c in NAMES and r in NAMES for c, r in PAIRS), PAIRS
LAYER_IDS = {tuple(json.load(open(os.path.join(a.ckpt_root, rel, "config.json")))["target_layer_ids"])
             for _, rel in DRAFTS}
assert len(LAYER_IDS) == 1, LAYER_IDS
TARGET_LAYERS = LAYER_IDS.pop()

sys.path.insert(0, a.tree)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import torchspec.models.draft.dflash as draft_mod  # noqa: E402
import torchspec.models.draft.token_level_moe as tlm  # noqa: E402
from torchspec.models.dflash import _create_dflash_mask_mod  # noqa: E402
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel  # noqa: E402
from torchspec.models.ops.flex_attention import compile_friendly_create_block_mask  # noqa: E402
from torchspec.models.ops.masked_flash_attention import DFlashAttentionMask  # noqa: E402

os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda")
t_start = time.time()
assert os.path.realpath(tlm.__file__).startswith(os.path.realpath(a.tree)), tlm.__file__
log(f"drafter modules: {tlm.__file__} {draft_mod.__file__}")

# ---------------------------------------------------------------- data
eval_rows = [json.loads(line) for line in open(a.eval)]
if a.limit:
    eval_rows = eval_rows[: a.limit]
req = {r["prompt_id"]: r for r in map(json.loads, open(os.path.join(a.ref_trace, "requests.jsonl")))}
acc = defaultdict(list)
for r in map(json.loads, open(a.ref_acceptance or os.path.join(a.ref_trace, "acceptance.jsonl"))):
    acc[r["prompt_id"]].append((r["block_index"], r["accepted_draft_tokens"]))
for pid in acc:
    acc[pid].sort()
    assert [b for b, _ in acc[pid]] == list(range(len(acc[pid]))), pid
    acc[pid] = [x for _, x in acc[pid]]

tok = AutoTokenizer.from_pretrained(a.target)
prompts = []
checks = {"prompt_len_match": 0, "output_len_match": 0, "roundtrip": 0, "sum_acc_plus_1_is_len_minus_1": 0, "n": 0}
stopped, skipped = [], []
for i, row in enumerate(eval_rows):
    pid = row["id"]
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
    p_ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=a.thinking == "on",
                                         tokenize=True))
    choice = req[pid]["response"]["choices"][0]
    text = choice["message"]["content"]
    o_ids = tok.encode(text, add_special_tokens=False)
    if choice["finish_reason"] == "stop":            # the target emitted its stop token before the --max-out cap
        o_ids.append(int(choice["matched_stop"]))
    O = len(o_ids)
    ok = {"roundtrip": tok.decode(o_ids[: len(o_ids) - (choice["finish_reason"] == "stop")]) == text,
          "prompt_len_match": len(p_ids) == req[pid]["prompt_tokens"],
          "output_len_match": O == req[pid]["completion_tokens"]
          and (O == OUT_TOKENS or (O < OUT_TOKENS and choice["finish_reason"] == "stop")),
          "sum_acc_plus_1_is_len_minus_1": sum(x + 1 for x in acc[pid]) == O - 1}
    if a.skip_mismatch and not all(ok.values()):
        skipped.append({"prompt_id": pid, **ok, "O": O, "served": req[pid]["completion_tokens"]})
        continue
    if choice["finish_reason"] == "stop":
        stopped.append(pid)
    checks["n"] += 1
    for k, v in ok.items():
        checks[k] += int(v)
    prompts.append({"index": i, "prompt_id": pid, "domain": row["domain"], "P": len(p_ids), "O": O,
                    "ids": p_ids + o_ids})
log(f"tokenization checks: {checks}; outputs ended by the stop token: {len(stopped)}; skipped: {skipped}")
DOMAINS = tuple(d for d in DOMAIN_ORDER if any(x["domain"] == d for x in prompts)) + tuple(
    sorted({x["domain"] for x in prompts} - set(DOMAIN_ORDER)))
if any(v != checks["n"] for v in checks.values()):
    raise SystemExit(f"tokenization contract failed: {checks}")
maxlen = max(len(x["ids"]) for x in prompts)
if maxlen > a.ctx_pad:
    raise SystemExit(f"ctx_pad {a.ctx_pad} < longest sequence {maxlen}")
json.dump({"prompts": prompts, "tok_checks": checks, "stopped": stopped, "skipped": skipped, "ctx_pad": a.ctx_pad,
           "args": vars(a)}, open(f"{a.out}/meta.json", "w"))

# ---------------------------------------------------------------- models
target = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.bfloat16, attn_implementation="sdpa")
target = target.to(dev).eval()
for prm in target.parameters():
    prm.requires_grad_(False)
lm_w = target.lm_head.weight
FEATS = {}


def _hook(k):
    def fn(module, inputs, output):
        FEATS[k] = output[0] if isinstance(output, tuple) else output
    return fn


for k in TARGET_LAYERS:
    target.model.layers[k].register_forward_hook(_hook(k))


def load_draft(rel):
    ckpt = os.path.join(a.ckpt_root, rel)
    cfg = DFlashConfig.from_pretrained(ckpt)
    model = DFlashDraftModel(cfg).to(dev, torch.bfloat16).eval()       # cast first, then load: FP32 values stay exact
    state = load_file(os.path.join(ckpt, "model.safetensors"))
    for old, new in RENAMES.items():
        if old in state:
            state[new] = state.pop(old)
    assert "embed_tokens.weight" not in state
    state["embed_tokens.weight"] = target.model.embed_tokens.weight
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{rel}: missing={missing} unexpected={unexpected}")
    for prm in model.parameters():
        prm.requires_grad_(False)
    fp32_exact = {}
    for name, prm in model.named_parameters():
        if ".token_router." in name:
            src = state[name]
            assert src.dtype == torch.float32 and prm.dtype == torch.float32, (name, src.dtype, prm.dtype)
            fp32_exact[name] = bool(torch.equal(prm.detach().cpu(), src))
    assert all(fp32_exact.values()), [k for k, v in fp32_exact.items() if not v]
    if cfg.token_moe:
        assert cfg.token_moe_shared and int(cfg.specialist_top_k) == 2 and float(cfg.specialist_top_k_tau) == 0.9, rel
        n_exd = len(getattr(cfg, "specialist_layers", None) or range(NL))
        assert len(fp32_exact) == 2 * n_exd, (rel, len(fp32_exact))
        kind = "exd"
    else:
        assert not fp32_exact, rel
        kind = "plain"
    return model, kind


MODELS, KINDS = {}, {}
for name, rel in DRAFTS:
    MODELS[name], KINDS[name] = load_draft(rel)
assert KINDS[NAMES[0]] == "plain", "the first drafter must be the frozen drafter of the reference trace"
# evaluated entries: (label, drafter, forced expert or None)
ENTRIES = [(n, n, None) for n in NAMES]
for n in a.paths:
    assert KINDS[n] == "exd" and hasattr(tlm, "FORCE_EXPERT"), (n, KINDS[n], "--paths needs a drafter with Arbora experts")
    ENTRIES += [(f"{n}@e{e}", n, e)
                for e in range(len(next(l.specialists for l in MODELS[n].layers if hasattr(l, "specialists"))))]
LABELS = [lab for lab, _, _ in ENTRIES]
assert all(t in LABELS for t in a.topk), a.topk


def set_forced(expert):
    tlm.FORCE_EXPERT[0] = expert


log(f"models ready: {[(n, KINDS[n], r) for n, r in DRAFTS]}; pairs {PAIRS}; "
    f"cuda allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

ARANGE_BLOCK = torch.arange(BLOCK, device=dev)


@torch.inference_mode()
def target_pass(ids, O):
    t = torch.tensor(ids, device=dev)[None]
    FEATS.clear()
    out = target.model(input_ids=t, use_cache=False)
    hs = [FEATS[k][0].clone() for k in TARGET_LAYERS]
    P = len(ids) - O
    hf_pred = F.linear(out.last_hidden_state[0, P - 1: P + O - 1], lm_w).argmax(-1)
    agree = int((hf_pred == t[0, P:]).sum())
    FEATS.clear()
    return hs, agree


def build_inputs(ids, P, O):
    t = torch.tensor(ids, device=dev)
    L = t.shape[0]
    na = O - 1                                       # anchors P .. P + O - 2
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
    pos = anchors[0, :NA, None] + ARANGE_BLOCK[None]
    valid = (pos <= P + O - 1) & (torch.arange(NA, device=dev)[:, None] < na)
    ref = torch.where(valid, t[pos.clamp(max=L - 1)], torch.full_like(pos, -1))
    return {"noise": noise, "attn": attn, "ctx_pos": torch.arange(a.ctx_pad, device=dev)[None],
            "draft_pos": (anchors[:, :, None] + ARANGE_BLOCK).view(1, -1),
            "dispatch": tlm.dispatch_mask_from_block_keep(keep, BLOCK), "ref": ref}


def padded_feats(hs):
    return [F.pad(h.to(dev), (0, 0, 0, a.ctx_pad - h.shape[0]))[None] for h in hs]


@torch.inference_mode()
def run_draft(model, feats, inp):
    ctx_feat = model.extract_context_feature(feats)
    noise_emb = model.embed_tokens(inp["noise"])
    out = model(draft_input_ids=None, context_feature=ctx_feat, draft_position_ids=inp["draft_pos"],
                context_position_ids=inp["ctx_pos"], block_mask=inp["attn"], noise_embedding=noise_emb,
                dispatch_mask=inp["dispatch"], router_mode="hard_eval")
    return F.linear(out.hidden_states[0], lm_w)


def runs_from_pred(pred, ref):
    m = (pred[:, 1:] == ref[:, 1:]) & (ref[:, 1:] >= 0)
    return m.int().cumprod(1).sum(1)


# ---------------------------------------------------------------- dump
A = defaultdict(list)
parity = {}
hf_agree = 0
log(f"dump start: {len(prompts)} prompts, entries {LABELS}, ctx_pad {a.ctx_pad}, blocks/forward {NB}")
tA = time.time()
for n, pr in enumerate(prompts):
    hs, agree = target_pass(pr["ids"], pr["O"])
    hf_agree += agree
    inp = build_inputs(pr["ids"], pr["P"], pr["O"])
    feats = padded_feats(hs)
    ref = inp["ref"]
    for name, model_name, forced in ENTRIES:
        set_forced(forced)
        logits = run_draft(MODELS[model_name], feats, inp)
        pred = logits.argmax(-1).view(NB, BLOCK)[:NA]
        if n == 0:                                   # determinism check on the first prompt
            parity[f"{name}_repeat_equal"] = bool(torch.equal(run_draft(MODELS[model_name], feats, inp), logits))
        set_forced(None)
        if name in a.topk:
            lv, li = torch.log_softmax(logits.float(), -1).topk(a.topk_k, dim=-1)
            A[f"{name}_tk"].append(li.view(NB, BLOCK, a.topk_k)[:NA].cpu().numpy().astype(np.int32))
            A[f"{name}_tkl"].append(lv.view(NB, BLOCK, a.topk_k)[:NA].cpu().numpy().astype(np.float16))
        del logits
        A[f"{name}_pred"].append(pred.cpu().numpy().astype(np.int32))
        A[f"{name}_run"].append(runs_from_pred(pred, ref).cpu().numpy().astype(np.int8))
    A["ref"].append(ref.cpu().numpy().astype(np.int32))
    if n == 0:
        log(f"parity checks on prompt 0: {parity}")
        if not all(parity.values()):
            raise SystemExit(f"parity check failed: {parity}")
    if n % 50 == 0 or n == len(prompts) - 1:
        log(f"dump {n + 1}/{len(prompts)} {time.time() - tA:.0f}s cuda_max {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
A = {k: np.stack(v) for k, v in A.items()}
np.savez_compressed(f"{a.out}/phase_a.npz", **A)
N_TOK = sum(pr["O"] for pr in prompts)
log(f"dump done in {time.time() - tA:.0f}s; HF argmax = served token {hf_agree}/{N_TOK}")


# ---------------------------------------------------------------- summary (CPU)
def clip_run(run, P, anchor, O):
    return min(int(run), 15, P + O - 2 - anchor)


def chain(run_row, P, O):
    anchor, rs = P, []
    while anchor < P + O - 1:
        r = clip_run(run_row[anchor - P], P, anchor, O)
        rs.append(r)
        anchor += r + 1
    assert anchor == P + O - 1
    return rs


def macro5(per_prompt_rs):
    s, nb = defaultdict(int), defaultdict(int)
    for rs, pr in zip(per_prompt_rs, prompts):
        s[pr["domain"]] += sum(rs)
        nb[pr["domain"]] += len(rs)
    dom = {d: 1.0 + s[d] / nb[d] for d in DOMAINS if nb[d]}
    return sum(dom.values()) / len(dom), dom, int(sum(nb.values()))


summary = {"n_prompts": len(prompts), "skipped": skipped, "parity_prompt0": parity, "tokenization": checks,
           "hf_argmax_equals_served_token": {"agree": hf_agree, "total": N_TOK}, "stopped": stopped,
           "drafts": {n: {"ckpt": r, "kind": KINDS[n]} for n, r in DRAFTS},
           "entries": LABELS, "domains": list(DOMAINS), "max_out": OUT_TOKENS, "thinking": a.thinking,
           "target": a.target, "target_layers": list(TARGET_LAYERS)}
FIRST = NAMES[0]
eq = tot = 0
for i, pr in enumerate(prompts):
    P, anchor = pr["P"], pr["P"]
    for x in acc[pr["prompt_id"]]:
        eq += int(clip_run(A[f"{FIRST}_run"][i][anchor - P], P, anchor, pr["O"]) == x)
        tot += 1
        anchor += x + 1
m_srv, d_srv, _ = macro5([acc[pr["prompt_id"]] for pr in prompts])
chains = {}
for name in LABELS:
    m, d, nblk = macro5([chain(A[f"{name}_run"][i], pr["P"], pr["O"]) for i, pr in enumerate(prompts)])
    chains[name] = {"macro5": m, "domain": d, "blocks": nblk}
for name in LABELS[1:]:
    chains[name]["rel_vs_first_pct"] = (chains[name]["macro5"] / chains[FIRST]["macro5"] - 1.0) * 100.0
summary["chain"] = chains
summary["reproduction"] = {
    "first_served_anchor_blocks": tot, "first_offline_equals_served": eq, "agreement": eq / tot,
    "served_macro5_from_trace": m_srv, "served_domain_from_trace": d_srv,
    "first_sim_vs_trace_rel": chains[FIRST]["macro5"] / m_srv - 1.0,
    "checks": {"agreement_ge_0.97": eq / tot >= 0.97,
               "sim_within_0.5pct_of_trace": abs(chains[FIRST]["macro5"] / m_srv - 1.0) <= 0.005}}
summary["reproduction"]["passed"] = all(summary["reproduction"]["checks"].values())
N = len(prompts)
boff = np.tile(np.arange(NA), N)
dom = np.array([prompts[i]["domain"] for i in np.repeat(np.arange(N), NA)])
olen = np.repeat(np.array([pr["O"] for pr in prompts]), NA)
primary = boff <= olen - 16          # all 15 slots have a reference
anchored = boff < olen - 1           # every anchor of the output


def counts(mask, rc, rr):
    n = int(mask.sum())
    out = {"blocks": n, "longer": int((mask & (rc > rr)).sum()), "shorter": int((mask & (rc < rr)).sum()),
           "equal": int((mask & (rc == rr)).sum())}
    if n:
        out.update(share_longer=out["longer"] / n, share_shorter=out["shorter"] / n, share_equal=out["equal"] / n,
                   mean_run_ref=float(rr[mask].mean()), mean_run=float(rc[mask].mean()),
                   mean_diff=float((rc - rr)[mask].mean()))
    return out


summary["per_anchor"] = {}
for c, r in PAIRS:
    rc = A[f"{c}_run"].reshape(-1).astype(np.int64)
    rr = A[f"{r}_run"].reshape(-1).astype(np.int64)
    summary["per_anchor"][f"{c}:{r}"] = {"primary": counts(primary, rc, rr),
                                        "all_anchors": counts(anchored, rc, rr),
                                        "primary_by_domain": {d: counts(primary & (dom == d), rc, rr) for d in DOMAINS}}
summary["seconds"] = time.time() - t_start
json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2)
log("summary: " + "; ".join(f"{n} {chains[n]['macro5']:.4f}" for n in LABELS)
    + f"; reproduction {summary['reproduction']['passed']}")
print("COMPARE-DONE", flush=True)
