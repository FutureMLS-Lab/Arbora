#!/usr/bin/env python3
"""GPU check of the hidden-state server, against a running run_verifier.sh of GLM-5.3-Flash or MiniMax-M3.1-Flash:
  1. the first evaluation prompt followed by the target's own greedy answer (a line of eval/serving/clients/lossless_client.py
     output on a target-only server) goes in as token ids, the way the trainer asks (completions, max_tokens 1,
     return_token_ids);
  2. the file the connector writes: hidden states [tokens, slots, hidden], bf16, its token ids equal to the ones sent, every
     layer finite;
  3. the training target: argmax of lm_head(final norm(last layer)) at every answer position must be the answer's next token
     at >= 95% of the positions, with the target's final norm (GLM: a plain RMSNorm x * w; MiniMax: zero-centered, x * (1 + w)),
     and, for comparison, with the other form.
Run with the vLLM nightly env's python. Exit 1 on failure.

usage: check_verifier.py <glm-5.3-flash|minimax-m3.1-flash> <server url> <target dir> <prompt jsonl> <reference jsonl>
"""
import argparse
import fcntl
import json
import sys
import urllib.request

PRESETS = {
    "glm-5.3-flash": {"slots": [6, 15, 25, 34, 43, 45], "hidden": 4096, "lm_head": "lm_head.weight",
                      "norm": "model.language_model.norm.weight", "zero_centered": False},
    "minimax-m3.1-flash": {"slots": [6, 17, 27, 38, 48, 59, 60], "hidden": 6144, "lm_head": "language_model.lm_head.weight",
                           "norm": "language_model.model.norm.weight", "zero_centered": True},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("url")
    ap.add_argument("target")
    ap.add_argument("prompts")
    ap.add_argument("reference")
    a = ap.parse_args()
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    p = PRESETS[a.preset]
    n_slots = len(p["slots"])
    tok = AutoTokenizer.from_pretrained(a.target, trust_remote_code=True)
    row = json.loads(open(a.prompts).readline())
    answer = json.loads(open(a.reference).readline())
    assert answer["id"] == row["id"], (answer["id"], row["id"])
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["conversations"][:-1]]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    p_ids = tok(text)["input_ids"]
    o_ids = answer["output_ids"]
    ids = p_ids + o_ids[:-1]          # the last answer token is only a label
    req = urllib.request.Request(a.url + "/v1/completions", headers={"Content-Type": "application/json"}, data=json.dumps(
        {"model": a.target, "prompt": ids, "max_tokens": 1, "return_token_ids": True}).encode())
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    path = (r.get("kv_transfer_params") or {}).get("hidden_states_path")
    print(f"request: {len(p_ids)} prompt + {len(o_ids) - 1} answer tokens; kv_transfer_params path {path}")
    if path is None:
        print(f"FAIL: no hidden_states_path in the response: {str(r)[:300]}")
        return 1
    with open(path + ".lock") as lf:
        fcntl.flock(lf, fcntl.LOCK_SH)
        d = load_file(path, device="cpu")
    hs, tid = d["hidden_states"], d["token_ids"]
    print(f"file: hidden_states {tuple(hs.shape)} {hs.dtype}, token_ids {tuple(tid.shape)}")
    ok = tuple(hs.shape) == (len(ids), n_slots, p["hidden"]) and hs.dtype == torch.bfloat16
    ok &= tid.tolist() == ids
    rms = hs.float().pow(2).mean(dim=(0, 2)).sqrt().tolist()
    print(f"RMS per slot {p['slots']}:", " ".join(f"{x:.3g}" for x in rms))
    ok &= bool(torch.isfinite(hs.float()).all())

    idx = json.load(open(f"{a.target}/model.safetensors.index.json"))["weight_map"]

    def get(key):
        with safe_open(f"{a.target}/{idx[key]}", "pt") as f:
            return f.get_tensor(key).float()

    lm = get(p["lm_head"])
    w = get(p["norm"])
    eps = json.load(open(f"{a.target}/config.json"))["text_config"].get("rms_norm_eps", 1e-6)
    last = hs[len(p_ids) - 1:, n_slots - 1].float()           # positions whose next token is an answer token
    xn = last * torch.rsqrt(last.pow(2).mean(-1, keepdim=True) + eps)
    labels = torch.tensor(o_ids)
    forms = [("x * w", w), ("x * (1 + w)", 1.0 + w)]
    if p["zero_centered"]:
        forms.reverse()
    for k, (name, scale) in enumerate(forms):
        pred = (xn * scale) @ lm.T
        hit = (pred.argmax(-1) == labels).float().mean().item()
        print(f"final norm {name}: argmax = the target's next token at {hit:.1%} of {len(o_ids)} answer positions")
        if k == 0:
            ok &= hit >= 0.95
    print("check PASS" if ok else "check FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
