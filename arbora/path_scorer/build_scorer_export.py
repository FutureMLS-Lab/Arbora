#!/usr/bin/env python3
"""Serving drafter with a trained path scorer: copies <base>/config.json and writes <out>/model.safetensors = the base
drafter's tensors with candidate_selector.{predecessor_codebook, successor_codebook, hidden_projection.weight} taken from
<scorer> (cast to the base dtype). Every other tensor is the base's, so only the scores of the path scorer change.
Used for the Qwen3.8-27B drafter and Arbora experts and for the released drafters and Arbora experts of the other targets
(arbora/run.sh <target> serving-files).

usage: build_scorer_export.py <base drafter dir> <scorer .safetensors> <out dir> [--prefix candidate_selector.]

base    drafter in the SGLang (z-lab) layout, e.g. a released DFlash2 drafter or the output of export_d2_for_sglang.py
scorer  safetensors holding the three tensors under --prefix: the path-scorer.safetensors that extract_selector.py
        writes from a path-scorer run (arbora/run.sh <target> serving-files), <name>.safetensors of
        train_qwen3_8b.py, or the path-scorer file of a released weights repository
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="base drafter dir (config.json + model.safetensors)")
    ap.add_argument("scorer", help="safetensors with the trained path scorer")
    ap.add_argument("out", help="new output dir")
    ap.add_argument("--prefix", default="candidate_selector.", help="tensor prefix in <scorer>")
    a = ap.parse_args()
    import os
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    os.makedirs(a.out, exist_ok=False)
    with safe_open(a.scorer, "pt") as f:
        sel = {"candidate_selector." + k[len(a.prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(a.prefix)}
    assert len(sel) == 3, sorted(sel)
    tensors = {}
    meta = {"format": "pt"}
    if os.path.exists(os.path.join(a.base, "model.safetensors")):
        with safe_open(os.path.join(a.base, "model.safetensors"), "pt") as f:
            meta = f.metadata() or meta
            base = {k: f.get_tensor(k) for k in f.keys()}
    else:   # an hf/ export of a DFlash2 run here (upstream TorchSpec writes pytorch_model.bin)
        import torch
        base = torch.load(os.path.join(a.base, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    for k, t in base.items():
        if k in sel:
            assert sel[k].shape == t.shape, (k, sel[k].shape, t.shape)
            t = sel[k].to(t.dtype)
        tensors[k] = t.contiguous()
    missing = set(sel) - set(tensors)
    assert not missing, missing
    save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata=meta)
    import json

    with open(os.path.join(a.base, "config.json")) as f:
        cfg = json.load(f)
    if "dflash_config" in cfg and cfg.get("v_head_dim") not in (None, cfg.get("head_dim")):
        # a DFlash2 drafter's V heads are as wide as its K heads. The trainer's export writes its config default (128)
        # as v_head_dim, and SGLang sizes the drafter's KV pool by it: too narrow for a drafter with wider heads
        # (Gemma-4-31B-it: 256) once the drafts' own K/V rows are stored (several drafts per request).
        cfg["v_head_dim"] = cfg["head_dim"]
        with open(os.path.join(a.out, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
    else:
        shutil.copy(os.path.join(a.base, "config.json"), os.path.join(a.out, "config.json"))
    print("wrote", a.out, "tensors", len(tensors), "replaced", sorted(sel))


if __name__ == "__main__":
    main()
