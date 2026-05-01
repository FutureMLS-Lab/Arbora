#!/usr/bin/env python3
"""Patch Aurora DCP→HF outputs so SGLang's EAGLE3 loader accepts them.

Aurora's vendor `tools/convert_to_hf.py` in no-prune mode drops the t2d / d2t
vocab-mapping tensors (line 189–190) and writes ``draft_vocab_size = vocab_size``
(151936) instead of the trained pruned size (32000). SGLang then asserts on
``loaded_weight.shape[output_dim] != self.org_vocab_size``.

This script keeps the existing HF outputs (model.safetensors with the trained
weights, including the correctly-sized 32 000-row lm_head) and only:

  1. Reads t2d / d2t back from the DCP
  2. Appends them to the safetensors
  3. Patches config.json: ``draft_vocab_size`` → 32 000, ``dtype`` → bfloat16

Idempotent: skip iter_dirs whose safetensors already has both keys (unless -f).

Usage:
    python tools/patch_eagle3_hf.py \
        --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42

    # single iter (debug)
    python tools/patch_eagle3_hf.py \
        --iter-dir experiments/Aurora-demo1/checkpoints/.../iter_0000501

    # overwrite even if t2d/d2t already present
    python tools/patch_eagle3_hf.py --run-dir <run> -f
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file


DCP_PREFIX = "model_state.model.draft_model."
DRAFT_VOCAB_SIZE = 32000  # phase6 / sequential / shuffled all use 32K draft vocab


def load_t2d_d2t(dcp_dir: Path) -> dict[str, torch.Tensor]:
    """Read just the t2d / d2t tensors from a DCP directory (no full model load)."""
    reader = dcp.FileSystemReader(str(dcp_dir))
    metadata = reader.read_metadata()
    needed = [f"{DCP_PREFIX}t2d", f"{DCP_PREFIX}d2t"]
    sd: dict[str, torch.Tensor] = {}
    for k in needed:
        if k not in metadata.state_dict_metadata:
            raise KeyError(f"DCP {dcp_dir} missing key {k}")
        meta = metadata.state_dict_metadata[k]
        sd[k] = torch.empty(meta.size, dtype=meta.properties.dtype)
    dcp.load(sd, storage_reader=reader)
    return {
        "t2d": sd[f"{DCP_PREFIX}t2d"].contiguous(),
        "d2t": sd[f"{DCP_PREFIX}d2t"].contiguous(),
    }


def patch_one(iter_dir: Path, force: bool) -> str:
    dcp_dir = iter_dir / "model"
    hf_dir = iter_dir / "hf"
    sf_path = hf_dir / "model.safetensors"
    cfg_path = hf_dir / "config.json"

    if not sf_path.exists():
        return f"skip: {sf_path} missing — run convert_to_hf first"
    if not dcp_dir.exists():
        return f"skip: {dcp_dir} missing"
    if not cfg_path.exists():
        return f"skip: {cfg_path} missing"

    weights = load_file(str(sf_path))
    has_both = "t2d" in weights and "d2t" in weights
    if has_both and not force:
        return f"skip: t2d & d2t already present (use -f to redo)"

    extra = load_t2d_d2t(dcp_dir)
    weights["t2d"] = extra["t2d"]
    weights["d2t"] = extra["d2t"]

    save_file(weights, str(sf_path))
    sf_size_gb = sf_path.stat().st_size / 1e9

    with cfg_path.open() as f:
        cfg = json.load(f)
    cfg["draft_vocab_size"] = DRAFT_VOCAB_SIZE
    cfg["dtype"] = "bfloat16"
    cfg["tie_word_embeddings"] = False
    with cfg_path.open("w") as f:
        json.dump(cfg, f, indent=2)

    return (
        f"OK: t2d {tuple(extra['t2d'].shape)} {extra['t2d'].dtype}, "
        f"d2t {tuple(extra['d2t'].shape)} {extra['d2t'].dtype}, "
        f"safetensors={sf_size_gb:.2f} GB, draft_vocab_size=32000"
    )


def find_iter_dirs(run_dir: Path) -> list[Path]:
    base = run_dir / "checkpoints"
    if not base.exists():
        raise FileNotFoundError(f"{base} does not exist")
    return sorted(d for d in base.iterdir() if d.is_dir() and d.name.startswith("iter_"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path,
                   help="run dir, e.g. checkpoints/phase6_codetwice_seed42 (loops all iter_xxx)")
    g.add_argument("--iter-dir", type=Path,
                   help="single iter dir, e.g. .../iter_0000501")
    ap.add_argument("-f", "--force", action="store_true",
                    help="redo even if t2d/d2t already present in safetensors")
    args = ap.parse_args()

    if args.iter_dir:
        targets = [args.iter_dir]
    else:
        targets = find_iter_dirs(args.run_dir)

    print(f"Total iter dirs: {len(targets)}", flush=True)
    n_ok = n_skip = n_fail = 0
    for i, d in enumerate(targets, 1):
        try:
            msg = patch_one(d, args.force)
        except Exception as e:
            msg = f"FAIL: {type(e).__name__}: {e}"
            n_fail += 1
        else:
            if msg.startswith("OK"):
                n_ok += 1
            else:
                n_skip += 1
        print(f"[{i}/{len(targets)}] {d.name}: {msg}", flush=True)
    print(f"--- summary: ok={n_ok}, skip={n_skip}, fail={n_fail} ---")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
