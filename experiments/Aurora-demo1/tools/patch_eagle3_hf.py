#!/usr/bin/env python3
"""Convert Aurora DCP checkpoints to SGLang-EAGLE3-compatible HF format.

Bypasses ``vendor/aurora/tools/convert_to_hf.py`` which in no-prune mode
drops the ``t2d`` / ``d2t`` vocab-mapping tensors (line 189) and writes
``draft_vocab_size = vocab_size`` = 151936 (line 212), causing SGLang's
EAGLE3 loader to assert ``loaded_weight.shape[output_dim]=32000 !=
self.org_vocab_size=151936``.

This script reads the DCP directly, strips the ``model_state.model.draft_model.``
key prefix, casts model weights to bfloat16 (training dtype), keeps t2d/d2t
as int, and writes a config.json based on ``scratch_draft_model/config.json``
with ``draft_vocab_size = 32000``. The result is what SGLang EAGLE3 expects.

Usage:
    # whole run (loops every iter_xxx/)
    python tools/patch_eagle3_hf.py \
        --run-dir experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42

    # single iter (debug)
    python tools/patch_eagle3_hf.py \
        --iter-dir .../checkpoints/iter_0000501

    # overwrite even if hf/config.json already shows draft_vocab_size=32000
    python tools/patch_eagle3_hf.py --run-dir <run> -f

Outputs:
    iter_xxx/hf/model.safetensors   (~1 GB at bfloat16)
    iter_xxx/hf/config.json         (draft_vocab_size=32000, vocab_size=151936)

Conda env: ``aurora`` (needs torch.distributed.checkpoint API).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

DCP_PREFIX = "model_state.model.draft_model."
DRAFT_VOCAB_SIZE = 32000  # phase6 / sequential / shuffled all use 32K draft vocab
INT_KEYS = ("t2d", "d2t")  # vocab-mapping tables, keep native int dtype


def load_dcp_state_dict(dcp_dir: Path) -> dict[str, torch.Tensor]:
    """Load all tensors from a DCP into a flat dict, preserving dtypes."""
    reader = dcp.FileSystemReader(str(dcp_dir))
    metadata = reader.read_metadata()
    sd: dict[str, torch.Tensor] = {}
    for k, meta in metadata.state_dict_metadata.items():
        sd[k] = torch.empty(meta.size, dtype=meta.properties.dtype)
    dcp.load(sd, storage_reader=reader)
    return sd


def already_converted(hf_dir: Path) -> bool:
    """Idempotency check: hf dir is fine iff config has draft_vocab_size=32000
    AND safetensors has both t2d and d2t."""
    cfg_path = hf_dir / "config.json"
    sf_path = hf_dir / "model.safetensors"
    if not cfg_path.exists() or not sf_path.exists():
        return False
    try:
        with cfg_path.open() as f:
            cfg = json.load(f)
        if cfg.get("draft_vocab_size") != DRAFT_VOCAB_SIZE:
            return False
    except Exception:
        return False
    # Inspect safetensors header for t2d/d2t presence (cheap, no full load)
    from safetensors import safe_open

    try:
        with safe_open(str(sf_path), framework="pt") as f:
            keys = set(f.keys())
        return {"t2d", "d2t"}.issubset(keys)
    except Exception:
        return False


def convert_one(iter_dir: Path, base_config_path: Path, force: bool) -> str:
    dcp_dir = iter_dir / "model"
    hf_dir = iter_dir / "hf"

    if not dcp_dir.is_dir():
        return f"skip: {dcp_dir} missing (not an Aurora ckpt?)"

    if already_converted(hf_dir) and not force:
        return f"skip: hf already correct (draft_vocab_size=32000 + t2d/d2t present)"

    # Load DCP
    sd = load_dcp_state_dict(dcp_dir)

    # Strip prefix; cast model weights to bfloat16, keep t2d/d2t as int
    weights: dict[str, torch.Tensor] = {}
    unexpected = []
    for k, v in sd.items():
        if not k.startswith(DCP_PREFIX):
            unexpected.append(k)
            continue
        new_k = k[len(DCP_PREFIX) :]
        v = v.contiguous()
        if new_k in INT_KEYS:
            weights[new_k] = v
        else:
            weights[new_k] = v.to(torch.bfloat16)
    if unexpected:
        print(
            f"  warning: {len(unexpected)} unexpected DCP keys (no '{DCP_PREFIX}' prefix); "
            f"first: {unexpected[:3]}"
        )

    # Sanity-check critical keys
    for required in ("t2d", "d2t", "lm_head.weight", "embed_tokens.weight"):
        if required not in weights:
            return f"FAIL: missing required key {required} after prefix strip"

    lm = weights["lm_head.weight"]
    if lm.shape[0] != DRAFT_VOCAB_SIZE:
        return (
            f"FAIL: lm_head.weight shape[0]={lm.shape[0]} != "
            f"DRAFT_VOCAB_SIZE={DRAFT_VOCAB_SIZE} — assumption broken"
        )

    # Write outputs
    hf_dir.mkdir(parents=True, exist_ok=True)

    sf_path = hf_dir / "model.safetensors"
    save_file(weights, str(sf_path))
    sf_size_gb = sf_path.stat().st_size / 1e9

    with base_config_path.open() as f:
        cfg = json.load(f)
    cfg["draft_vocab_size"] = DRAFT_VOCAB_SIZE
    cfg["dtype"] = "bfloat16"
    cfg["tie_word_embeddings"] = False
    cfg_path = hf_dir / "config.json"
    with cfg_path.open("w") as f:
        json.dump(cfg, f, indent=2)

    return (
        f"OK: {len(weights)} keys, "
        f"safetensors={sf_size_gb:.2f}GB, "
        f"draft_vocab_size={DRAFT_VOCAB_SIZE}"
    )


def find_iter_dirs(run_dir: Path) -> list[Path]:
    base = run_dir / "checkpoints"
    if not base.exists():
        raise FileNotFoundError(f"{base} does not exist")
    return sorted(
        d for d in base.iterdir() if d.is_dir() and d.name.startswith("iter_")
    )


def find_base_config(iter_dir: Path) -> Path:
    """Locate scratch_draft_model/config.json by walking up from iter_dir."""
    # iter_dir = <run_dir>/checkpoints/iter_xxx
    run_dir = iter_dir.parent.parent
    candidate = run_dir / "scratch_draft_model" / "config.json"
    if not candidate.exists():
        raise FileNotFoundError(
            f"could not find scratch_draft_model/config.json under {run_dir}; "
            f"tried {candidate}"
        )
    return candidate


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--run-dir",
        type=Path,
        help="run dir, e.g. checkpoints/phase6_codetwice_seed42 (loops all iter_xxx)",
    )
    g.add_argument(
        "--iter-dir", type=Path, help="single iter dir, e.g. .../iter_0000501"
    )
    ap.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="config.json template (default: <run>/scratch_draft_model/config.json)",
    )
    ap.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="redo even if already-converted check passes",
    )
    args = ap.parse_args()

    if args.iter_dir:
        targets = [args.iter_dir]
    else:
        targets = find_iter_dirs(args.run_dir)

    base_cfg = args.base_config or find_base_config(targets[0])
    print(f"Total iter dirs: {len(targets)}; base config: {base_cfg}", flush=True)

    n_ok = n_skip = n_fail = 0
    for i, d in enumerate(targets, 1):
        try:
            msg = convert_one(d, base_cfg, args.force)
        except Exception as e:
            msg = f"FAIL: {type(e).__name__}: {e}"
            n_fail += 1
        else:
            if msg.startswith("OK"):
                n_ok += 1
            elif msg.startswith("FAIL"):
                n_fail += 1
            else:
                n_skip += 1
        print(f"[{i}/{len(targets)}] {d.name}: {msg}", flush=True)
    print(f"--- summary: ok={n_ok}, skip={n_skip}, fail={n_fail} ---")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
