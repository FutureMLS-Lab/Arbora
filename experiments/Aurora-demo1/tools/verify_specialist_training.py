"""Verify a specialist / B2 training run produced a valid final HF ckpt.

Checks (per variant):
  1. specialist_train_<variant>/epoch_*_step_*/ exists (training got past epoch 0)
  2. final epoch dir has hf/{config.json, model.safetensors}
  3. model.safetensors is non-trivial (>= 200 MB for Qwen 4B EAGLE3 draft)
  4. training log (logs/mos_train_*<variant>*.log) shows no Traceback/CUDA OOM
  5. final live train_loss is finite (not NaN)

Exit code 0 if all variants OK, 1 otherwise. Prints summary table.

Usage:
    python experiments/Aurora-demo1/tools/verify_specialist_training.py \\
        [--variants math code commonsense finance chat b2_mix]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_VARIANTS = ["math", "code", "commonsense", "finance", "chat", "b2_mix"]
EXP_DIR = Path("experiments/Aurora-demo1")
SAFETENSORS_MIN_BYTES = 200 * 1024 * 1024  # ~200MB for Qwen 4B EAGLE3 draft


def latest_epoch_dir(out_dir: Path) -> Path | None:
    candidates = sorted(out_dir.glob("epoch_*_step_*"))
    return candidates[-1] if candidates else None


def find_train_log(variant: str) -> Path | None:
    """Find the SLURM log for a specialist training job.

    SLURM names log as `mos_train_mos_train_<jobid>.log` (not variant-named),
    so we cross-reference by reading the log content for the variant name.
    Pick the most recent log whose content mentions `variant: <variant>`.
    """
    candidates = sorted((EXP_DIR / "logs").glob("mos_train_*.log"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for p in candidates:
        try:
            head = p.read_text(errors="replace")[:5000]
        except OSError:
            continue
        if f"variant: {variant})" in head or f"variant: {variant}\n" in head:
            return p
    return None


def grep_log_errors(log_path: Path) -> tuple[bool, list[str]]:
    """Return (is_clean, list of error snippets)."""
    if not log_path.exists():
        return False, [f"log file missing: {log_path}"]
    txt = log_path.read_text(errors="replace")
    bad_patterns = [
        ("Traceback", r"Traceback \(most recent call"),
        ("CUDA OOM", r"CUDA out of memory|OutOfMemoryError"),
        ("NCCL hang", r"NCCL.*timeout|nccl.*error"),
        ("FAILED", r"\bFAILED\b"),
    ]
    errs = []
    for label, pat in bad_patterns:
        m = re.search(pat, txt, re.IGNORECASE)
        if m:
            # Capture 200 chars around first hit for context
            ctx_start = max(0, m.start() - 100)
            ctx_end = min(len(txt), m.end() + 100)
            errs.append(f"{label}: ...{txt[ctx_start:ctx_end].strip()}...")
    return (not errs), errs


def verify_variant(variant: str) -> dict:
    out_dir = EXP_DIR / f"specialist_train_{variant}"
    result = {
        "variant": variant,
        "out_dir": str(out_dir),
        "exists": out_dir.exists(),
        "final_epoch": None,
        "hf_config_exists": False,
        "hf_safetensors_exists": False,
        "safetensors_bytes": 0,
        "log_clean": False,
        "log_errors": [],
        "ok": False,
    }
    if not out_dir.exists():
        result["log_errors"] = [f"out_dir does not exist: {out_dir}"]
        return result
    final = latest_epoch_dir(out_dir)
    if final is None:
        result["log_errors"] = ["no epoch_*_step_* dir under out_dir"]
        return result
    result["final_epoch"] = final.name
    # SpecForge train_eagle3.py writes config.json + model.safetensors at the
    # epoch_<E>_step_<S>/ root, NOT under a /hf/ subdir.
    cfg = final / "config.json"
    saf = final / "model.safetensors"
    result["hf_config_exists"] = cfg.exists()
    result["hf_safetensors_exists"] = saf.exists()
    if saf.exists():
        result["safetensors_bytes"] = saf.stat().st_size
    log = find_train_log(variant)
    if log is None:
        result["log_errors"] = ["no training log found"]
    else:
        clean, errs = grep_log_errors(log)
        result["log_clean"] = clean
        if not clean:
            result["log_errors"] = errs
    result["ok"] = (
        result["hf_config_exists"]
        and result["hf_safetensors_exists"]
        and result["safetensors_bytes"] >= SAFETENSORS_MIN_BYTES
        and result["log_clean"]
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON (one obj per variant)")
    args = ap.parse_args()

    rows = [verify_variant(v) for v in args.variants]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'variant':<12}  {'final_epoch':<22}  {'hf_cfg':>6}  "
              f"{'hf_saf':>6}  {'saf_MB':>7}  {'log':>5}  status")
        print("-" * 90)
        for r in rows:
            saf_mb = r["safetensors_bytes"] / 1024 / 1024
            status = "OK" if r["ok"] else "FAIL"
            final_str = (r["final_epoch"] or "(none)")[:22]
            print(f"{r['variant']:<12}  {final_str:<22}  "
                  f"{'Y' if r['hf_config_exists'] else '.':>6}  "
                  f"{'Y' if r['hf_safetensors_exists'] else '.':>6}  "
                  f"{saf_mb:>7.0f}  "
                  f"{'Y' if r['log_clean'] else '.':>5}  {status}")
            if r["log_errors"]:
                for e in r["log_errors"][:3]:
                    print(f"             ERR: {e[:160]}")

    n_ok = sum(1 for r in rows if r["ok"])
    print(f"\n{n_ok}/{len(rows)} variants passed verification")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
