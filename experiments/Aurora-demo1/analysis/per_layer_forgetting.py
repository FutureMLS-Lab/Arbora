#!/usr/bin/env python3
"""Per-layer forgetting analysis for Aurora online-trained EAGLE3 draft.

Hypothesis: forgetting concentrates in specific layer types (e.g., MLP
gate/down or final attention) rather than uniformly across the speculator.
A per-layer Frobenius-movement heatmap (segment × layer-type) is the
"we looked deeper" signal for measurement-paper bar.

For each consecutive checkpoint pair (iter_N, iter_{N+save_interval}):
  movement_t = || W_{N+save_interval} - W_N ||_F  (per layer-type group)
Normalize by ||W_N||_F → fraction-of-norm movement per save_interval.
Then aggregate consecutive movements by segment (via timestamp lookup).

Layer-type groups (from EAGLE3 draft safetensors):
  embed     = embed_tokens.weight
  fc        = fc.weight  (input projection from target hidden)
  attn_qkv  = midlayer.self_attn.{q,k,v}_proj.weight
  attn_out  = midlayer.self_attn.o_proj.weight
  mlp_gate  = midlayer.mlp.gate_proj.weight
  mlp_up    = midlayer.mlp.up_proj.weight
  mlp_down  = midlayer.mlp.down_proj.weight
  layernorm = midlayer.{input,post_attention,hidden}_norm.weight + norm.weight
  lm_head   = lm_head.weight

Outputs:
  CSV: per-(seg_idx, layer_group) mean Frobenius-fraction movement
  PNG: heatmap (segments × layer_groups, colored by movement magnitude)

Usage:
  python analysis/per_layer_forgetting.py \\
      --run-dir experiments/Aurora-demo1/checkpoints/phase6_4round_codereuse_seed42 \\
      --tsv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/acc_len_per_step.tsv \\
      --timeline experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/traffic_timeline.csv \\
      --out-dir experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42
"""
from __future__ import annotations

import argparse
import csv
import datetime
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import safe_open

# Layer-type → list of safetensor key patterns (regex-style endswith).
LAYER_GROUPS: dict[str, list[str]] = {
    "embed":     ["embed_tokens.weight"],
    "fc":        ["fc.weight"],
    "attn_q":    ["midlayer.self_attn.q_proj.weight"],
    "attn_k":    ["midlayer.self_attn.k_proj.weight"],
    "attn_v":    ["midlayer.self_attn.v_proj.weight"],
    "attn_o":    ["midlayer.self_attn.o_proj.weight"],
    "mlp_gate":  ["midlayer.mlp.gate_proj.weight"],
    "mlp_up":    ["midlayer.mlp.up_proj.weight"],
    "mlp_down":  ["midlayer.mlp.down_proj.weight"],
    "layernorm": [
        "midlayer.input_layernorm.weight",
        "midlayer.post_attention_layernorm.weight",
        "midlayer.hidden_norm.weight",
        "norm.weight",
    ],
    "lm_head":   ["lm_head.weight"],
}
GROUP_ORDER = list(LAYER_GROUPS.keys())


def list_iters(run_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted [(iter_step, iter_dir/hf), ...] for all iter_*/hf dirs."""
    out: list[tuple[int, Path]] = []
    for d in sorted((run_dir / "checkpoints").glob("iter_*")):
        hf = d / "hf"
        if not (hf / "model.safetensors").exists():
            continue
        m = re.match(r"iter_(\d+)", d.name)
        if m:
            out.append((int(m.group(1)), hf))
    return out


def load_state(hf_dir: Path) -> dict[str, torch.Tensor]:
    """Load safetensors; cast to fp32 for stable Frobenius."""
    out: dict[str, torch.Tensor] = {}
    with safe_open(hf_dir / "model.safetensors", framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            # Skip int tensors (t2d / d2t are vocab mappings, not weights)
            if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                continue
            out[k] = t.to(torch.float32)
    return out


def frob_diff_by_group(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]
) -> dict[str, float]:
    """Per-layer-group ||a - b||_F / ||a||_F (fraction movement)."""
    out: dict[str, float] = {}
    for group, key_list in LAYER_GROUPS.items():
        diff_sq = 0.0
        norm_sq = 0.0
        for kkey in key_list:
            if kkey not in a or kkey not in b:
                continue
            wa, wb = a[kkey], b[kkey]
            diff_sq += float(((wb - wa) ** 2).sum().item())
            norm_sq += float((wa ** 2).sum().item())
        if norm_sq > 0:
            out[group] = (diff_sq ** 0.5) / (norm_sq ** 0.5)
        else:
            out[group] = 0.0
    return out


_TS_PATTERNS = [
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})[.,](\d+)\]?"),
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})()\]?"),
]


def _parse_ts(line: str) -> float | None:
    for pat in _TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        try:
            dt = datetime.datetime.strptime(
                f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S"
            )
            if m.group(3):
                dt += datetime.timedelta(
                    milliseconds=int(m.group(3).ljust(3, "0")[:3])
                )
            return dt.timestamp()
        except ValueError:
            return None
    return None


def parse_step_to_unix(tsv_path: Path) -> dict[int, float]:
    """trainer step → unix timestamp from acc_len_per_step.tsv."""
    out: dict[int, float] = {}
    step_pat = re.compile(r"Training:\s*(\d+)step\s*\[")
    with open(tsv_path) as f:
        for line in f:
            m_step = step_pat.search(line)
            if not m_step:
                continue
            step = int(m_step.group(1))
            ts = _parse_ts(line)
            if ts is None:
                continue
            # First-seen wins (rank-duplicated rows have same step).
            if step not in out:
                out[step] = ts
    return out


def load_segments(timeline_path: Path) -> list[tuple[str, int, int]]:
    rows = list(csv.DictReader(open(timeline_path)))
    out: list[tuple[str, int, int]] = []
    for r in rows:
        ec = (r.get("exit_code") or "").strip()
        if ec and ec != "0":
            continue
        out.append(
            (r["segment"], int(r["start_unix"]), int(r["end_unix"]))
        )
    return out


def step_to_segment(
    step: int, step_to_unix: dict[int, float],
    segs: list[tuple[str, int, int]]
) -> int:
    """Return seg_idx for the given trainer step (-1 if outside any segment).

    Uses nearest-step lookup if exact step missing in tsv (rank-duplication).
    """
    if step in step_to_unix:
        ts = step_to_unix[step]
    else:
        # find nearest step
        keys = sorted(step_to_unix.keys())
        if not keys:
            return -1
        idx = np.searchsorted(keys, step)
        if idx == 0:
            ts = step_to_unix[keys[0]]
        elif idx >= len(keys):
            ts = step_to_unix[keys[-1]]
        else:
            ts = step_to_unix[keys[idx - 1]]
    for i, (_, t0, t1) in enumerate(segs):
        if t0 <= ts <= t1:
            return i
    return -1


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def plot_heatmap(
    seg_movement: dict[tuple[int, str], list[float]],
    segs: list[tuple[str, int, int]],
    out_path: Path,
    run_tag: str,
) -> None:
    """seg × group heatmap of mean Frobenius-fraction movement.

    Color: bin movement / sum across all groups for that seg → relative
    contribution per layer. Plus an absolute-magnitude side bar."""
    setup_style()
    n_segs = len(segs)
    n_groups = len(GROUP_ORDER)

    # Build matrix: rows = segs, cols = groups. Value = mean Frobenius fraction.
    M = np.full((n_segs, n_groups), np.nan)
    for (sidx, group), vals in seg_movement.items():
        if 0 <= sidx < n_segs and group in GROUP_ORDER:
            j = GROUP_ORDER.index(group)
            M[sidx, j] = float(np.mean(vals)) if vals else np.nan

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(13, 5 + n_segs * 0.15),
        gridspec_kw={"width_ratios": [3.5, 1.0]},
        sharey=True,
    )

    # Heatmap (relative within row): each row sums to 1 (fraction of total
    # movement contributed by each layer in that segment)
    M_rel = np.full_like(M, np.nan)
    for i in range(n_segs):
        row = M[i]
        if np.isnan(row).all():
            continue
        s = np.nansum(row)
        if s > 0:
            M_rel[i] = row / s
    im = ax_hm.imshow(M_rel, aspect="auto", cmap="inferno_r", vmin=0,
                      vmax=np.nanmax(M_rel) if not np.isnan(M_rel).all() else 1)
    ax_hm.set_xticks(range(n_groups))
    ax_hm.set_xticklabels(GROUP_ORDER, rotation=45, ha="right")
    ax_hm.set_yticks(range(n_segs))
    ax_hm.set_yticklabels([f"seg{i}: {segs[i][0]}" for i in range(n_segs)],
                          fontsize=8)
    ax_hm.set_title("Per-layer relative movement contribution per segment\n"
                    "(row-normalized: fraction of seg's total Frobenius movement)")
    ax_hm.set_xlabel("layer-type group")
    fig.colorbar(im, ax=ax_hm, fraction=0.04, pad=0.02,
                 label="movement fraction (sums to 1 per row)")

    # Annotate cells
    for i in range(n_segs):
        for j in range(n_groups):
            v = M_rel[i, j]
            if not np.isnan(v):
                ax_hm.text(j, i, f"{v:.2f}", ha="center", va="center",
                           fontsize=7, color="white" if v > 0.18 else "black")

    # Side bar: total abs movement per seg (sum across all layers)
    seg_totals = np.nansum(M, axis=1)
    ax_bar.barh(range(n_segs), seg_totals, color="#1f77b4",
                edgecolor="white", linewidth=0.5, alpha=0.85)
    for i, v in enumerate(seg_totals):
        if not np.isnan(v):
            ax_bar.text(v, i, f"  {v:.4f}", va="center", fontsize=8)
    ax_bar.set_xlabel("total ||ΔW||_F / ||W||_F\n(sum of all layer groups, per-save_interval averaged)")
    ax_bar.set_title("Per-seg total movement magnitude")
    ax_bar.invert_yaxis()  # match heatmap row order

    fig.suptitle(
        f"{run_tag}: per-layer Frobenius movement per training segment\n"
        f"Reveals which layer types dominate gradient updates during "
        f"each domain-specific training segment",
        fontsize=12, fontweight="bold", y=1.005,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  PNG: {out_path}")


def render_only_from_csv(csv_path: Path, timeline_path: Path,
                          out_path: Path, run_tag: str) -> None:
    """Reload CSV from a previous run and re-render heatmap PNG only.
    Skips the heavy Frobenius compute (~3h) — useful when only the plot
    needs fixing (e.g., colormap)."""
    segs = load_segments(timeline_path)
    seg_movement: dict[tuple[int, str], list[float]] = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            sidx = int(r["seg_idx"])
            group = r["layer_group"]
            n = int(r["n_ckpt_pairs"])
            mean = float(r["mean_frob_frac"])
            # Reconstruct as a list with the right count + mean (sufficient
            # for plot_heatmap which just averages).
            seg_movement[(sidx, group)] = [mean] * max(n, 1)
    plot_heatmap(seg_movement, segs, out_path, run_tag)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run-dir", required=False, type=Path, default=None,
                    help="checkpoint dir (contains checkpoints/iter_*); "
                         "omit + use --render-only-from-csv to skip recompute")
    ap.add_argument("--tsv", required=False, type=Path, default=None,
                    help="acc_len_per_step.tsv for step→unix mapping (skipped in render-only)")
    ap.add_argument("--timeline", required=True, type=Path,
                    help="traffic_timeline.csv for unix→segment mapping")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="output directory for CSV + PNG")
    ap.add_argument("--render-only-from-csv", required=False, type=Path,
                    default=None,
                    help="path to existing per_layer_forgetting.csv; "
                         "render heatmap PNG without recomputing Frobenius "
                         "(use after a colormap/render-side fix)")
    args = ap.parse_args()

    if args.render_only_from_csv is not None:
        # Skip the heavy compute, re-render PNG from existing CSV.
        run_tag = args.render_only_from_csv.parent.name
        render_only_from_csv(args.render_only_from_csv, args.timeline,
                              args.out_dir / "per_layer_forgetting_heatmap.png",
                              run_tag)
        return 0

    if args.run_dir is None or args.tsv is None:
        print("FATAL: --run-dir + --tsv required (or use --render-only-from-csv)",
              file=sys.stderr)
        return 1

    iters = list_iters(args.run_dir)
    if len(iters) < 2:
        print(f"FATAL: need at least 2 ckpts, got {len(iters)}", file=sys.stderr)
        return 1
    print(f"Found {len(iters)} ckpts; iter range "
          f"[{iters[0][0]}, {iters[-1][0]}]")

    step_to_unix = parse_step_to_unix(args.tsv)
    segs = load_segments(args.timeline)
    print(f"Loaded {len(step_to_unix)} step→ts entries, {len(segs)} segments")

    # seg_movement[(seg_idx, group)] = list of fraction-movement values for
    # consecutive ckpt pairs whose midpoint falls in that segment.
    seg_movement: dict[tuple[int, str], list[float]] = defaultdict(list)
    prev_step, prev_state = iters[0][0], load_state(iters[0][1])
    for i, (step, hf_dir) in enumerate(iters[1:], start=1):
        cur_state = load_state(hf_dir)
        movements = frob_diff_by_group(prev_state, cur_state)
        # Use midpoint step for segment lookup
        mid_step = (prev_step + step) // 2
        sidx = step_to_segment(mid_step, step_to_unix, segs)
        for group, val in movements.items():
            seg_movement[(sidx, group)].append(val)
        if (i % 20) == 0 or i == len(iters) - 1:
            print(f"  [{i}/{len(iters) - 1}] step {prev_step}→{step} (mid {mid_step}, seg {sidx})")
        prev_step, prev_state = step, cur_state

    # Write CSV
    csv_path = args.out_dir / "per_layer_forgetting.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seg_idx", "segment_name", "layer_group", "n_ckpt_pairs",
                    "mean_frob_frac", "std_frob_frac"])
        for (sidx, group), vals in sorted(seg_movement.items()):
            seg_name = segs[sidx][0] if 0 <= sidx < len(segs) else "outside"
            w.writerow([sidx, seg_name, group, len(vals),
                        f"{np.mean(vals):.6f}",
                        f"{np.std(vals):.6f}" if len(vals) > 1 else "0.0"])
    print(f"  CSV: {csv_path}")

    plot_heatmap(seg_movement, segs,
                 args.out_dir / "per_layer_forgetting_heatmap.png",
                 args.run_dir.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
