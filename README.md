# Domain-shift Forgetting in Online Speculative Decoding

**Repository for the EMNLP submission "Domain-shift Forgetting in Online Speculative Decoding"** — a systematic study of capability forgetting that emerges when EAGLE3 draft models are trained online (Aurora / `togethercomputer/aurora`) against non-stationary, domain-mixed inference traffic. The headline result: under byte-identical re-exposure of the *same* code prompts, the live accept-length drop scales with the number of intervening non-code segments by a factor of **18×** (seed=42) / **16.5×** (seed=43) — direct, cross-seed-stable evidence that domain-shift forgetting is real, isolation-driven, and that shortening the gap between same-domain segments is an effective mitigation.

## Status

| | |
|---|---|
| Venue | EMNLP submission (deadline 2026-05-26) — paper near final; §6 MoS mitigation B2 baseline still benchmarking |
| Working branch | `claude/phase8-replay-mitigation` (GitHub `ryanw0608/SpecForge-1`); CI lint passing through commit `aabfea5`. |
| Cross-seed replicate | seed=42 complete; seed=43 **4/4 runs done** (codetwice / 4round / sequential / shuffled). Headline 18× / 16.5× isolation ratio (Fig 15) is cross-seed verified. |
| Cross-target replicate | Llama-3.1-8B sequential / codetwice / 4round all complete; isolation effect **2.5× absolute** vs Qwen 4B (Fig 20 / Fig 15-Llama). |
| §6 MoS mitigation | MoS-Oracle bench complete: OVERALL AL 2.83 vs B1 sequential R2 2.38 = **+0.45 on 5/5 domains** (preliminary). Same-compute B2 baseline RUNNING. |
| Frozen training pipeline | `specforge/core/`, `scripts/train_eagle3.py`, `experiments/Aurora-demo1/_run_aurora_core.sh` are frozen for cross-seed reproducibility. |

## Headline figures

All paths are relative to the repository root. AL = raw SGLang `accept_length` (same scale as trainer `simulated_acc_len` in this codebase; see `experiments/Aurora-demo1/README.md` §7).

| Fig | Path | Caption |
|---|---|---|
| **15** | `experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png` | **The headline.** Same byte-identical code prompts, two isolation regimes: back-to-back (codetwice, drop = −0.022) vs four non-code segments interleaved (4round, drop = −0.388) → **18× \|drop\| ratio** (seed=42; drop = next − prev, negative = forgot). seed=43 sibling at `phase6_anchor_isolation_comparison_seed43.png` reproduces a 16.5× ratio. |
| 1 | `experiments/draft-demo2/figures_v2/matrix.png` | 7×5 offline cross-domain accept-length matrix establishing the §5.1 prerequisite that AL degradation is a *capability* phenomenon, not a vocab-coverage one. |
| 11 | `experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/al_segment_bins_pct.png` | Live-AL trajectory across 20 segments (4 rounds × 5 domains) with code anchor reused round-to-round; visualizes saturating cross-round dynamics underlying RQ2. |

The full figure index (Figs 1–37 — covering Phase 6 codetwice / 4round, Phase 7 Llama cross-target, Phase 8 MoS mitigation, plus seed=43 cross-seed siblings and per-experiment supplements) lives in `experiments/Aurora-demo1/Outline.md` Appendix A.

## Repository structure

```
.
├── specforge/                   # SpecForge training package (frozen for cross-seed runs)
│   ├── core/                    # EAGLE3 trainer, loss, online-callback hooks
│   ├── modeling/                # draft architecture (LlamaForCausalLMEagle3)
│   ├── data/, layers/, ...
├── scripts/                     # train_eagle3.py, bench_*, prepare_data, viz
├── benchmarks/                  # bench_eagle3.py and bench harnesses
├── configs/                     # qwen3-4b-eagle3.json (Qwen3-4B + 1-layer EAGLE3 draft)
├── experiments/
│   ├── Aurora-demo1/            # MAIN experiments (Phase 3 sequential/shuffled, Phase 6 codetwice/4round/Fig 15)
│   │   ├── Outline.md           # paper outline + figure index — truth source
│   │   ├── README.md            # phase log + command history (~520 lines)
│   │   ├── figures/             # tracked PNGs + summary.txt per run
│   │   ├── analysis/            # forgetting metrics, frozen-eval, per-token α_k
│   │   ├── setup_aurora.sh      # one-shot Aurora env + vendor pin
│   │   └── vendor/aurora/       # gitignored; populated by setup_aurora.sh
│   ├── draft-demo2/             # 7×5 cross-domain capability matrix + vocab-coverage ablation (§5.1 prereq)
│   ├── draft-demo1/             # SpecForge pipeline-validation run (Phase 3, pre-Aurora)
│   ├── flash-v2/                # SpecForge attention-backend ablation (Phase 2)
│   └── flex-v2/                 # idem, FlexAttention arm
├── jobs/                        # cluster utility sbatch scripts (flash-attn build, etc.)
├── AGENTS.md                    # operational manual (cluster, env, agent rules)
├── requirements.txt             # SpecForge env pin
└── pyproject.toml               # SpecForge package
```

## Quickstart for reproduction

The full reproduction recipe (sbatch headers, segment configurations, seed sweeps) lives in `experiments/Aurora-demo1/README.md`. The short version:

```bash
# 1. Clone this repository and switch to the working branch
git clone https://github.com/ryanw0608/domain-shift-forgetting.git domain-shift-forgetting
cd domain-shift-forgetting
git checkout claude/phase8-replay-mitigation

# 2. SpecForge env (host machine with internet; see AGENTS.md §0.7.1)
conda create -n specforge python=3.11 -y && conda activate specforge
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -v . --no-deps
python scripts/check_deps.py

# 3. Aurora env + vendor pin (login node; see AGENTS.md §0.7.2)
bash experiments/Aurora-demo1/setup_aurora.sh
# clones togethercomputer/aurora at AURORA_COMMIT, builds aurora conda env,
# wires the vendored sglang fork, reuses the specforge HF cache.

# 4. Smoke test (preflight + small segment to validate the wiring end-to-end)
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42

# 5. Full Phase-6 reproductions (codetwice 6 segments / 4round 20 segments /
#    sequential 10 segments / shuffled 10 segments) — see Aurora-demo1 README
#    for AURORA_SEGMENTS_DIR and RUN_NAME parameters per shape.
sbatch experiments/Aurora-demo1/run_aurora_sequential.sh full 42
```

Outline.md §5 enumerates which figures map to which run tags; the `experiments/Aurora-demo1/analysis/` scripts ingest each run's `results/<run_tag>/` and emit the figures + summary.txt under `figures/<run_tag>/`.

## Background: SpecForge prerequisites

Two upstream-style result lines feed into the paper's central claim but are not themselves contributions:

1. **Cross-domain capability matrix (§5.1, `experiments/draft-demo2/`).** Six (and with `mix_no_math`, seven) specialist drafts evaluated across five eval domains form a 7×5 accept-length matrix (Fig 1). A companion vocab-coverage matrix (Fig 2) shows that every training set's top-32K vocabulary covers ≥99.4% of every eval domain's tokens — even `mix_no_math`'s top-32K covers 99.51% of math tokens. The `mix_no_math` ablation isolates that 95% of `mixed`'s lead on math comes from 10K math samples, not from "multi-domain mixing" itself. **Implication that the paper rests on: forgetting cannot be a vocab-pruning artifact; it must be a capability-transfer / capability-loss phenomenon.** See `experiments/draft-demo2/README.md` for the full setup and v1 / v2 / `mix_no_math` traceability.

2. **Attention-backend equivalence (`experiments/flash-v2/`, `experiments/flex-v2/`) and pipeline validation (`experiments/draft-demo1/`).** Earlier SpecForge ablations confirm flash-attn vs FlexAttention differ by ≤0.3% in training time and ≤0.2% in benchmark AL on Qwen3-4B (i.e., backend choice is not a confound), and that the SpecForge offline pipeline reproduces expected accept-length / accuracy curves before being repurposed for Aurora online runs. The paper does not cite these directly; they justify holding draft architecture and backend constant across all online experiments.

## Hardware / cluster notes

All experiments ran on the `hmt03` SLURM cluster (login node `login002`, reachable via the SSH alias `gpupcy2`; GPU nodes `gpuh2001`/`gpuh2002`, 8× NVIDIA H200 141GB HBM3e, partition `h200`). GPU nodes have **no external network**; all model/dataset downloads happen on the login node, and sbatch scripts set `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`. See `AGENTS.md` Part A (§1–§3) for the SLURM headers, NCCL settings, and offline-mode protocol used in every run.

Open-source reviewers reproducing on a different cluster will need to replace the sbatch headers (`#SBATCH --account=hmt03`, partition, node, GPU layout) and the offline-cache priming step. The underlying training pipeline — SpecForge package + `togethercomputer/aurora` online speculator + the vendored SGLang fork pinned by `setup_aurora.sh` — has no `hmt03`-specific dependency and runs on any 8×80GB+ GPU node.

## Citation

```bibtex
@inproceedings{domain_shift_forgetting_2026,
  title     = {Domain-shift Forgetting in Online Speculative Decoding},
  author    = {TBD},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026},
  note      = {Under review}
}
```

## Pointers

- Paper outline + figure index (truth source for claims and numbers): `experiments/Aurora-demo1/Outline.md`
- Operational manual (cluster, env, double-git workflow, agent rules): `AGENTS.md`
- Aurora-demo1 phase log + command history (per-run sbatch + analysis recipes): `experiments/Aurora-demo1/README.md`
- §5.1 prerequisite matrix + vocab-coverage write-up: `experiments/draft-demo2/README.md`
