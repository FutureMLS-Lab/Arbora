# Domain-Shift Forgetting in Online Speculative Decoding — Summary

Simplified summary for advisor review (full Outline + tables + appendix in `Outline.md`).

---

## Problem

Aurora-style online speculator training does per-step gradient updates on incoming
serving traffic. Under non-stationary domain-mixed traffic, the EAGLE3 draft loses
old-domain acceptance when training on new ones — we call this **domain-shift
forgetting**, and quantify it for the first time in the spec-dec setting.

## Setup

EAGLE3 draft (random-init) + SGLang spec-dec serving. Targets: **Qwen3-4B**
(primary) and **Llama-3.1-8B** (cross-target). 5-domain pool (math / code /
commonsense / finance / chat). PER_SEGMENT = 24K reqs; seed=42 primary, seed=43
cross-seed replicate.

4 traffic shapes (SHA-deterministic shuffle, byte-identical across runs):

| Shape | Segments | Used for |
|---|---|---|
| **sequential** | 5 R1 + 5 R2 = 10 × 24K | RQ1 existence |
| **shuffled** | 10 × 24K (uniform 5-domain mix per segment) | RQ1 control |
| **codetwice** | 6 = math / code¹ / code² / cs / fin / chat | g=0 isolation baseline |
| **4round_codereuse** | 20 = 4 round × 5 domain, code anchor reused 4× (byte-identical) | g=4 isolation + saturation |

---

## Key Experiments

### 1. Fig 15 — 18× isolation drop ratio (HEADLINE, Qwen)

Same byte-identical code prompts under two isolation regimes:

| | codetwice (g=0) | 4round (g=4) |
|---|---:|---:|
| code² start AL | 1.982 | 1.608 |
| **drop** (next − prev) | **−0.022** | **−0.388** |
| \|drop\| ratio | | **18× (seed 42) / 16.5× (seed 43)** |

→ Forgetting is driven by *time spent on non-self domain*, not by *which prompts*.
Strongest single piece of evidence; cross-seed reproducible.

![Fig 15](figures/phase6_anchor_isolation_comparison.png)

### 2. Fig 15-Llama — cross-target reproduction (2.5×)

Same experimental setup on Llama-3.1-8B (byte-identical prompts):

| | codetwice | 4round | \|Δ\| |
|---|---:|---:|---:|
| Qwen 4B | −0.022 | −0.388 | 0.366 |
| Llama 8B | +0.032 | −0.893 | **0.925 = 2.5× Qwen** |

→ Forgetting is architecture-agnostic; effect is *bigger* on a larger target.

![Fig 15-Llama](figures/phase7_anchor_isolation_comparison_llama.png)

### 3. Fig 13 — saturating start-AL across 4 rounds

4round code anchor cumulative start AL (W=1000 reqs window) across 4 re-exposures:

| | R1 start | R2 start | R3 start | R4 start |
|---|---:|---:|---:|---:|
| Qwen 4B | 0.94 | 1.73 | 2.01 | 2.19 |
| Llama 8B | 0.68 | 2.18 | 2.70 | 3.04 |

Increments halve per round → plateau ≈ 2.4 (Qwen) / ≈ 3.3 (Llama).
**Multi-round re-exposure accumulates capability but with diminishing return.**

![Fig 13](figures/phase6_4round_codereuse_seed42/start_al_round_progression__start.png)

### 4. Fig 36 — engineering-ablation control (artifact defense)

3-way ablation on codetwice (g=0):

| Variant | \|drop_btw\| | \|Δ vs A\| |
|---|---:|---:|
| A baseline (Aurora default per-step) | 0.022 | — |
| B grad-accum = 8 | 0.028 | 0.0056 |
| C AdamW weight_decay = 0.01 | 0.024 | 0.0015 |
| cross-seed noise floor | | 0.0018 |

→ All engineering variations within 3× noise floor; the **4round isolation
\|drop\| = 0.388 is 14× larger than any engineering effect** → forgetting
is real, not a hyperparameter artifact.

![Fig 36](figures/engineering_ablation/3way_drop_comparison.png)

---

## Mitigation — Mix of Speculators (MoS)

### Design

Inference-time fix, **no online training**, non-invasive to traffic:

- **N frozen specialist drafts** (1 per domain, SpecForge offline 3 epoch, ~24K reqs each)
- **Router** maps each request to the right specialist (Oracle = ground-truth label,
  upper bound; learned router = future work)
- **MoS converts forgetting from a training-side weight-drift problem to an
  inference-side routing problem.**

### Baselines

| System | inference draft | training data | training mode |
|---|---|---|---|
| **B1** | sequential 240K **末态**单 draft (production state) | 240K reqs | Aurora online per-step |
| **B2** | 1 frozen mix draft (all-5-domain shuffle) | 114.7K reqs **(= MoS total)** | SpecForge offline 3 ep |
| **MoS-Oracle** | 5 frozen specialists + label routing | 114.7K reqs (per-domain split) | SpecForge offline 3 ep each |

**B1 is the strongest single-draft baseline** (full 240K online finetune end-state;
not R1 end, not R2/X-head post-forgetting). **B2 is the same-compute control** —
answers "is MoS winning because of specialization, or because compute is allocated
differently?" Bench traffic = §4.2's 240K (same for all three systems).

### Interim Result (Fig 37)

MoS-Oracle vs B1 on §4.2's 240K bench (raw SGLang accept_length):

| domain | B1 (online 末态) | MoS-Oracle | gap |
|---|---:|---:|---:|
| math | 3.481 | 4.039 | **+0.558** |
| code | 2.228 | 2.711 | **+0.483** |
| commonsense | 2.371 | 2.814 | **+0.443** |
| finance | 1.924 | 2.288 | **+0.364** |
| chat | 1.877 | 2.273 | **+0.396** |
| **OVERALL** | **2.376** | **2.825** | **+0.449 (+19.4% relative)** |

**Wins on 5/5 domains**, OVERALL +0.45 AL. **B2 same-compute baseline bench in progress.**

![Fig 37](figures/mos_bench/mos_oracle_vs_b1_interim_94640.png)

---

## Take-aways

1. **Existence + quantification**: domain-shift forgetting is real; same byte-identical
   prompts drop 18× more after 4 non-self-domain segments vs back-to-back.
2. **Architecture-agnostic**: 2.5× *larger* effect on Llama 8B (cross-target reproduction).
3. **Not an engineering artifact**: 14× gap to max engineering-ablation effect.
4. **MoS mitigation works on the strongest single-draft baseline**: +0.45 AL on 5/5
   domain vs production end-state B1. Same-compute B2 control pending.

Full paper outline (background, methodology, full data tables, mechanism §7
per-layer Frobenius / throughput / artifact-defense detail, Appendix A 37-figure
index, Appendix B AL convention) in `Outline.md`.
