# Routed-MLP EAGLE3 Draft (MoS branch)

A `LlamaForCausalLMEagle3` variant whose single MLP is replaced by 5
domain-specific MLPs gated by a linear router head — a thin MoE-style
specialization on top of the standard EAGLE3 draft model.

## Design

Same trunk as `LlamaForCausalLMEagle3` (embed → fc → shared attention →
norm → lm_head). The midlayer's single `LlamaMLP` is swapped for:

```
                      attn_out
                         │
                  mean(seq)   ───►  router_head: Linear(H, 5)
                         │                       │
                         │                    argmax
                         │                       │
                         ▼                       ▼
          post_attn_layernorm           domain_mlps[0..4]
                         │              (math/code/commonsense/
                         └─────►────────  finance/chat — 1 active)
                                                 │
                                              residual + out
```

- `shared_attn` — one attention block, same as baseline (~4.2M params)
- `router_head` — `Linear(1024, 5, bias=False)` (5K params)
- `domain_mlps` — `nn.ModuleList([LlamaMLP(config) for _ in range(5)])`
  (~9.4M × 5 = 47M params)

Total parameter count: routed **249M** vs baseline **211M** (+38M = 4 extra MLPs).

Inference routes each sample through the MLP whose router-logit is
argmax. Routing is hard (non-differentiable), so the router doesn't
receive gradient during Stage 3.

## Three-stage training

| stage | what's trained                                      | forward path        | loss                                |
|------:|-----------------------------------------------------|---------------------|-------------------------------------|
|     1 | `shared_attn` + embed/fc/norms/lm_head              | bypass MLPs         | EAGLE3 draft (CE on target argmax)  |
|     2 | `router_head` only                                  | bypass MLPs         | CE(`router_logits`, `domain_id`)    |
|     3 | `shared_attn` + 5 `domain_mlps` (router frozen)     | argmax-routed MLPs  | EAGLE3 draft                        |

Implementation: `specforge/modeling/draft/llama3_eagle.py` —
`RoutedLlamaForCausalLMEagle3.set_training_stage(n)` flips
`requires_grad`; `_routed_midlayer` picks the bypass-vs-route branch from
`self.training_stage`.

## Result

Both models trained on the **same 5K real conversations** (1K per domain
from `math_problems`, `deep_coder`, `sciq`, `mmlu-econ`, `paul_graham_essays`),
**same target** (Qwen3-0.6B), **same total step budget** per model. Frozen
5-domain eval on 64 held-out samples per domain. Metric = mean accept
length (longest matching argmax prefix vs target).

### v1 — 4000 steps each (S1=1200, S2=1500, S3=1300)

| domain      | routed AL | baseline AL | Δ      | router top-1 |
|-------------|----------:|------------:|-------:|-------------:|
| math        |   8.5625  |    9.4531   |  −0.89 |       1.0000 |
| code        |  17.8594  |   18.2656   |  −0.41 |       1.0000 |
| commonsense |   6.7344  |    7.2188   |  −0.48 |       1.0000 |
| finance     |   6.7812  |    6.8906   |  −0.11 |       1.0000 |
| chat        |  12.1250  |   13.4219   |  −1.30 |       1.0000 |
| **OVERALL** |  10.4125  |   11.0500   | **−0.64** |          — |

### v2 — 8000 steps each (S1=1500, S2=1500, S3=5000, baseline=8000)

| domain      | routed AL | baseline AL | Δ         | router top-1 |
|-------------|----------:|------------:|----------:|-------------:|
| math        |   9.3594  |   11.0625   |     −1.70 |       1.0000 |
| code        |  18.8594  |   18.4219   | **+0.44** |       1.0000 |
| commonsense |   7.2500  |    7.3906   |     −0.14 |       1.0000 |
| finance     |   8.0000  |    7.3438   | **+0.66** |       1.0000 |
| chat        |  13.9062  |   13.9531   |     −0.05 |       1.0000 |
| **OVERALL** |  11.4750  |   11.6344   | **−0.16** |          — |

### v3b — 32000 steps each (S1=2500, S2=2000, S3=27500, baseline=32000)

| domain      | routed AL | baseline AL | Δ         | router top-1 |
|-------------|----------:|------------:|----------:|-------------:|
| math        |  11.6250  |   11.6875   |     −0.06 |       0.9844 |
| code        |  19.5781  |   18.8750   | **+0.70** |       1.0000 |
| commonsense |   7.6719  |    6.8750   | **+0.80** |       1.0000 |
| finance     |   8.2344  |    7.9219   | **+0.31** |       1.0000 |
| chat        |  14.1562  |   13.8125   | **+0.34** |       1.0000 |
| **OVERALL** |  12.2531  |   11.8344   | **+0.42** |          — |

**Headline takeaway.** As budget grows, MoS pulls ahead monotonically:

| budget (each model)  | OVERALL Δ | wins | ties | losses |
|----------------------|----------:|-----:|-----:|-------:|
| v1 — 4 000 steps     | **−0.64** | 0    | 0    | 5      |
| v2 — 8 000 steps     | **−0.16** | 2    | 2    | 1      |
| **v3b — 32 000 steps** | **+0.42** | **4** | 1 (math, −0.06) | **0** |

At 32K-step training the routed architecture **wins on 4 of 5 domains**
(code +0.70, commonsense +0.80, finance +0.31, chat +0.34) and is
within noise on math (−0.06). The hypothesis that domain specialization
beats a shared MLP holds once the per-MLP gradient budget is big enough
— exactly as expected for MoE-style structures.

Raw outputs: `experiments/Aurora-demo1/figures/routed_vs_baseline_eval/{run_4000steps,run_8000steps,run_32000steps}/`.

## Reproduce

```bash
# 0. one-time data build (~30s; reads from /shared/huggingface)
python scripts/build_real_dataset.py \
    --output-dir experiments/Aurora-demo1/cache/routed_eagle3_real \
    --per-domain-train 1000 --per-domain-eval 64

# 1. full v2 pipeline (Stages 1→2→3 + baseline + eval; ~8 min on 1 H100)
STAGE1_STEPS=1500 STAGE2_STEPS=1500 STAGE3_STEPS=5000 \
BATCH_SIZE=2 MAX_LEN=512 \
bash experiments/Aurora-demo1/run_routed_vs_baseline.sh

# or run on Kubernetes (research-common-h100)
kubectl apply -f jobs/routed_vs_baseline.yaml
```

Env requirements: HF cache pinned to `/shared/huggingface`; HF token in
`HF_TOKEN`; `PYTHONNOUSERSITE=1` to avoid user-site shadowing the
project's `transformers==4.57.1` pin. See `jobs/routed_vs_baseline.yaml`
for the canonical env.

## Files added on this branch

```
specforge/modeling/draft/llama3_eagle.py     +RoutedLlamaForCausalLMEagle3
specforge/modeling/draft/__init__.py         +export

configs/qwen3-0.6b-routed-eagle3.json        routed draft config (num_domains=5)
configs/qwen3-0.6b-baseline-eagle3.json      baseline draft config

scripts/train_routed.py                      3-stage trainer for routed
scripts/train_baseline.py                    fair-compute baseline trainer
scripts/compare_routed_vs_baseline.py        side-by-side AL eval
scripts/build_real_dataset.py                5-domain real-data builder
scripts/build_smoke_dataset.py               synthetic smoke-test data
scripts/bench_routed.py                      single-model 5-domain eval

experiments/Aurora-demo1/run_routed_stage{1,2,3}.sh
experiments/Aurora-demo1/run_routed_eval.sh
experiments/Aurora-demo1/run_routed_vs_baseline.sh

jobs/routed_eagle3_pipeline.yaml             K8s job: routed only
jobs/routed_vs_baseline.yaml                 K8s job: routed + baseline + eval
```

## Next steps to push past v3b

1. **Push further into overfit** — v3b numbers are still improving with
   budget. Try v4 at 64K steps each to find where routed/baseline plateau.
2. **Math-specific diagnosis** — math is now within noise (−0.06) but
   still the one non-win. Bump per-domain data for math to 2× and re-run.
3. **Larger target** — Qwen3-0.6B → Qwen3-4B. Bigger target hidden
   states give the draft more signal; specialization benefit should
   scale further with target capacity.
4. **Soft routing during training** — replace argmax in Stage 3 with
   softmax-weighted mixture (inference still argmax). 5× the MLP forward
   compute, but every MLP sees gradient on every sample.
5. **Warm-start MLPs** — train one MLP jointly with attention in Stage 1,
   copy to all 5 at Stage-3 start. Could close the math gap without
   needing more steps.
