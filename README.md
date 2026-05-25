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

**Takeaway.** With matched compute the routed model **wins on `code` and
`finance`**, ties on `commonsense` and `chat`, and only meaningfully
loses on `math`. The OVERALL gap shrank from −0.64 (v1) to −0.16 (v2)
— a 75% reduction by giving Stage 3 more budget. Router top-1 = 100% on
every eval domain, so the remaining gap is per-MLP under-training, not
routing failure.

Raw outputs: `experiments/Aurora-demo1/figures/routed_vs_baseline_eval/{run_4000steps,run_8000steps}/`.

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

## Next steps to push past v2

1. **Warm-start MLPs** — train one MLP jointly with attention in Stage 1,
   copy to all 5 at Stage-3 start. Each MLP enters specialization with a
   competent generalist's weights. Lowest-effort, highest expected gain.
2. **Math-specific diagnosis** — math is the one persistent loss
   (−1.70). Bump per-domain data for math to 2× and re-run.
3. **Soft routing during training** — replace argmax in Stage 3 with
   softmax-weighted mixture (inference still argmax). 5× the MLP forward
   compute, but every MLP sees gradient on every sample.
4. **Larger target** — Qwen3-0.6B → Qwen3-4B. Bigger target hidden
   states give the draft more signal; specialization benefit scales with
   target capacity.
