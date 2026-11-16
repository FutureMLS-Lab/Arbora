# Models, weights and data

The models the paper used, the drafters Arbora starts from, the trained weights, and what data is released. Back to the
[repository README](../README.md).

## Models

Targets and released drafters are loaded from local directories (`TARGET_MODEL`, `DRAFTER`, `DRAFT`). These are the
Hugging Face revisions the paper used; download one with, for example,
`envs/aurora/bin/hf download MiniMaxAI/MiniMax-M3.1-Flash --revision 2f33a8b9ae49ce7b51c994df97166a7fd059bc2e --local-dir models/MiniMax-M3.1-Flash`.

| Model | Revision | License |
|---|---|---|
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 |
| `z-lab/Qwen3-8B-DFlash-b16` (start of the Qwen3-8B drafter) | `9b41424b7109f9c5413454f481b09a82b85333f4` | MIT |
| `RedHatAI/Qwen3-8B-speculator.dflash2` | `e1c737a13c34ba1e1f0f739e02af0bf082fe8080` | Apache-2.0 |
| `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | Apache-2.0 |
| `z-lab/Qwen3.8-27B-DFlash2` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Apache-2.0 |
| `zai-org/GLM-5.3-Flash` | `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | MIT |
| `incoai/GLM-5.3-Flash-DFlash2` | `bf582e4eacc1810f76656d1811693ff6c6737d2a` | CC BY-NC-ND 4.0 |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `2f33a8b9ae49ce7b51c994df97166a7fd059bc2e` | MiniMax Community License |
| `incoai/MiniMax-M3.1-Flash-DFlash2` | `ac07a7c1ecaae26a7ace595756124dca974b432d` | Apache-2.0 |
| `Qwen/Qwen3.6-35B-A3B` | `995ad96eacd98c81ed38be0c5b274b04031597b0` | Apache-2.0 |
| `incoai/Qwen3.6-35B-A3B-DFlash2` | `51ef7b6923ad6c14cb1bb41c37a9041446496ab6` | Apache-2.0 |
| `meta-models/Muse-Glimmer-30B` | `cec94fcfd6512f2cfe708138c32533b346ea4f69` | Apache-2.0 |
| `z-lab/Muse-Glimmer-30B-DFlash2` | `b54ffdd11fa9cfe2af370012e5763d492c904128` | Apache-2.0 |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | Apache-2.0 |
| `RedHatAI/gemma-4-31B-it-speculator.dflash2` | `b0cd01b4918aae6b6388272950c4f9851734674b` | Apache-2.0 |

The four main targets are Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash. Qwen3.6-35B-A3B, Muse-Glimmer-30B
and Gemma-4-31B-it are the three more targets of the paper's appendix, run with their released drafters.

## The drafters Arbora starts from

Arbora keeps the drafter frozen and trains only the path scorer and the Arbora experts on it.

| Target | DFlash2 drafter |
|---|---|
| Qwen3-8B | our own DFlash2 drafter, trained with this repository: the released DFlash drafter `z-lab/Qwen3-8B-DFlash-b16` trained for five epochs, then with DFlash2's convolutions and path selector for one more epoch ([details](../arbora/docs/details.md#1-dflash-drafter)) |
| Qwen3.8-27B | the released drafter `z-lab/Qwen3.8-27B-DFlash2`, trained for three more epochs with blocks of 16 |
| GLM-5.3-Flash | the released drafter `incoai/GLM-5.3-Flash-DFlash2`, not trained further |
| MiniMax-M3.1-Flash | the released drafter `incoai/MiniMax-M3.1-Flash-DFlash2`, not trained further |

The released DFlash2 drafters of Qwen3-8B, Qwen3.8-27B, Qwen3.6-35B-A3B, Gemma-4-31B-it, GLM-5.3-Flash and
MiniMax-M3.1-Flash were trained with blocks of 8; the paper runs them with blocks of 16.

## Trained weights

The weights trained for the paper are on Hugging Face. The two drafters at the end of the table are the starting
points of the Qwen3-8B DFlash2 drafter and of the Qwen3.8-27B path scorer and Arbora experts.

| Target | Content | Repository | Size | License |
|---|---|---|---:|---|
| Qwen3-8B | the DFlash2 drafter with its path selector (row DFlash2 of the paper's tables) | [`arbora-anon/arbora-qwen3-8b-dflash2-drafter`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-dflash2-drafter) | 2.34 GB | Apache-2.0 |
| Qwen3-8B | the path scorer | [`arbora-anon/arbora-qwen3-8b-path-scorer-v2`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-path-scorer-v2) | 0.16 GB | Apache-2.0 |
| Qwen3-8B | the drafter with the Arbora experts and the path scorer (row Arbora) | [`arbora-anon/arbora-qwen3-8b-experts-v2`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-experts-v2) | 3.85 GB | Apache-2.0 |
| Qwen3-8B | the last weights of the three online-learning runs of the paper's main text: DFlash2 with its whole drafter trained (`dflash2/`), the new Arbora expert (`new-expert/`), the new Arbora expert with the path scorer (`new-expert-and-path-scorer/`) | [`arbora-anon/arbora-qwen3-8b-online-v2`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-online-v2) | 3.03 GB | Apache-2.0 |
| Qwen3.8-27B | the path scorer | [`arbora-anon/arbora-qwen3.8-27b-path-scorer-v2`](https://huggingface.co/arbora-anon/arbora-qwen3.8-27b-path-scorer-v2) | 0.26 GB | Apache-2.0 |
| Qwen3.8-27B | the drafter with the Arbora experts and the path scorer (row Arbora) | [`arbora-anon/arbora-qwen3.8-27b-experts-v2`](https://huggingface.co/arbora-anon/arbora-qwen3.8-27b-experts-v2) | 6.52 GB | Apache-2.0 |
| MiniMax-M3.1-Flash | the path scorer | [`arbora-anon/arbora-minimax-m3.1-flash-path-scorer-v2`](https://huggingface.co/arbora-anon/arbora-minimax-m3.1-flash-path-scorer-v2) | 0.21 GB | MiniMax Community License |
| MiniMax-M3.1-Flash | the drafter with the Arbora experts and the path scorer (row Arbora), without the target's embedding and output head, which the server takes from the target | [`arbora-anon/arbora-minimax-m3.1-flash-experts-v2`](https://huggingface.co/arbora-anon/arbora-minimax-m3.1-flash-experts-v2) | 6.51 GB | MiniMax Community License |
| Qwen3.6-35B-A3B | the path scorer, trained on the released drafter `incoai/Qwen3.6-35B-A3B-DFlash2` | [`arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer-v2`](https://huggingface.co/arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer-v2) | 0.26 GB | Apache-2.0 |
| Qwen3.6-35B-A3B | the released drafter with the Arbora experts and the path scorer (row Arbora) | [`arbora-anon/arbora-qwen3.6-35b-a3b-experts`](https://huggingface.co/arbora-anon/arbora-qwen3.6-35b-a3b-experts) | 1.51 GB | Apache-2.0 |
| Muse-Glimmer-30B | the path scorer of the released drafter `z-lab/Muse-Glimmer-30B-DFlash2` (row Arbora w/o experts), file `muse-glimmer-30b-path-scorer.safetensors` | [`arbora-anon/arbora-muse-glimmer-30b-path-scorer`](https://huggingface.co/arbora-anon/arbora-muse-glimmer-30b-path-scorer) | 0.21 GB | Apache-2.0; the usage policy of Muse-Glimmer-30B applies |
| Qwen3-8B | the DFlash drafter, five epochs from `z-lab/Qwen3-8B-DFlash-b16`: the start of the DFlash2 drafter | [`arbora-anon/arbora-qwen3-8b-drafter`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-drafter) | 2.10 GB | Apache-2.0 |
| Qwen3.8-27B | the drafter (row DFlash2): `z-lab/Qwen3.8-27B-DFlash2` trained for three more epochs, in the format of the speculators library | [`arbora-anon/arbora-qwen3.8-27b-drafter`](https://huggingface.co/arbora-anon/arbora-qwen3.8-27b-drafter) | 8.93 GB | Apache-2.0 |

Each repository holds its `LICENSE` and `NOTICE`. The two MiniMax-M3.1-Flash repositories are for non-commercial use
only.

The license of the GLM-5.3-Flash DFlash2 drafter (CC BY-NC-ND 4.0) does not allow distributing weights derived from it.
Neither its path scorer, which is trained from its path selector, nor its Arbora experts are distributed.

### Weights of the appendix analyses

Further results of the paper's appendix rest on these repositories: the analyses and comparisons on the Qwen3-8B DFlash
drafter, the comparison of path-scorer learning rates on the additional targets, the Arbora expert for
software-engineering requests, and an online-learning expert.

| Repository | Content | Loaded by |
|---|---|---|
| [`arbora-anon/arbora-qwen3-8b-selector-ce`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-selector-ce) | the path selector of the Qwen3-8B DFlash drafter (`arbora-qwen3-8b-drafter`), trained with DFlash2's cross-entropy; file `qwen3-8b-selector.safetensors` | `qwen3-8b-dflash-selector.safetensors` (model `qwen3-8b-dflash`, the DFlash2 chain) |
| [`arbora-anon/arbora-qwen3-8b-path-scorer`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-path-scorer) | the path scorer of the Qwen3-8B DFlash drafter, trained with the tree loss (step 12,000); file `qwen3-8b-path-scorer.safetensors` | `qwen3-8b-dflash-path-scorer.safetensors` (model `qwen3-8b-dflash`) |
| [`arbora-anon/arbora-qwen3-8b-experts`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-experts) | the frozen Qwen3-8B DFlash drafter with eight Arbora experts of 1/8 width per layer (step 11,000) | `qwen3-8b-dflash-experts` (model `qwen3-8b-dflash`) |
| [`arbora-anon/arbora-qwen3-8b-drafter-lr6e-4`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-drafter-lr6e-4) | the Qwen3-8B DFlash drafter trained at learning rate 6e-4: the general drafter of the comparison on software-engineering requests and the base of the Arbora expert for them | — |
| [`arbora-anon/arbora-qwen3-8b-swe-expert`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-swe-expert) | the Arbora expert trained on software-engineering data, merged into `arbora-qwen3-8b-drafter-lr6e-4` (every layer's MLP is the drafter's MLP and the expert side by side, width 12,288 + 3,072); it serves software-engineering requests, and other requests use `arbora-qwen3-8b-drafter-lr6e-4` | — |
| [`arbora-anon/arbora-qwen3-8b-online-expert`](https://huggingface.co/arbora-anon/arbora-qwen3-8b-online-expert) | the last versions of two online-learning runs on the software-engineering request stream: one added Arbora expert trained together with the path scorer (`new-expert-and-path-scorer/`), and one added Arbora expert alone (`new-expert/`, with the path scorer of `arbora-qwen3-8b-path-scorer`) | — |
| [`arbora-anon/arbora-qwen3.8-27b-path-scorer`](https://huggingface.co/arbora-anon/arbora-qwen3.8-27b-path-scorer) | the path scorer of the Qwen3.8-27B drafter, trained with the tree loss (18,400 steps); file `qwen3.8-27b-path-scorer.safetensors` | `build_scorer_export.py` puts it into the drafter and into the Arbora experts |
| [`arbora-anon/arbora-qwen3.8-27b-experts`](https://huggingface.co/arbora-anon/arbora-qwen3.8-27b-experts) | the frozen Qwen3.8-27B drafter with eight Arbora experts per layer (step 5,000), in the speculators format, without the target's embedding and output head | `export_d2_for_sglang.py` writes the serving layout |
| [`arbora-anon/arbora-minimax-m3.1-flash-path-scorer`](https://huggingface.co/arbora-anon/arbora-minimax-m3.1-flash-path-scorer) | the path scorer of `incoai/MiniMax-M3.1-Flash-DFlash2`, trained with the tree loss (learning rate 3e-5, step 1,000); file `minimax-m3.1-flash-path-scorer.safetensors` | `build_scorer_export.py` puts it into the released drafter and into the Arbora experts |
| [`arbora-anon/arbora-minimax-m3.1-flash-experts`](https://huggingface.co/arbora-anon/arbora-minimax-m3.1-flash-experts) | `incoai/MiniMax-M3.1-Flash-DFlash2`, frozen, with eight Arbora experts per layer (step 5,000), in the serving layout, without the target's embedding and output head | `build_scorer_export.py` adds the path scorer |
| [`arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer`](https://huggingface.co/arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer) | the path scorer of `incoai/Qwen3.6-35B-A3B-DFlash2`, trained with the tree loss (learning rate 3e-5, step 1,000); file `qwen3.6-35b-a3b-path-scorer.safetensors` | `build_scorer_export.py` puts it into the released drafter (`qwen3.6-35b-a3b-drafter-path-scorer`) |
| [`arbora-anon/arbora-gemma-4-31b-it-path-scorer`](https://huggingface.co/arbora-anon/arbora-gemma-4-31b-it-path-scorer) | the path scorer of `RedHatAI/gemma-4-31B-it-speculator.dflash2`, trained with the tree loss (learning rate 3e-5, step 900); file `gemma-4-31b-it-path-scorer.safetensors` | `build_scorer_export.py` puts it into `gemma-4-31b-it-drafter` (`gemma-4-31b-it-drafter-path-scorer`) |

The two MiniMax-M3.1-Flash repositories are under the MiniMax Community License, for non-commercial use only; the
others are under Apache-2.0. Local names refer to `ARBORA_MODELS` in `arbora/serving/methods.sh`.

### Loading the trained weights

`arbora/serving/serve.sh` takes the serving file of a row as `DRAFT=<dir>`, and the paper's measurement scripts read
the same files under `ARBORA_MODELS` by the local names that `arbora/serving/methods.sh` lists:

| Row | `DRAFT=` of `serve.sh` | Name under `ARBORA_MODELS` |
|---|---|---|
| DFlash2 | the DFlash2 drafter | `<model>-drafter` (Qwen3-8B, Qwen3.8-27B); MiniMax-M3.1-Flash and Qwen3.6-35B-A3B serve the released drafter (`RELEASED_DRAFTER`) |
| Arbora w/o experts | the drafter with the path scorer | `<model>-drafter-path-scorer` |
| Arbora | the `-experts-v2` or `-experts` repository | `<model>-experts-path-scorer` |
| Arbora w/o path scorer | (measurement scripts only) | `<model>-experts` on Qwen3-8B and Qwen3.8-27B: the same `-experts-v2` repository; MiniMax-M3.1-Flash reads `minimax-m3.1-flash-experts-path-scorer` |

`<model>` is `qwen3-8b`, `qwen3.8-27b`, `minimax-m3.1-flash` or `qwen3.6-35b-a3b`. The drafter with the path scorer is built from the
drafter and the path-scorer file, for example on Qwen3-8B:

```bash
M=models; H=envs/aurora/bin/hf
$H download arbora-anon/arbora-qwen3-8b-dflash2-drafter --local-dir $M/qwen3-8b-drafter
$H download arbora-anon/arbora-qwen3-8b-path-scorer-v2 --local-dir $M/qwen3-8b-path-scorer
$H download arbora-anon/arbora-qwen3-8b-experts-v2 --local-dir $M/qwen3-8b-experts-path-scorer
ln -s qwen3-8b-experts-path-scorer $M/qwen3-8b-experts
envs/aurora/bin/python arbora/path_scorer/build_scorer_export.py $M/qwen3-8b-drafter \
  $M/qwen3-8b-path-scorer/qwen3-8b-path-scorer.safetensors $M/qwen3-8b-drafter-path-scorer
```

On MiniMax-M3.1-Flash and Qwen3.6-35B-A3B, the base of `build_scorer_export.py` is the released drafter
(`incoai/MiniMax-M3.1-Flash-DFlash2`, `incoai/Qwen3.6-35B-A3B-DFlash2`). On Muse-Glimmer-30B, the path scorer goes into
the released drafter `z-lab/Muse-Glimmer-30B-DFlash2`, and the result is `muse-glimmer-30b-drafter-path-scorer`, the file
of the row Arbora w/o experts.
On Qwen3.8-27B, `arbora/path_scorer/export_d2_for_sglang.py <drafter dir> <out dir> --target <Qwen3.8-27B dir>`
first converts the drafter from the speculators format into the serving layout; its output is
`qwen3.8-27b-drafter` and the base of `build_scorer_export.py`.

## Data

The training prompts and the paper's 500 held-out evaluation prompts (fixed-500) are not released. A prompt file is
JSONL, one row per prompt with an id, a domain label and the user turn
([format](../arbora/docs/details.md#data)). The domain labels are `code`, `math`, `factual_qa`, `creative_writing` and
`general`, where `general` is the paper's chat domain; the training-time evaluation reports the AL per label. Any
prompt file in this format can be used, and the numbers then change with the prompts.

The public benchmark files the paper used are on
[Hugging Face](https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks); the measurement scripts read them
from `arbora/data/public/built/`. `arbora/data/public/build_public_sets.sh base` builds the first five from their
sources, and `build_public_sets.sh turn2 <qwen3-8b|qwen3.8-27b>` builds the second MT-Bench turn from the target's own
first-turn answers.

| File | Content | License |
|---|---|---|
| `humaneval.jsonl` | HumanEval | MIT |
| `mbpp_full.jsonl` | MBPP | CC-BY-4.0 |
| `gsm8k.jsonl` | GSM8K | MIT |
| `math500.jsonl` | MATH-500, from PRM800K and MATH | MIT |
| `mt_bench_turn1.jsonl` | the 80 MT-Bench prompts, first turn | Apache-2.0 |
| `mt_bench_turn2_<target>.jsonl` for `qwen3-8b`, `qwen3.8-27b`, `glm-5.3-flash` and `minimax-m3.1-flash` | the second turn, after the target's own answer to the first | Apache-2.0 |
| `pub6.jsonl` | the six Qwen3.8-27B sets in one file, with the set name as the domain label | as above |
| `pub6_glm-5.3-flash.jsonl` | the six GLM-5.3-Flash sets in one file (2,642 rows; without `mbpp_full:493`, whose prompt is longer than the requests served for this target) | as above |
| `pub6_minimax-m3.1-flash.jsonl` | the six MiniMax-M3.1-Flash sets in one file (2,643 rows) | as above |
