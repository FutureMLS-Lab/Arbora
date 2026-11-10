# Arbora: Unleashing the Parallelism of Block Diffusion Drafters in Speculative Decoding

Code for the paper. Speculative decoding has a small drafter propose draft tokens, which the target model verifies in
one forward pass. A block diffusion drafter such as DFlash2 proposes a whole block at once: one draft pass gives several
candidate tokens at every position of the block. Arranged as a lattice, where each column corresponds to one position and
the candidates at that position are the nodes of that column, this is parallel along both axes: across the columns
(inter-position parallelism) and down a column (intra-position parallelism). A path starts at the last accepted token and
takes one node from each successive column, stopping at any column.

The target accepts tokens in order along a path. Before the end of the block, a run of accepted tokens ends in one of two ways.
Either the target's next token is a candidate of the next position but no verified path reaches it from the accepted tokens,
so inter-position parallelism goes unused; or it is not among the candidates at all, so intra-position parallelism falls short.
Arbora acts on both, with the drafter frozen:

- **The path scorer** gives edge-factored scores: from the drafter's single forward pass it scores every pair of adjacent
  candidates, as the probability of the second given the first, and a path scores the product along it. The target verifies
  the N - 1 highest-scoring paths of the whole lattice as one tree, N being the tokens verified per step. The path scorer
  is trained through the trees it builds, with the tree loss on them plus 0.1 x the path-selector cross-entropy.
- **Arbora experts** are narrow MLPs added to the frozen drafter, which they all share, without a router. Each expert adds
  its residual to the frozen MLP and so makes its own draft pass, all draft passes run in one batched forward pass, and their
  best paths merge into one tree. Trained with multiple choice learning, where each block updates only the expert whose
  draft matches the target longest, they come to differ and propose candidates that one draft pass misses or ranks too low.
  An added expert learns a new domain online with almost no forgetting of the other domains.

Verification is exact, so every method is lossless: a draft token is accepted only if it is what the target itself outputs
after the tokens before it, and with sampling every output token is drawn from the target's distribution.

## Repository layout

| Path | Content |
|---|---|
| `serving/` | `patches/`: our changes to SGLang as patches against pinned upstream versions; `build_serving.py` builds the patched packages ("stacks") |
| `training/aurora/` | the Qwen3-8B training framework (Aurora / TorchSpec with our changes) |
| `training/speculators/patches/` | our changes to speculators (the Qwen3.8-27B drafter and path scorer; the Arbora experts on Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash) |
| `training/configs/`, `training/scripts/` | training configurations and launchers ([training/README.md](training/README.md)) |
| `training/path_scorer/` | path-scorer training for Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it, candidate dumps, export into a serving drafter ([README](training/path_scorer/README.md)) |
| `training/online/` | online trainer and group launcher for Qwen3-8B ([README](training/online/README.md)) |
| `eval/serving/` | throughput, acceptance length (AL), lossless check, measurement protocol, per-step profiles ([README](eval/serving/README.md)) |
| `eval/offline/` | trace-driven AL of trees and Arbora-expert variants from candidate dumps ([README](eval/offline/README.md)) |
| `eval/online/` | serving side of online learning: request-stream driver, held-out serving, tables ([README](eval/online/README.md)) |
| `eval/figures/` | the paper's data figures, read from result files |
| `data/` | building evaluation sets, regenerating target responses, training-file preparation, the online request stream ([README](data/README.md)) |
| `tests/` | CPU unit tests |

Method ids used by the scripts are `target`, `dflash2`, `ddtree`, `arbora-no-experts`, `arbora-no-scorer`, `arbora` and
`ngram`; the tables below use the paper's row names. Checkpoint and config keys keep historical names (`specialist_*`,
`token_moe*`, `exd`, `dflash2_exd`, `DFlash2ExDDraftModel`, `token_router`, `router_*`, `wta_*`), so that saved weights
load. They name the Arbora experts and the tensors and settings of a router; no router chooses an expert in the paper's
runs, where a draft pass runs the frozen drafter alone or with one Arbora expert at weight 1 (`training/README.md`
describes the router tensors during training).

## Setup

```bash
./setup.sh            # all Python environments (exact versions in requirements/) and all serving stacks
./setup.sh cpu        # only the CPU environment for eval/offline and tests (requirements.txt)
```

Environments are created under `${ARBORA_ENVS:-envs}/` (Python 3.12, installed with `uv`):

| Environment | Used for | Pinned in |
|---|---|---|
| `cpu` | trace-driven analyses, unit tests | `requirements.txt` |
| `aurora` | Qwen3-8B: drafter, Arbora-expert, path-scorer and online training, candidate dumps, serving (SGLang 0.5.12.post1); path-scorer training of GLM-5.3-Flash, MiniMax-M3.1-Flash and the three more targets from candidate dumps | `requirements/aurora.txt` |
| `sglang-main` | serving Qwen3.8-27B, Qwen3.6-35B-A3B, Muse-Glimmer-30B, Gemma-4-31B-it and the released Qwen3.8-27B and Qwen3-8B drafters (SGLang main `f5866545`) | `requirements/sglang-main.txt` |
| `sglang-glm` | serving GLM-5.3-Flash and MiniMax-M3.1-Flash, and the n-gram reference (SGLang main `03aba9e`) | `requirements/sglang-glm.txt` |
| `speculators` | the Qwen3.8-27B drafter and path scorer; Arbora-expert training on Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash (speculators `0a1b3e0a` + patch) | `requirements/speculators.txt` |
| `vllm` | Qwen3.8-27B: target hidden states for the speculators trainer; response generation (vLLM 0.25.1) | `requirements/vllm.txt` |
| `vllm-nightly` | GLM-5.3-Flash and MiniMax-M3.1-Flash: target hidden states for the speculators trainer (vLLM nightly) | `requirements/vllm-nightly.txt` |

Serving stacks are built under `${ARBORA_BUILD:-build}/serving/<stack>/sglang` and put first on `PYTHONPATH` when a
server starts; `python3 serving/build_serving.py --list` shows what each stack serves:

| Stack | Upstream SGLang | Serves |
|---|---|---|
| `qwen3-8b`, `qwen3-8b-samp` | 0.5.12.post1 | Qwen3-8B, all rows, at T=0 and T=1 |
| `qwen3-8b-online` | 0.5.12.post1 | Qwen3-8B online learning: weights reloaded in place, nine Arbora experts |
| `train-target` | 0.5.12.post1 | the target server that feeds hidden states to the Qwen3-8B trainer |
| `d2-chain`, `d2-chain-samp` | main `f5866545` | target alone and DFlash2 on Qwen3.8-27B, Qwen3.6-35B-A3B, Muse-Glimmer-30B and the released Qwen3.8-27B and Qwen3-8B drafters; T=1 on Qwen3.8-27B |
| `d2-tree`, `d2-tree-samp` | main `f5866545` | DFlash2 + DDTree and Arbora w/o experts (Qwen3.8-27B, Qwen3.6-35B-A3B, released Qwen3.8-27B and Qwen3-8B drafters); T=1 on Qwen3.8-27B |
| `d2-arbora-experts`, `d2-arbora-experts-samp` | main `f5866545` | Arbora w/o path scorer and Arbora on Qwen3.8-27B, at T=0 and T=1 |
| `d2-arbora-experts-nsweep` | main `f5866545` | the same at 32 to 128 tokens per step |
| `d2-tree-swa` | main `f5866545` | DFlash2 + DDTree and Arbora w/o experts on Muse-Glimmer-30B |
| `d2-gemma`, `d2-gemma-tree` | main `f5866545` | Gemma-4-31B-it rows |
| `glm`, `glm-samp` | main `03aba9e` | GLM-5.3-Flash, all rows, at T=0 and T=1 |
| `minimax`, `minimax-samp` | main `03aba9e` | MiniMax-M3.1-Flash, all rows, at T=0 and T=1 |
| `ngram` | main `03aba9e`, no patches | the n-gram reference, and the target alone and DFlash2 with the released drafter on the same runtime |

Hardware: NVIDIA H100 80GB with a driver for CUDA 13 (`vllm-nightly`: CUDA 13.2). Qwen3-8B serving uses one GPU, Qwen3.8-27B and
the other ~30B targets two (tensor parallel), GLM-5.3-Flash and MiniMax-M3.1-Flash eight. An online-learning group serves on one
GPU and trains on two others. Training jobs use one 8-GPU node; on GLM-5.3-Flash the target needs a second node (see
`training/README.md`). The Qwen3-8B and Qwen3.8-27B serving rows with Arbora experts, and the online-learning servers with
the fused expert kernels, compile CUDA kernels when the server starts (`tvm_ffi.cpp.load`), so the host needs a CUDA toolkit.
The environments pin `ninja`, and the serving scripts put the environment's `bin/` first on `PATH`, but that directory
holds no `nvcc`: `tvm_ffi` runs the `nvcc` of `CUDA_HOME` (or `CUDA_PATH`), else the `nvcc` on `PATH`, else
`/usr/local/cuda/bin/nvcc`, and the kernels also add `/usr/local/cuda/include` to the include path.

## Models and weights

Targets and released drafters are loaded by their Hugging Face ids; `eval/serving/methods.sh` has the full list. These are
the revisions the paper used. To pin one, download it and pass the directory (`TARGET`, `RELEASED_DRAFTER` or `DRAFT`, see
`eval/serving/README.md`), for example
`hf download MiniMaxAI/MiniMax-M3.1-Flash --revision 2f33a8b9ae49ce7b51c994df97166a7fd059bc2e --local-dir models/src/MiniMax-M3.1-Flash`.

| Model | Revision | License |
|---|---|---|
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 |
| `z-lab/Qwen3-8B-DFlash-b16` (start of the Qwen3-8B drafter) | `9b41424b7109f9c5413454f481b09a82b85333f4` | MIT |
| `RedHatAI/Qwen3-8B-speculator.dflash2` | `e1c737a13c34ba1e1f0f739e02af0bf082fe8080` | Apache-2.0 |
| `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | Apache-2.0 |
| `z-lab/Qwen3.8-27B-DFlash2` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Apache-2.0 |
| `zai-org/GLM-5.3-Flash` | `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | MIT |
| `incoai/GLM-5.3-Flash-DFlash2` | `bf582e4eacc1810f76656d1811693ff6c6737d2a` | CC BY-NC-ND 4.0 |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `2f33a8b9ae49ce7b51c994df97166a7fd059bc2e` (the weights equal upstream main, which adds only an evaluation file) | MiniMax Community License |
| `incoai/MiniMax-M3.1-Flash-DFlash2` | `ac07a7c1ecaae26a7ace595756124dca974b432d` | Apache-2.0 |
| `Qwen/Qwen3.6-35B-A3B` | `995ad96eacd98c81ed38be0c5b274b04031597b0` | Apache-2.0 |
| `incoai/Qwen3.6-35B-A3B-DFlash2` | `51ef7b6923ad6c14cb1bb41c37a9041446496ab6` | Apache-2.0 |
| `meta-models/Muse-Glimmer-30B` | `cec94fcfd6512f2cfe708138c32533b346ea4f69` | Apache-2.0 |
| `z-lab/Muse-Glimmer-30B-DFlash2` | `b54ffdd11fa9cfe2af370012e5763d492c904128` | Apache-2.0 |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | Apache-2.0 |
| `RedHatAI/gemma-4-31B-it-speculator.dflash2` | `b0cd01b4918aae6b6388272950c4f9851734674b` | Apache-2.0 |

Our trained weights are referred to as `ANON_HF/<name>`. **These are placeholders**: the paper is under anonymous review, and
before the code becomes public they are replaced by the real locations. Every script takes local directories, so weights
trained with `training/` can be used directly.

| Placeholder | Content |
|---|---|
| `ANON_HF/arbora-qwen3-8b-drafter` | Qwen3-8B drafter |
| `ANON_HF/arbora-qwen3-8b-selector-ce` | cross-entropy path selector of the Qwen3-8B DFlash2 row |
| `ANON_HF/arbora-qwen3-8b-path-scorer` | Qwen3-8B path scorer |
| `ANON_HF/arbora-qwen3-8b-experts` | Qwen3-8B Arbora experts |
| `ANON_HF/arbora-qwen3-8b-drafter-lr6e-4` | Qwen3-8B drafter trained at learning rate 6e-4: the general drafter of Table 22 (Appendix E.1) and the base of the SWE expert |
| `ANON_HF/arbora-qwen3-8b-swe-expert` | the Arbora expert for SWE requests, merged into `arbora-qwen3-8b-drafter-lr6e-4` |
| `ANON_HF/arbora-qwen3.8-27b-drafter` | Qwen3.8-27B drafter |
| `ANON_HF/arbora-qwen3.8-27b-path-scorer` | Qwen3.8-27B path scorer |
| `ANON_HF/arbora-qwen3.8-27b-experts` | Qwen3.8-27B Arbora experts |
| `ANON_HF/arbora-minimax-m3.1-flash-path-scorer` | MiniMax-M3.1-Flash path scorer (tree loss, learning rate 3e-5, step 1,000) |
| `ANON_HF/arbora-minimax-m3.1-flash-experts` | MiniMax-M3.1-Flash Arbora experts (step 5,000) |
| `ANON_HF/arbora-qwen3.6-35b-a3b-path-scorer` | Qwen3.6-35B-A3B path scorer (learning rate 3e-5, step 1,000) |
| `ANON_HF/arbora-muse-glimmer-30b-path-scorer` | Muse-Glimmer-30B path scorer (learning rate 1e-5, step 1,100) |
| `ANON_HF/arbora-gemma-4-31b-it-path-scorer` | Gemma-4-31B-it path scorer (learning rate 3e-5, step 900) |

GLM-5.3-Flash: the drafter's license (CC BY-NC-ND 4.0) does not allow distributing weights derived from it, so neither its path
scorer nor its Arbora experts are released. The repository has the scripts: download the released drafter and train both
yourself with `training/README.md` and `training/path_scorer/README.md`; `eval/serving/README.md` lists the local names
`eval/serving/methods.sh` reads. On MiniMax-M3.1-Flash and the three more targets of Appendix D.2 (More Targets:
Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it), the path scorer is trained from the released path selector;
`training/path_scorer/build_scorer_export.py` puts it into the released drafter and, on MiniMax-M3.1-Flash, into the Arbora
experts (`eval/serving/README.md`, Requirements).

## Data

The training prompts and the paper's evaluation prompts (fixed-500) are not released. `data/README.md` gives the format of a
prompt file (JSONL rows with an id, a domain label and the user turn; use the five labels code, math, factual_qa,
creative_writing, general, where general is the paper's chat domain: Qwen3-8B training (`domain_map`) and the tools depend
on them) and the scripts that generate the target's responses and prepare the training files, so any prompt file in that
format can be used; the numbers then change with the prompts. `$EVAL` below is the evaluation prompt file. The public benchmarks and the SWE data are built by `data/public/` and
`data/swe/` from public sources; the public benchmark files the paper used are also at
https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks.

## Reproducing the paper

Tables, figures and appendices are given with their numbers and titles in the paper. The main text has Table 1 and
Figures 1 to 3; Tables 2 to 24 and Figures 4 to 6 are in Appendices A to F. "In the table" means the expected numbers are
the paper's table itself. Tables on fixed-500 reproduce their AL and throughput only with those prompts; with other
prompts, compare the gains.

| Paper item | Commands | Expected numbers |
|---|---|---|
| Table 1 (main results) and Table 6 (Appendix C.1, Per Target), T=0 and T=1 | [`eval/serving/README.md`](eval/serving/README.md), "Table 1 (main results) and Table 6 (Appendix C.1, Per Target)" (`run_rounds.sh`, `run_server_rounds.sh`, `summarize_rounds.py --rule top3` and `--rule sampling`) | in the tables |
| Figure 1 (overview), panel (c) | the T=0 gains of Table 1 (main results); panels (a) and (b) are schematics | Table 1 (main results) |
| Speedups over the target alone: 3.3x and 3.7x for Arbora, 2.7x and 3.1x for DFlash2 (Section 4.2; Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "Speedups over the target alone" (`--methods "target dflash2 arbora-no-experts"`) | the throughputs of Table 1 (main results) divided by the target alone's 155.3 and 87.5 tok/s |
| High-entropy tasks: AL gain by the target's mean top-token probability (Section 4.2; Appendix D.1, Domains and Public Benchmarks) | `eval/serving/README.md`, "High-entropy tasks" (`confidence_split.py`) | 6.9 to 18.8 points, 6.1 to 16.6 without math |
| Algorithm 1 (tree loss), Appendix A.2 (Training the Path Scorer) | `training/path_scorer/tree_loss.py`, `training/path_scorer/README.md` | step counts and rates in that README |
| Recalibration, 0.03-2.7% (Appendix A.2, Training the Path Scorer) | `eval/offline/README.md`, "Recalibration" (`calibrate_selector.py`) | that section |
| Appendix A.3 (Training Details) | `training/README.md` | settings in that README |
| Table 4 (Appendix A.3, Training Details: share of blocks each Arbora expert wins) | `training/README.md`, "Share of blocks each Arbora expert wins" (`training/scripts/expert_wins.py` on the training logs) | in the table |
| Table 5 (Appendix A.4, Merging the Arbora Experts' Paths) | `eval/offline/README.md`, "Table 5 (Appendix A.4, Merging the Arbora Experts' Paths)" (`merge_rules.py`) | in the table |
| n-gram lookup, 43.7% and 68.1% slower (Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "N-gram lookup" (`--methods "dflash2 ngram"`) | that section |
| Temperature 1e-4 reproduces greedy decoding (Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "Table 1 (main results) and Table 6 (Appendix C.1, Per Target)" (`--temperature 1e-4`, `--reference`) and `tests/test_tree_sampling.py` | the differences of T=0, plus exact ties of the logits |
| Trace-driven against serving AL, the renormalized marginal (5.55), where runs stop, the upper bound 9.14 (Appendix B.2, Trace-Driven Evaluation) | `eval/offline/README.md`, "Appendix B.2 (Trace-Driven Evaluation)" and "Where runs stop on Qwen3-8B" | those sections |
| Table 7 (Appendix C.2, Path Scorer) | `eval/serving/README.md`, "Table 7 (Appendix C.2, Path Scorer)" and "Table 19 (Appendix D.2, More Targets)" | in the table |
| Table 8 (Appendix C.2, Path Scorer) | `eval/offline/README.md`, "Table 8 (Appendix C.2, Path Scorer)" (`train_qwen3.8-27b.sh ... ce`, `train_cached.py --eval-weights`) | in the table |
| Table 10 (Appendix C.2, Path Scorer) | `training/path_scorer/README.md` and `eval/offline/README.md`, "Table 10 (Appendix C.2, Path Scorer)" (`training/path_scorer/select_lr.py`) | in the table |
| Table 11 (Appendix C.3, Arbora Experts), 10.2% and 1.7% (Section 4.3); each Arbora expert alone and a second random seed (Appendix C.3) | training: `training/README.md`, "Other rows of Table 11"; AL: `eval/offline/README.md`, "Table 11 (Appendix C.3, Arbora Experts)" (`compare_drafts.py`, `bestfirst_tree.py`) | in the table and that section |
| Figure 4 (Appendix C.4, Tokens Verified per Step) | `eval/offline/README.md`, "Figure 4 (Appendix C.4, Tokens Verified per Step)" (`dump_lattice.sh`, `selector_headroom.py`, `tree_compare.py`, `eval/figures/fig_al_budget.py`) | table in that section |
| Tables 13 and 14 (Appendix C.4, Tokens Verified per Step) | `eval/serving/README.md`, "Tables 13 and 14 (Appendix C.4, Tokens Verified per Step)" | in the tables |
| Table 15 (Appendix C.5, High Load) | `eval/serving/README.md`, "Table 15 and Figure 5 (Appendix C.5, High Load)" | in the table |
| Figure 5 (Appendix C.5, High Load) | `eval/figures/fig_concurrency.py` on the same runs and the one-request runs of Table 6 (Appendix C.1, Per Target) | Table 15 (Appendix C.5, High Load) |
| Table 16 (Appendix C.6, Per-Step Latency) | `eval/serving/README.md`, "Table 16 (Appendix C.6, Per-Step Latency)" (`profile/profile_step.sh`) | in the table |
| Table 17 (Appendix D.1, Domains and Public Benchmarks) | `eval/serving/README.md`, "Table 17 (Appendix D.1, Domains and Public Benchmarks)" (`confidence_split.py --by-domain`) | in the table |
| Table 18 (Appendix D.1, Domains and Public Benchmarks) | `data/public/` and `eval/serving/README.md`, "Table 18 (Appendix D.1, Domains and Public Benchmarks)" | in the table |
| Table 19 (Appendix D.2, More Targets) | `eval/serving/README.md`, "Table 19 (Appendix D.2, More Targets)" | in the table |
| Table 20 (Appendix D.3, Released Drafters) | `eval/serving/README.md`, "Table 20 (Appendix D.3, Released Drafters)" | in the table |
| Table 22 (Appendix E.1, An Arbora Expert for a New Domain) | `training/README.md` (SWE expert), `data/swe/`, `eval/serving/README.md`, "Table 22 (Appendix E.1, An Arbora Expert for a New Domain)" (`--plain-chain --max-tokens 512 --disable-thinking`) | in the table |
| Tables 23 and 24 and Figure 6 (Appendix E.2, Learning a New Domain Online), Section 4.5 | `training/online/`, `data/online/`, [`eval/online/README.md`](eval/online/README.md), `eval/figures/fig_online.py` | in the tables; Section 4.5 in `eval/online/README.md` |

Figure 2 (method) is a diagram; its panel (f) repeats -0.5%, -2.3% and -8.3% of Table 24 (Appendix E.2, Learning a New
Domain Online). Figure 3 (Arbora experts) is a diagram and Table 2 (Appendix A.1, Draft-Tree Designs Compared) is
qualitative. The figure scripts need matplotlib, which no environment pins (`envs/cpu/bin/python -m pip install
matplotlib`).

Not included in this repository:

- Section 2 and Appendix B.2 (Trace-Driven Evaluation): how often the DFlash2 chain and DFlash2 + DDTree stop on a token
  inside or outside the candidates on Qwen3.8-27B (Section 2's 86%, 85% and the 14% from which (B) rises; the shares of
  Appendix B.2, also with only the first 4 or 8 candidates kept), and the ranks of the tokens on which the frozen
  drafter's tree stops on Qwen3-8B (Appendix B.2).
- Section 3.4 and Table 3 (Appendix A.3, Training Details): how often the experts' first tokens differ from the frozen
  drafter's (Section 3.4's 60% and 3%).
- Section 4.2 and Table 21 (Appendix D.4, GRAFT and TAPS): Arbora's AL against TAPS (3.6-8.2% higher) and GRAFT
  (5.1-14.9% higher).
- Section 4.3 and Appendix C.3 (Arbora Experts): Table 12 (the experts restricted to the frozen drafter's top K tokens,
  with the shares Section 4.3 quotes from it); the distinct candidates in the trees (Section 4.3's 17% and 33%, and
  Section 2's about two per position); the other analyses in the text of Appendix C.3 (the experts listing only their top
  4 tokens, the experts restricted to the frozen drafter's top 8 or top 64 tokens, the gain by how the frozen drafter's
  tree stops, the experts' probabilities averaged per position); the trace-driven comparison on Qwen3.8-27B with the path
  selector's scores of the drafter trained 47,800 more steps (trained in `training/README.md`; 0.2%) against eight
  experts (2.6%); and training the Arbora experts with the tree loss.
- Appendix A.3 (Training Details): the analysis of how the experts differ (the 4,471 blocks with one longest expert, the
  rank of the target's token there, the mutual information with the domain, the 98.9% and 97.2%); the experts' stopping
  point checked on 500 held-out prompts, on 1,000 resamplings of the evaluation prompts, and over the last 3,000 steps on
  Qwen3.8-27B (0.4%).
- Appendix A.4 (Merging the Arbora Experts' Paths): the eight Qwen3.8-27B experts merged by their own probabilities
  against the best single expert (5.81 and 5.40).
- Appendix B.1 (Parameter Settings): the other summaries of the ten rounds (the median, and the mean without each
  method's fastest and slowest round) and the AL standard deviation; the released Qwen3.8-27B drafter at blocks of 8;
  DFlash2 + DDTree with 8 or 16 candidates on Qwen3-8B.
- Appendix B.2 (Trace-Driven Evaluation) and Appendix C.2 (Path Scorer): the trace-driven AL of the path scorer on
  Qwen3-8B (5.67 and 5.84, and its 1.0% over the cross-entropy path selector); Table 9 (changes to the scores and the
  selection); training the path scorer at several N together.
- Appendix E.2 (Learning a New Domain Online): the time per step of nine experts against eight (0.063 ms).

Throughput depends on the GPU, driver and host. On the same prompts the AL varies little: over the paper's ten rounds its
standard deviation is at most 0.02 at T=0 and 0.05 at T=1 (Appendix B.1). Expect throughput to match up to measurement
noise on the same hardware.

## Tests

```bash
envs/cpu/bin/python -m pytest -q tests
```

`tests/test_tree_sampling.py` needs torch, triton and scipy and the built stacks `qwen3-8b-samp` and `d2-tree-samp`, which the
`cpu` environment does not provide: there it is skipped. Its docstring has the command for another environment.

## License

Apache License 2.0 (`LICENSE`). Third-party code and its licenses are listed in `NOTICE`.
