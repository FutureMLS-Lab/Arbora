# Serving measurements

Scripts that reproduce the paper's serving numbers: throughput (tok/s), acceptance length (AL) and the lossless check
for Table 1 (main results), the parameter settings of Appendix B.1 (Parameter Settings) and, in the appendix, Table 6
(Appendix C.1, Per Target), Table 7 (Appendix C.2, Path Scorer), Tables 13 and 14 (Appendix C.4, Tokens Verified per
Step), Table 15 (Appendix C.5, High Load), Table 16 (Appendix C.6, Per-Step Latency), Tables 17 and 18 (Appendix D.1,
Domains and Public Benchmarks), Table 19 (Appendix D.2, More Targets), Table 20 (Appendix D.3, Released Drafters) and
Table 22 (Appendix E.1, An Arbora Expert for a New Domain). The numbers to expect are in the tables of the paper; the
commands below name the table each one reproduces. Tables, figures and appendices are given with their numbers and titles
in the paper.

## Files

| File | Purpose |
|---|---|
| `common.sh` | paths (build root, Python environments, model directory), CPU pinning, server start/stop helpers |
| `methods.sh` | the serving stack, flags and `ARBORA_*` switches of every (model, method) pair |
| `launch_server.sh` | start one server with those settings and wait until it is healthy (`--print` shows the command) |
| `measure.sh` | run the client passes against a running server and write `result.json` / `outputs.jsonl` |
| `run_bench.sh` | one cell: start the server, measure, stop the server |
| `run_rounds.sh` | rotated rounds: every round runs each method once (one server per run), order rotated by one per round |
| `run_server_rounds.sh` | several rounds on one server (GLM-5.3-Flash and MiniMax-M3.1-Flash) |
| `run_reference.sh` | target-only greedy outputs with top-2 log-probs, the reference of the lossless check |
| `summarize_rounds.py` | tables: each method's three fastest rounds, the sampling rule, or each cell's fastest round; lossless check |
| `swe_table.py` | Table 22 (Appendix E.1, An Arbora Expert for a New Domain) from three drafters' runs |
| `confidence_split.py` | AL gain per fifth of the prompts by the target's mean top-token probability (high-entropy tasks, Section 4.2 and Appendix D.1) and per domain (Table 17) |
| `bench_result.py` | reduce one measurement to `result.json` (tok/s, AL, latencies, per-domain numbers) |
| `clients/record_chat_serving.py` | Qwen3-8B client (`/v1/chat/completions`); `verify_eval_contract.py`: optional check of the eval file against a contract |
| `clients/record_generate_serving.py` | client for all other targets (`/generate`) |
| `clients/lossless_client.py`, `clients/lossless_compare.py` | greedy generations for the lossless check and a stand-alone comparison |
| `profile/` | per-step time breakdown from torch-profiler traces |

## Requirements

- H100 80GB GPUs. Qwen3-8B runs on one GPU; Qwen3.8-27B and the other ~30B targets on two (tensor parallel 2);
  GLM-5.3-Flash and MiniMax-M3.1-Flash on eight (tensor parallel 8); the released Qwen3-8B drafter on one.
- The patched SGLang stacks under `${ARBORA_BUILD:-build}/serving/<stack>/` and the Python environments under
  `${ARBORA_ENVS:-envs}/` (see [`docs/setup.md`](../../docs/setup.md)). `methods.sh` lists which stack and environment each row uses:

  | Stacks | Environment | Rows |
  |---|---|---|
  | `qwen3-8b`, `qwen3-8b-samp` | `aurora` | Qwen3-8B with our drafters, at T=0 and T=1 |
  | `d2-chain`, `d2-tree`, `d2-arbora-experts` and their `-samp` copies, `d2-arbora-experts-nsweep` | `sglang-main` | Qwen3.8-27B; `d2-chain` and `d2-tree` also serve Qwen3.6-35B-A3B and the released Qwen3.8-27B and Qwen3-8B drafters, `d2-chain` also DFlash2 on Muse-Glimmer-30B |
  | `d2-tree-swa`, `d2-gemma`, `d2-gemma-tree` | `sglang-main` | Muse-Glimmer-30B and Gemma-4-31B-it |
  | `glm`, `glm-samp` | `sglang-glm` | GLM-5.3-Flash, five rows |
  | `minimax`, `minimax-samp` | `sglang-glm` | MiniMax-M3.1-Flash, five rows |
  | `ngram` | `sglang-glm` | the n-gram reference, and the target alone and DFlash2 with the released drafter, on unpatched SGLang |

- Models. Targets and released drafters are loaded by their Hugging Face ids (table of ids and revisions in
  [`docs/models-and-data.md`](../../docs/models-and-data.md); to pin a revision, download it and pass the directory with `TARGET` and `RELEASED_DRAFTER`;
  `DRAFT` replaces the draft of every row of a run). Our trained weights are on Hugging Face under `arbora-anon/<name>`;
  every script also takes local directories. Download (or train) them and
  place them under `${ARBORA_MODELS:-models}/` with the local names listed at the top of `methods.sh`, or give any path
  with the `TARGET`, `DRAFT`, `PATH_SCORER` and `CHAIN_SELECTOR` variables:

  | Hugging Face repository | Local name under `ARBORA_MODELS` |
  |---|---|
  | `arbora-anon/arbora-qwen3-8b-drafter` | `qwen3-8b-drafter` |
  | `arbora-anon/arbora-qwen3-8b-selector-ce` (CE-trained path selector of the Qwen3-8B DFlash2 row) | `qwen3-8b-selector.safetensors` |
  | `arbora-anon/arbora-qwen3-8b-path-scorer` (tree-loss path scorer, step 12,000) | `qwen3-8b-path-scorer.safetensors` |
  | `arbora-anon/arbora-qwen3-8b-experts` | `qwen3-8b-experts` |
  | `arbora-anon/arbora-qwen3.8-27b-drafter` | `qwen3.8-27b-drafter` (after `export_d2_for_sglang.py`, below) |
  | `arbora-anon/arbora-qwen3.8-27b-experts` | `qwen3.8-27b-experts` (after `export_d2_for_sglang.py`) |
  | `arbora-anon/arbora-qwen3.8-27b-path-scorer` | put into both by `build_scorer_export.py`: `qwen3.8-27b-drafter-path-scorer`, `qwen3.8-27b-experts-path-scorer` |
  | `arbora-anon/arbora-minimax-m3.1-flash-experts` | `minimax-m3.1-flash-experts` (before the path scorer is put in) |
  | `arbora-anon/arbora-minimax-m3.1-flash-path-scorer` | put into the released drafter and into the Arbora experts by `build_scorer_export.py`: `minimax-m3.1-flash-drafter-path-scorer`, `minimax-m3.1-flash-experts-path-scorer` |
  | `arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer` | put into the released drafter: `qwen3.6-35b-a3b-drafter-path-scorer` |
  | `arbora-anon/arbora-muse-glimmer-30b-path-scorer` | put into the released drafter: `muse-glimmer-30b-drafter-path-scorer` |
  | `arbora-anon/arbora-gemma-4-31b-it-path-scorer` | put into `gemma-4-31b-it-drafter` (below): `gemma-4-31b-it-drafter-path-scorer` |

  A single-file repository is downloaded with `hf download arbora-anon/<repo> <file name> --local-dir $ARBORA_MODELS`
  (the file name is the local name above); a directory with `hf download arbora-anon/<repo> --local-dir
  $ARBORA_MODELS/<local name>`. The two MiniMax-M3.1-Flash repositories are under the MiniMax Community License, for
  non-commercial use only. GLM-5.3-Flash's path scorer and Arbora experts are not released (its drafter's license does not
  allow distributing derived weights); train them with `training/`.

- Evaluation data: the evaluation prompt file (`$EVAL`; format in [`../../data/README.md`](../../data/README.md)) and
  the public sets built by `data/public/`, as JSONL files. Rows carry `id`, `domain` (label for per-domain
  reporting) and `conversations` (the clients send all messages except the last assistant one). The paper's
  fixed-500 is 500 prompts, 100 for each of five domains (code, math, factual questions, creative writing, chat; labels
  `code`, `math`, `factual_qa`, `creative_writing`, `general`); it is not released, so any file in this format takes its
  place and the numbers change with the prompts.
- `CUDA_VISIBLE_DEVICES` selects the GPUs. `BENCH_CPUS=<list>` pins server and client with `taskset`: the paper's Qwen3-8B
  throughput runs used 8 CPUs on the GPU's NUMA node, its Qwen3.8-27B runs the CPUs of the two GPUs' NUMA node. It does
  not change AL. Optional:
  `CUDA_DRIVER_LIB_DIR` when `libcuda.so` is not on the default library path.
- `common.sh` exports `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`: the paper's runs had it set for every process.
- The stacks on SGLang 0.5.12.post1 (`qwen3-8b`, `qwen3-8b-samp`, `qwen3-8b-online`, `train-target`) check at server
  start for the package `sgl-kernel` 0.3.21, which the `aurora` environment does not have (it has `sglang-kernel`
  0.4.2.post2). `methods.sh`, `eval/online/serve_online.sh` and `training/scripts/train_8b_aurora.sh` set
  `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`, which skips the check; a server started by hand on these stacks needs it too.
- The rows with Arbora experts on Qwen3-8B and Qwen3.8-27B compile CUDA kernels when the server starts and need a CUDA
  toolkit on the host ([`docs/setup.md`](../../docs/setup.md), "Setup").

Our Qwen3.8-27B checkpoints are in the speculators layout; convert them and add the path scorer (the scorer file is
the `model.safetensors` of `arbora-anon/arbora-qwen3.8-27b-path-scorer`):

```bash
M=${ARBORA_MODELS:-models}; P=training/path_scorer; PY=envs/sglang-main/bin/python
$PY $P/export_d2_for_sglang.py <arbora-qwen3.8-27b-drafter dir> $M/qwen3.8-27b-drafter --target <Qwen3.8-27B dir>
$PY $P/export_d2_for_sglang.py <arbora-qwen3.8-27b-experts dir> $M/qwen3.8-27b-experts --target <Qwen3.8-27B dir>
$PY $P/build_scorer_export.py $M/qwen3.8-27b-drafter <path scorer>/model.safetensors $M/qwen3.8-27b-drafter-path-scorer
$PY $P/build_scorer_export.py $M/qwen3.8-27b-experts <path scorer>/model.safetensors \
  $M/qwen3.8-27b-experts-path-scorer
```

Two released drafters need a conversion first (only `config.json` of the target is read). The converted Qwen3-8B
drafter also serves the DFlash2 row that the n-gram reference is compared with, on unpatched SGLang. The revisions are
those of [`docs/models-and-data.md`](../../docs/models-and-data.md):

```bash
M=${ARBORA_MODELS:-models}
hf download RedHatAI/gemma-4-31B-it-speculator.dflash2 --revision b0cd01b4918aae6b6388272950c4f9851734674b --local-dir $M/src/gemma-drafter
hf download google/gemma-4-31B-it config.json --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --local-dir $M/src/gemma-4-31B-it
envs/sglang-main/bin/python training/path_scorer/export_d2_for_sglang.py $M/src/gemma-drafter $M/gemma-4-31b-it-drafter --target $M/src/gemma-4-31B-it
hf download RedHatAI/Qwen3-8B-speculator.dflash2 --revision e1c737a13c34ba1e1f0f739e02af0bf082fe8080 --local-dir $M/src/qwen3-8b-drafter
hf download Qwen/Qwen3-8B config.json --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir $M/src/Qwen3-8B
envs/sglang-main/bin/python training/path_scorer/export_d2_for_sglang.py $M/src/qwen3-8b-drafter $M/qwen3-8b-released-drafter --target $M/src/Qwen3-8B
```

MiniMax-M3.1-Flash and the three more targets of Appendix D.2 (More Targets: Qwen3.6-35B-A3B, Muse-Glimmer-30B and
Gemma-4-31B-it): the path scorer goes into a local copy of the released drafter (Gemma-4-31B-it: into the converted
`gemma-4-31b-it-drafter` above) and, on MiniMax-M3.1-Flash, into the Arbora experts, which go to
`$M/minimax-m3.1-flash-experts` first. Each scorer file is the `.safetensors` file of its
`arbora-anon/arbora-<target>-path-scorer`. When you train them yourself, the commands of
[`../../training/path_scorer/README.md`](../../training/path_scorer/README.md) (section "Targets with a released DFlash2
drafter") and [`../../training/README.md`](../../training/README.md) write these directories directly.

```bash
M=${ARBORA_MODELS:-models}; P=training/path_scorer; PY=envs/sglang-main/bin/python
hf download incoai/MiniMax-M3.1-Flash-DFlash2 --revision ac07a7c1ecaae26a7ace595756124dca974b432d --local-dir $M/src/minimax-drafter
hf download incoai/Qwen3.6-35B-A3B-DFlash2 --revision 51ef7b6923ad6c14cb1bb41c37a9041446496ab6 --local-dir $M/src/qwen3.6-drafter
hf download z-lab/Muse-Glimmer-30B-DFlash2 --revision b54ffdd11fa9cfe2af370012e5763d492c904128 --local-dir $M/src/muse-drafter
$PY $P/build_scorer_export.py $M/src/minimax-drafter <minimax path scorer>.safetensors $M/minimax-m3.1-flash-drafter-path-scorer
$PY $P/build_scorer_export.py $M/minimax-m3.1-flash-experts <minimax path scorer>.safetensors \
  $M/minimax-m3.1-flash-experts-path-scorer
$PY $P/build_scorer_export.py $M/src/qwen3.6-drafter <qwen3.6 path scorer>.safetensors $M/qwen3.6-35b-a3b-drafter-path-scorer
$PY $P/build_scorer_export.py $M/src/muse-drafter <muse path scorer>.safetensors $M/muse-glimmer-30b-drafter-path-scorer
$PY $P/build_scorer_export.py $M/gemma-4-31b-it-drafter <gemma path scorer>.safetensors $M/gemma-4-31b-it-drafter-path-scorer
```

GLM-5.3-Flash: the drafter's license (CC BY-NC-ND 4.0) does not allow distributing weights derived from it, so neither
its path scorer nor its Arbora experts are released. Download the released drafter and train both with
[`../../training/path_scorer/README.md`](../../training/path_scorer/README.md) (section "Targets with a released DFlash2
drafter") and [`../../training/README.md`](../../training/README.md); their commands write, with
`training/path_scorer/build_scorer_export.py`, the two directories `methods.sh` reads:

| Local name under `ARBORA_MODELS` | Content | Rows |
|---|---|---|
| `glm-5.3-flash-drafter-path-scorer` | the released drafter with your trained path scorer | Arbora w/o experts |
| `glm-5.3-flash-experts-path-scorer` | your Arbora experts on the released drafter, with the same path scorer | Arbora w/o path scorer, Arbora |

MiniMax-M3.1-Flash: DFlash2 and DFlash2 + DDTree use the released drafter; Arbora w/o experts uses the released drafter
with the trained path scorer (`minimax-m3.1-flash-drafter-path-scorer`); Arbora w/o path scorer and Arbora use the
Arbora experts with the same path scorer (`minimax-m3.1-flash-experts-path-scorer`; Arbora w/o path scorer does not read
the path scorer). The three more targets: DFlash2 and DFlash2 + DDTree use the released drafter, Arbora w/o experts the
released drafter with the trained path scorer. The released Qwen3.8-27B and Qwen3-8B drafters of Appendix D.3 (Released
Drafters) use their released path selectors on every row.

Checkpoint and config keys such as `specialist_*`, `token_moe*`, `exd`, `router_*` are historical names, kept so that
saved weights load ([`docs/setup.md`](../../docs/setup.md), "Repository layout"). Server switch names such as `ARBORA_DFLASH_ROUTER_*`, `ARBORA_DFLASH_FUSED_SHARED`
and `SGLANG_DFLASH_BENCH_ROUTE_TRACE` are historical too: with the switches of `methods.sh`, every draft pass of the rows
with Arbora experts runs the frozen drafter with one Arbora expert at weight 1, and no router chooses an expert.

## Methods

| `METHOD` | Paper row | What runs |
|---|---|---|
| `target` | target alone | autoregressive decoding, no drafter |
| `dflash2` | DFlash2 | one chain chosen by the DFlash2 path selector, 16 tokens verified per step |
| `ddtree` | DFlash2 + DDTree | best-first tree scored by the drafter's per-position marginals |
| `arbora-no-experts` | Arbora w/o experts (E = 0) | best-first tree of the paths ranked by the path scorer, on the frozen drafter alone |
| `arbora-no-scorer` | Arbora w/o path scorer | eight Arbora experts, merged tree scored by their own probabilities |
| `arbora` | Arbora (E = 8) | eight Arbora experts, merged tree ranked by the path scorer |
| `ngram` | n-gram lookup | no drafter; models `qwen3-8b-upstream` and `qwen3.8-27b-upstream` |

Every method verifies N = 16 tokens per step unless `--tokens-per-step` is given. All shared parts (target, drafter,
attention, verification) use the same SGLang implementation at the same precision; the switches in `methods.sh`
only change the parts Arbora adds, and DDTree shares the tree construction and the tree mask. The released DFlash2
drafters of Qwen3-8B, Qwen3.8-27B, Qwen3.6-35B-A3B, Gemma-4-31B-it, GLM-5.3-Flash and MiniMax-M3.1-Flash were trained with
blocks of 8 positions; they draft 16 here, like every other row (Appendix B.1, Parameter Settings).

## Metrics

- **tok/s**: completion tokens of the measured requests divided by the measured wall-clock time of the pass (with
  several measured passes on one server: summed tokens over summed time). Every pass starts with 10 uncounted
  warm-up requests.
- **AL** (tokens per verification step):
  - Qwen3-8B with our drafters: the server writes one line per draft block to `acceptance.jsonl`;
    AL = (accepted draft tokens + blocks) / blocks, pooled over all requests the server measured.
  - all other targets: AL = sum of completion tokens / sum of verify steps (`spec_verify_ct` in the response
    metadata), pooled over requests.
- **Public sets in one file** (`--by-domain`): per set, tokens / summed request latency at one request, and its AL.
- Requests have thinking on, except in Table 22 (Appendix E.1, An Arbora Expert for a New Domain) and in the online
  learning of `eval/online`; requests from the evaluation prompt file generate up to 128 tokens, public-set requests up
  to 512. The clients always send temperature 0: at T=1 the server samples the target's token (`--temperature`,
  `ARBORA_SAMPLE_TEMP`) while each drafter still builds its tree or chain from its highest-scoring tokens.

## Measurement protocol (Appendix B.1, Parameter Settings)

- Qwen3-8B and Qwen3.8-27B: a round runs every method once, one after the other on the same GPU(s), each with its own
  server; the order rotates by one method per round (`run_rounds.sh`).
- GLM-5.3-Flash and MiniMax-M3.1-Flash: a server takes long to start, so each method gets one server and its 10 rounds
  run back to back (`run_server_rounds.sh`); DFlash2 is split into 5 rounds before and 5 after the other rows.
- Qwen3.8-27B with a drafter: one uncounted warm-up pass over the eval file before the measured pass (`run_bench.sh`
  default). Qwen3-8B at one request: the 10 warm-up requests only. Cells with concurrent requests on Qwen3-8B:
  `--warmup-passes 1`.
- Table 1 (main results) and Table 6 (Appendix C.1, Per Target) at T=0: 10 rounds per method; each method reports the
  mean of its own three fastest rounds, for tok/s and AL (`summarize_rounds.py --rule top3`). Gains are computed from
  these means.
- Tables 1 and 6 at T=1: 10 rounds per method, which draw different samples; tok/s is the mean of the three fastest
  rounds and AL the mean of the ten (`--rule sampling`). In `run_rounds.sh` round k of every method uses seed k; on
  `run_server_rounds.sh` the seed is the server's first round (DFlash2 1 and 6, the other rows 1).
- The concurrent requests, the released drafters, the public benchmarks, the scans over tokens verified per step and the
  target alone: rounds that alternate between methods, 5 for the concurrent requests and 3 for the others; each cell
  reports its fastest round (`--rule fastest`). Tables 7 and 19 combine both rules (see their sections).
- Lossless check, every round at T=0: the outputs of each run are compared with the target alone
  (`run_reference.sh`): identical outputs, and at the first differing token the gap between the target's two best
  log-probs. All differences in the Qwen runs are near ties (gap at most 0.5 on Qwen3-8B, 0.375 on Qwen3.8-27B). On
  GLM-5.3-Flash and MiniMax-M3.1-Flash a forward pass over 16 tokens and one over a single token differ more, on every row
  including DFlash2, so gaps above 1 appear there; judge these two targets by comparing a row with the DFlash2 row, not with
  zero.
- At temperature 1e-4 the sampling implementation reproduces greedy decoding: the draws equal the argmax except at exact
  ties of the logits, and the outputs differ from the target alone only where they also differ at T=0 or at such ties.

## Commands

Set `EVAL=<evaluation prompt file>`, `PUB=data/public/built` and `S=eval/serving`.
The Python tools below need only the standard library (`python3`), except `summarize_rounds.py --tokenizer`, which needs
transformers (`envs/aurora/bin/python`), and the figure script, which needs matplotlib ([`docs/reproducing.md`](../../docs/reproducing.md)).
All result directories below are examples. The paper's Qwen3-8B and Qwen3.8-27B throughput commands ran with
`BENCH_CPUS=<CPUs of the GPU's NUMA node>` in front of them: the two Table 1 blocks export it; set it the same way for the other
sections on these targets. GLM-5.3-Flash and MiniMax-M3.1-Flash ran without it. It does not change AL.

### Table 1 (main results) and Table 6 (Appendix C.1, Per Target), Qwen3-8B (one GPU)

```bash
export CUDA_VISIBLE_DEVICES=0 BENCH_CPUS=<CPUs of the GPU's NUMA node>
ALL="dflash2 ddtree arbora-no-experts arbora-no-scorer arbora"
bash $S/run_reference.sh qwen3-8b --eval $EVAL --out runs/qwen3-8b/reference.jsonl
# T=0
bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --rounds 10 --eval $EVAL --out runs/qwen3-8b/main
envs/aurora/bin/python $S/summarize_rounds.py runs/qwen3-8b/main --rule top3 --reference runs/qwen3-8b/reference.jsonl --tokenizer Qwen/Qwen3-8B
# T=1
bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --rounds 10 --temperature 1.0 --eval $EVAL --out runs/qwen3-8b/t1
python3 $S/summarize_rounds.py runs/qwen3-8b/t1 --rule sampling
# temperature 1e-4 against the target alone: one round, seed 11
bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --first-round 11 --rounds 11 --temperature 1e-4 --eval $EVAL --out runs/qwen3-8b/t1e-4
envs/aurora/bin/python $S/summarize_rounds.py runs/qwen3-8b/t1e-4 --rule fastest --reference runs/qwen3-8b/reference.jsonl --tokenizer Qwen/Qwen3-8B
```

`--contract <file>` (optional) makes the client check the eval file first (file hash, ordered ids and prompts,
domain counts); `data/public/make_public_contract.py <eval.jsonl> <contract.json>` writes such a file.

### Table 1 (main results) and Table 6 (Appendix C.1, Per Target), Qwen3.8-27B (two GPUs)

```bash
export CUDA_VISIBLE_DEVICES=0,1 BENCH_CPUS=<CPUs of the GPU's NUMA node>
ALL="dflash2 ddtree arbora-no-experts arbora-no-scorer arbora"
bash $S/run_reference.sh qwen3.8-27b --eval $EVAL --out runs/qwen3.8-27b/reference.jsonl
bash $S/run_rounds.sh qwen3.8-27b --methods "$ALL" --rounds 10 --eval $EVAL --out runs/qwen3.8-27b/main
python3 $S/summarize_rounds.py runs/qwen3.8-27b/main --rule top3 --reference runs/qwen3.8-27b/reference.jsonl
bash $S/run_rounds.sh qwen3.8-27b --methods "$ALL" --rounds 10 --temperature 1.0 --eval $EVAL --out runs/qwen3.8-27b/t1
python3 $S/summarize_rounds.py runs/qwen3.8-27b/t1 --rule sampling
bash $S/run_rounds.sh qwen3.8-27b --methods "$ALL" --first-round 11 --rounds 11 --temperature 1e-4 --eval $EVAL --out runs/qwen3.8-27b/t1e-4
python3 $S/summarize_rounds.py runs/qwen3.8-27b/t1e-4 --rule fastest --reference runs/qwen3.8-27b/reference.jsonl
```

### Table 1 (main results) and Table 6 (Appendix C.1, Per Target), GLM-5.3-Flash and MiniMax-M3.1-Flash (eight GPUs)

The same commands for both targets. DFlash2 is measured on two servers, before and after the other rows.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; unset BENCH_CPUS
REST="ddtree arbora-no-experts arbora-no-scorer arbora"
for T in glm-5.3-flash minimax-m3.1-flash; do
  bash $S/run_reference.sh $T --eval $EVAL --out runs/$T/reference.jsonl
  # T=0
  O=runs/$T/main
  bash $S/run_server_rounds.sh $T dflash2 --first-round 1 --rounds 5 --eval $EVAL --out $O
  for m in $REST; do bash $S/run_server_rounds.sh $T $m --rounds 10 --eval $EVAL --out $O; done
  bash $S/run_server_rounds.sh $T dflash2 --first-round 6 --rounds 5 --eval $EVAL --out $O
  python3 $S/summarize_rounds.py $O --rule top3 --reference runs/$T/reference.jsonl
  # T=1
  O=runs/$T/t1
  bash $S/run_server_rounds.sh $T dflash2 --first-round 1 --rounds 5 --temperature 1.0 --eval $EVAL --out $O
  for m in $REST; do bash $S/run_server_rounds.sh $T $m --rounds 10 --temperature 1.0 --eval $EVAL --out $O; done
  bash $S/run_server_rounds.sh $T dflash2 --first-round 6 --rounds 5 --temperature 1.0 --eval $EVAL --out $O
  python3 $S/summarize_rounds.py $O --rule sampling
  # temperature 1e-4 against the target alone: one server and one round per method, seed 11
  for m in dflash2 $REST; do
    bash $S/run_server_rounds.sh $T $m --first-round 11 --rounds 1 --temperature 1e-4 --eval $EVAL --out runs/$T/t1e-4
  done
  python3 $S/summarize_rounds.py runs/$T/t1e-4 --rule fastest --reference runs/$T/reference.jsonl
done
```

The GLM-5.3-Flash rows need your own trained weights (see Requirements). The MiniMax-M3.1-Flash rows Arbora w/o experts,
Arbora w/o path scorer and Arbora read `minimax-m3.1-flash-drafter-path-scorer` and
`minimax-m3.1-flash-experts-path-scorer` (see Requirements). `methods.sh` sets `--context-length 16384` and
`--speculative-draft-attention-backend fa3` on every GLM-5.3-Flash row with a drafter: eight draft passes do not fit
without them, and with SGLang's defaults the DFlash2 row measures about 328.6 instead of 370.0 tok/s.

On a machine where flashinfer has not compiled its kernels yet, the first MiniMax-M3.1-Flash server can stop on SGLang's
watchdog (300 s for one forward batch) while flashinfer compiles its top-k kernel. The scripts pass no extra server
flags: start that server once by hand, with `--watchdog-timeout 1800` added to the command that
`bash $S/launch_server.sh minimax-m3.1-flash <method> --print` prints, and send it one request; flashinfer keeps the
compiled kernel in its cache for the later servers.

### Speedups over the target alone

Section 4.2 and Appendix B.1 (Parameter Settings): the speedups divide the throughputs of Table 1 (main results) by the
target alone's: Arbora runs 3.3x and 3.7x as fast as the target alone on Qwen3-8B and Qwen3.8-27B, DFlash2 2.7x and 3.1x.
The target alone is measured in 3 rounds that alternate it with DFlash2 and Arbora w/o experts, fastest round per cell.

```bash
CUDA_VISIBLE_DEVICES=0 bash $S/run_rounds.sh qwen3-8b --methods "target dflash2 arbora-no-experts" --rounds 3 \
  --eval $EVAL --out runs/qwen3-8b/speedup
python3 $S/summarize_rounds.py runs/qwen3-8b/speedup --rule fastest --baseline target
CUDA_VISIBLE_DEVICES=0,1 bash $S/run_rounds.sh qwen3.8-27b --methods "target dflash2 arbora-no-experts" --rounds 3 \
  --eval $EVAL --out runs/qwen3.8-27b/speedup
python3 $S/summarize_rounds.py runs/qwen3.8-27b/speedup --rule fastest --baseline target
```

Expected for the target alone: 155.3 tok/s on Qwen3-8B and 87.5 tok/s on Qwen3.8-27B. The speedups are then 510.9 and
422.1 tok/s (Arbora and DFlash2 in Table 1) over 155.3, and 327.8 and 271.7 tok/s over 87.5. `--baseline target` prints
the ratios of this run's own rows, which are not the numbers of the paper.

### High-entropy tasks (Section 4.2; Appendix D.1, Domains and Public Benchmarks)

Appendix D.1: the prompts are ranked by the mean probability of the target's most probable token over each prompt's output
(from the reference of Table 1) and split into fifths; per fifth, the AL gain of Arbora over DFlash2 pools all rounds of
each method of Table 1 (main results) at T=0. No new measurement.

```bash
for T in qwen3-8b qwen3.8-27b glm-5.3-flash minimax-m3.1-flash; do
  python3 $S/confidence_split.py runs/$T/main --reference runs/$T/reference.jsonl
  python3 $S/confidence_split.py runs/$T/main --reference runs/$T/reference.jsonl --drop-domain math
done
```

Expected in the same target order: lowest fifth +32.7, +31.9, +29.3 and +34.6%; highest fifth +18.0, +13.1, +20.4 and
+27.8%; the difference is 14.7, 18.8, 8.9 and 6.9 points (6.9 to 18.8), and 8.9, 16.6, 7.4 and 6.1 points without math
(6.1 to 16.6). The gains on MT-Bench against the other public benchmarks in Section 4.2 are AL ratios of Table 18
(Appendix D.1, Domains and Public Benchmarks).

### Table 17 (Appendix D.1, Domains and Public Benchmarks)

AL gain of Arbora over DFlash2 per domain of the evaluation prompt file, pooled over the ten rounds of Table 1 (main
results) at T=0. No new measurement.

```bash
for T in qwen3-8b qwen3.8-27b glm-5.3-flash minimax-m3.1-flash; do
  python3 $S/confidence_split.py runs/$T/main --by-domain
done
```

Expected: the table; on every main target the gain is highest on creative writing or chat and lowest on math.

### Table 7 (Appendix C.2, Path Scorer)

Arbora w/o experts on the same frozen drafter, before and after the path scorer's training. After: the Arbora w/o experts
rows of Table 6 (Appendix C.1, Per Target) and of Table 19 (Appendix D.2, More Targets). Before: the same row with the
path selector the DFlash2 row uses on this drafter, given by `PATH_SCORER` (Qwen3-8B: the CE-trained path selector) or
`DRAFT` (the drafter with its own path selector); 10 rounds, mean of the three fastest. On the three more targets the
before row is measured with Table 19's DFlash2 and DFlash2 + DDTree rows (next section).

```bash
M=${ARBORA_MODELS:-models}
CUDA_VISIBLE_DEVICES=0 PATH_SCORER=$M/qwen3-8b-selector.safetensors bash $S/run_rounds.sh qwen3-8b \
  --methods arbora-no-experts --rounds 10 --eval $EVAL --out runs/qwen3-8b/before
python3 $S/summarize_rounds.py runs/qwen3-8b/before --rule top3
CUDA_VISIBLE_DEVICES=0,1 DRAFT=$M/qwen3.8-27b-drafter bash $S/run_rounds.sh qwen3.8-27b \
  --methods arbora-no-experts --rounds 10 --eval $EVAL --out runs/qwen3.8-27b/before
python3 $S/summarize_rounds.py runs/qwen3.8-27b/before --rule top3
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
DRAFT=incoai/GLM-5.3-Flash-DFlash2 bash $S/run_server_rounds.sh glm-5.3-flash arbora-no-experts --rounds 10 \
  --eval $EVAL --out runs/glm-5.3-flash/before
python3 $S/summarize_rounds.py runs/glm-5.3-flash/before --rule top3
DRAFT=incoai/MiniMax-M3.1-Flash-DFlash2 bash $S/run_server_rounds.sh minimax-m3.1-flash arbora-no-experts --rounds 10 \
  --eval $EVAL --out runs/minimax-m3.1-flash/before
python3 $S/summarize_rounds.py runs/minimax-m3.1-flash/before --rule top3
```

### Table 19 (Appendix D.2, More Targets)

The released drafters of Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it, two GPUs each. DFlash2 and DFlash2 + DDTree
run in 3 rounds that alternate with Arbora w/o experts on the released path selector (the before row of Table 7, Appendix
C.2), fastest round per cell; `DRAFT` serves the released drafter on all three rows. Arbora w/o experts with the trained
path scorer runs 10 rounds, mean of the three fastest.

```bash
export CUDA_VISIBLE_DEVICES=0,1; M=${ARBORA_MODELS:-models}
R="dflash2 ddtree arbora-no-experts"
DRAFT=incoai/Qwen3.6-35B-A3B-DFlash2 bash $S/run_rounds.sh qwen3.6-35b-a3b --methods "$R" --rounds 3 --eval $EVAL \
  --out runs/qwen3.6-35b-a3b/released
DRAFT=z-lab/Muse-Glimmer-30B-DFlash2 bash $S/run_rounds.sh muse-glimmer-30b --methods "$R" --rounds 3 --eval $EVAL \
  --out runs/muse-glimmer-30b/released
DRAFT=$M/gemma-4-31b-it-drafter bash $S/run_rounds.sh gemma-4-31b-it --methods "$R" --rounds 3 --eval $EVAL \
  --out runs/gemma-4-31b-it/released
for t in qwen3.6-35b-a3b muse-glimmer-30b gemma-4-31b-it; do
  python3 $S/summarize_rounds.py runs/$t/released --rule fastest
  bash $S/run_rounds.sh $t --methods arbora-no-experts --rounds 10 --eval $EVAL --out runs/$t/path-scorer
  python3 $S/summarize_rounds.py runs/$t/path-scorer --rule top3
done
```

Muse-Glimmer-30B runs every row with the prefix cache on (its server does not start with it off) and
`--mem-fraction-static 0.70`; the Gemma-4-31B-it server uses `--mem-fraction-static 0.80`. A new server per round starts
each round with an empty prefix cache.

### Table 20 (Appendix D.3, Released Drafters)

The released Qwen3-8B (one GPU) and Qwen3.8-27B (two GPUs) drafters with their released path selectors and no
training: 3 rounds that alternate the three rows, fastest round per cell.

```bash
R="dflash2 ddtree arbora-no-experts"
CUDA_VISIBLE_DEVICES=0 bash $S/run_rounds.sh qwen3-8b-released --methods "$R" --rounds 3 --eval $EVAL \
  --out runs/qwen3-8b-released/released
python3 $S/summarize_rounds.py runs/qwen3-8b-released/released --rule fastest
CUDA_VISIBLE_DEVICES=0,1 bash $S/run_rounds.sh qwen3.8-27b-released --methods "$R" --rounds 3 --eval $EVAL \
  --out runs/qwen3.8-27b-released/released
python3 $S/summarize_rounds.py runs/qwen3.8-27b-released/released --rule fastest
```

The paper's Qwen3-8B runs pinned server and client to 8 CPUs of the GPU's NUMA node (`BENCH_CPUS`).

### N-gram lookup, the reference without a drafter

Appendix B.1 (Parameter Settings): n-gram lookup is 43.7% and 68.1% slower than DFlash2 with the same released drafter in
the same runtime. Both rows run on unpatched SGLang (stack `ngram`); each run has 50 uncounted prompts, then
`/flush_cache`, which also resets the n-gram table, then the measured pass. 10 rounds, mean of the three fastest.

```bash
CUDA_VISIBLE_DEVICES=0 bash $S/run_rounds.sh qwen3-8b-upstream --methods "dflash2 ngram" --rounds 10 --eval $EVAL \
  --out runs/qwen3-8b/ngram
python3 $S/summarize_rounds.py runs/qwen3-8b/ngram --rule top3
CUDA_VISIBLE_DEVICES=0,1 bash $S/run_rounds.sh qwen3.8-27b-upstream --methods "dflash2 ngram" --rounds 10 --eval $EVAL \
  --out runs/qwen3.8-27b/ngram
python3 $S/summarize_rounds.py runs/qwen3.8-27b/ngram --rule top3
```

Expected: the throughput of the N-gram lookup row against DFlash2 (the `vs DFlash2` column after tok/s) is -43.7% on
Qwen3-8B and -68.1% on Qwen3.8-27B.

### Tables 13 and 14 (Appendix C.4, Tokens Verified per Step)

The N = 16 row of Table 14 repeats Table 6 (Appendix C.1, Per Target) and the DFlash2 (N = 16) row of Table 13 repeats
Table 1 (main results). The Arbora w/o experts and Arbora rows of Table 13 are the N = 64 cells of Table 14; its two
other rows were measured separately, with the settings below.

```bash
# Qwen3-8B: one rotation per N, DFlash2 (N = 16) as the reference; 3 rounds, fastest
export CUDA_VISIBLE_DEVICES=0
for N in 16 32 64 128; do
  bash $S/run_rounds.sh qwen3-8b --methods "dflash2 arbora-no-experts arbora" --tokens-per-step $N --rounds 3 \
    --eval $EVAL --out runs/qwen3-8b/nscan-$N
  python3 $S/summarize_rounds.py runs/qwen3-8b/nscan-$N --rule fastest
done
# Table 13: one uncounted pass and three counted passes; Arbora w/o path scorer with --experts 0,...,7: every draft
# pass gives the first draft layer's MLP its own input, instead of the first draft pass's input for all of them (the
# default, ARBORA_DFLASH_PATHS_L0)
bash $S/run_rounds.sh qwen3-8b --methods ddtree --tokens-per-step 64 --warmup-passes 1 --passes 3 --rounds 3 \
  --eval $EVAL --out runs/qwen3-8b/budget-64
bash $S/run_rounds.sh qwen3-8b --methods arbora-no-scorer --experts 0,1,2,3,4,5,6,7 --tokens-per-step 64 \
  --warmup-passes 1 --passes 3 --rounds 3 --eval $EVAL --out runs/qwen3-8b/budget-64
python3 $S/summarize_rounds.py runs/qwen3-8b/budget-64 --rule fastest

# Qwen3.8-27B: at most 4 running requests (the per-token Gated DeltaNet states of large trees), 1 at N = 128
export CUDA_VISIBLE_DEVICES=0,1
for N in 32 64; do
  bash $S/run_rounds.sh qwen3.8-27b --methods "dflash2 arbora-no-experts arbora" --tokens-per-step $N --max-running 4 \
    --rounds 3 --eval $EVAL --out runs/qwen3.8-27b/nscan-$N
  python3 $S/summarize_rounds.py runs/qwen3.8-27b/nscan-$N --rule fastest
done
bash $S/run_rounds.sh qwen3.8-27b --methods "arbora-no-experts arbora" --tokens-per-step 128 --max-running 1 \
  --rounds 3 --eval $EVAL --out runs/qwen3.8-27b/nscan-128
python3 $S/summarize_rounds.py runs/qwen3.8-27b/nscan-128 --rule fastest
# Table 13: 5 rounds, and the patches' tree-verification attention kernel also at 32 and 64 tokens per step
# (ARBORA_VERIFY_ATTN_NODES; by default it runs at 16 only)
ARBORA_VERIFY_ATTN_NODES=16,32,64 bash $S/run_rounds.sh qwen3.8-27b --methods "ddtree arbora-no-scorer" --tokens-per-step 64 \
  --max-running 4 --rounds 5 --eval $EVAL --out runs/qwen3.8-27b/budget-64
python3 $S/summarize_rounds.py runs/qwen3.8-27b/budget-64 --rule fastest
```

On Qwen3.8-27B `--tokens-per-step` selects the sweep configuration: the drafter keeps its block of 16 positions while
the tree verifies N tokens, and the rows with Arbora experts run on the `d2-arbora-experts-nsweep` stack (N = 32 to 128; at
N = 16 they are the `d2-arbora-experts` rows of Table 6).

### Table 15 and Figure 5 (Appendix C.5, High Load)

Each cell serves the evaluation prompt file three times after one uncounted pass; 5 rounds, fastest round per cell.
The one-request rows are the measurements of Table 6 (Appendix C.1, Per Target). With Arbora experts the server runs a
subset at 4 requests (Qwen3-8B: experts 3, 7, 1 and 5 without the path scorer, experts 3 and 7 with it; Qwen3.8-27B:
experts 3 and 6 without the path scorer, 3, 6, 7 and 0 with it); from 8 requests on it runs the frozen drafter alone, so
those cells equal DFlash2 + DDTree and Arbora w/o experts.

```bash
# Qwen3-8B: three measured passes over the evaluation prompt file
export CUDA_VISIBLE_DEVICES=0
for C in 4 8 16 32; do
  bash $S/run_rounds.sh qwen3-8b --methods "dflash2 ddtree arbora-no-experts" --concurrency $C --warmup-passes 1 --passes 3 \
    --rounds 5 --eval $EVAL --out runs/qwen3-8b/conc-$C
  python3 $S/summarize_rounds.py runs/qwen3-8b/conc-$C --rule fastest
done
bash $S/run_rounds.sh qwen3-8b --methods arbora-no-scorer --experts 3,7,1,5 --concurrency 4 \
  --warmup-passes 1 --passes 3 --rounds 5 --eval $EVAL --out runs/qwen3-8b/conc-4-experts
bash $S/run_rounds.sh qwen3-8b --methods arbora --experts 3,7 --concurrency 4 \
  --warmup-passes 1 --passes 3 --rounds 5 --eval $EVAL --out runs/qwen3-8b/conc-4-experts
python3 $S/summarize_rounds.py runs/qwen3-8b/conc-4-experts --rule fastest
# Figure 5: gains over DFlash2 from these runs and the one-request runs of Table 6
envs/cpu/bin/python eval/figures/fig_concurrency.py --main runs/qwen3-8b/main --level 4=runs/qwen3-8b/conc-4 --level 8=runs/qwen3-8b/conc-8 \
  --level 16=runs/qwen3-8b/conc-16 --level 32=runs/qwen3-8b/conc-32 --out runs/concurrency_8b.pdf

# Qwen3.8-27B: one measured pass over the evaluation prompt file repeated three times
export CUDA_VISIBLE_DEVICES=0,1
for C in 4 8 16; do
  bash $S/run_rounds.sh qwen3.8-27b --methods "dflash2 ddtree arbora-no-experts" --concurrency $C --eval-repeat 3 \
    --rounds 5 --eval $EVAL --out runs/qwen3.8-27b/conc-$C
  python3 $S/summarize_rounds.py runs/qwen3.8-27b/conc-$C --rule fastest
done
bash $S/run_rounds.sh qwen3.8-27b --methods arbora-no-scorer --experts 3,6 --concurrency 4 --eval-repeat 3 \
  --rounds 5 --eval $EVAL --out runs/qwen3.8-27b/conc-4-experts
bash $S/run_rounds.sh qwen3.8-27b --methods arbora --experts 3,6,7,0 --concurrency 4 --eval-repeat 3 \
  --rounds 5 --eval $EVAL --out runs/qwen3.8-27b/conc-4-experts
python3 $S/summarize_rounds.py runs/qwen3.8-27b/conc-4-experts --rule fastest
```

### Table 16 (Appendix C.6, Per-Step Latency)

One profiler window per method at one request (Qwen3-8B: 200 decode steps; Qwen3.8-27B: 30 decode steps on TP rank 0).

```bash
for m in dflash2 ddtree arbora-no-experts arbora-no-scorer arbora; do
  CUDA_VISIBLE_DEVICES=0 bash $S/profile/profile_step.sh qwen3-8b $m --eval $EVAL --out runs/qwen3-8b/prof-$m
  CUDA_VISIBLE_DEVICES=0,1 bash $S/profile/profile_step.sh qwen3.8-27b $m --eval $EVAL --out runs/qwen3.8-27b/prof-$m
done
# 16 concurrent requests on Qwen3.8-27B (DFlash2 and Arbora, which serves the frozen drafter alone at this load)
for m in dflash2 arbora-no-experts; do
  CUDA_VISIBLE_DEVICES=0,1 bash $S/profile/profile_step.sh qwen3.8-27b $m --levels 16 --eval $EVAL --out runs/qwen3.8-27b/prof16-$m
done
```

`profile/step_table_8b.py` (Qwen3-8B: medians over the steps) and `profile/seg_breakdown_27b.py` (Qwen3.8-27B: means
over the decode steps within 10% of the median step) print the segments of
Table 16 in the order they run: batch preparation, drafter attention, MLP, output head, top-16 candidates,
path scoring and tree, the remaining drafter kernels and gaps, target verification, the work after verification,
and the time the GPU waits for the CPU. `profile/prof_split.py` and `profile/prof_draft_tl.py` list the graphs and
the drafter graph's kernels of a Qwen3-8B trace.

### Table 18 (Appendix D.1, Domains and Public Benchmarks)

Six public sets, up to 512 tokens per request, one request, 3 rounds, fastest round per cell. MT-Bench turn 2 uses
the target's own first-turn answer, so its file differs per target.

```bash
ALL="dflash2 ddtree arbora-no-experts arbora-no-scorer arbora"
# Qwen3-8B: one rotation per set
export CUDA_VISIBLE_DEVICES=0
for SET in humaneval mt_bench_turn1 mt_bench_turn2_qwen3-8b gsm8k math500 mbpp_full; do
  bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --rounds 3 \
    --max-tokens 512 --eval $PUB/$SET.jsonl --out runs/qwen3-8b/public-$SET
  python3 $S/summarize_rounds.py runs/qwen3-8b/public-$SET --rule fastest
done

# Qwen3.8-27B: the six sets in one file (data/public/build_public_sets.sh writes pub6.jsonl), domain = set name;
# per-set numbers with --by-domain
export CUDA_VISIBLE_DEVICES=0,1
bash $S/run_rounds.sh qwen3.8-27b --methods "$ALL" --rounds 3 \
  --max-tokens 512 --warmup-passes 0 --eval $PUB/pub6.jsonl --out runs/qwen3.8-27b/public
python3 $S/summarize_rounds.py runs/qwen3.8-27b/public --rule fastest --by-domain
```

On the public sets, Qwen3.8-27B runs the measured pass directly after the 10 warm-up requests (`--warmup-passes 0`).

### Table 22 (Appendix E.1, An Arbora Expert for a New Domain)

Serving AL with up to 512 tokens and thinking off, Qwen3-8B, the drafter's most probable token per position as one chain.
The three drafters: the general drafter, trained at learning rate 6e-4 (`arbora-anon/arbora-qwen3-8b-drafter-lr6e-4`); the
whole drafter retrained on SWE data; and the general drafter with the SWE expert merged in
(`arbora-anon/arbora-qwen3-8b-swe-expert`). [`../../training/README.md`](../../training/README.md) (section "SWE expert")
trains all three; the SWE-500 file comes from [`../../data/swe/README.md`](../../data/swe/README.md).

```bash
export CUDA_VISIBLE_DEVICES=0
SWE=<swe dir>/swe500.jsonl; O=runs/qwen3-8b/swe; A="--plain-chain --max-tokens 512 --disable-thinking"
DRAFT=<arbora-qwen3-8b-drafter-lr6e-4 dir> bash $S/run_bench.sh qwen3-8b dflash2 $A --eval $SWE --out $O/general
DRAFT=<SWE-retrained drafter dir> bash $S/run_bench.sh qwen3-8b dflash2 $A --eval $SWE --out $O/retrained
DRAFT=<arbora-qwen3-8b-swe-expert dir> bash $S/run_bench.sh qwen3-8b dflash2 $A --eval $SWE --out $O/expert
# code and other columns: the evaluation prompt file with the same settings
DRAFT=<arbora-qwen3-8b-drafter-lr6e-4 dir> bash $S/run_bench.sh qwen3-8b dflash2 $A --eval $EVAL --out $O/general-eval
DRAFT=<SWE-retrained drafter dir> bash $S/run_bench.sh qwen3-8b dflash2 $A --eval $EVAL --out $O/retrained-eval
python3 $S/swe_table.py --general $O/general $O/general-eval --retrained $O/retrained $O/retrained-eval --expert $O/expert
```

Expected: general 4.18, 4.50, 3.92; retrained 6.11, 4.10, 3.63; with the expert 5.66, 4.50, 3.92 (SWE, code, other). The
Arbora expert is switched on only for SWE requests, so the other requests run the unchanged general drafter.
