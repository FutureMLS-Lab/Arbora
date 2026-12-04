# Arbora training and serving: reference

Every command runs from the repository root. The [directory index](../README.md) lists the scripts, and the
[repository README](../../README.md) gives the method, the results and the first commands.

The paper's runs, by target:

| Target | Drafter | Path scorer | Arbora experts |
|---|---|---|---|
| Qwen3-8B | our DFlash2 drafter (sections 1 and 2) | 4,000 steps | 2,000 steps on the DFlash2 drafter |
| Qwen3.8-27B | the released drafter trained for three more epochs with blocks of 16, used as released in `FutureMLS-Lab/Arbora/qwen3.8-27b/drafter` (the scripts here do not repeat this training) | 4,000 steps | 1,000 steps |
| GLM-5.3-Flash | the released drafter, not trained | 1,000 steps | 1,000 steps |
| MiniMax-M3.1-Flash | the released drafter, not trained | 1,000 steps | 1,000 steps |
| Qwen3.6-35B-A3B | the released drafter, not trained | 1,000 steps | 1,000 steps |
| Gemma-4-31B-it | the released drafter, not trained | 1,000 steps | 1,000 steps |

Every path scorer starts from the trained path selector of its drafter. On every target the Arbora experts are trained
with the cross-entropy of the multiple-choice loss, and the drafter and its path selector stay frozen. Every path
scorer and every set of Arbora experts is taken at its last training step.

## Data

The drafter learns from the target's own answers at T = 0, with thinking on. Input: a prompt file, one JSONL row per
prompt,

```json
{"id": "<unique>", "domain": "<code|math|factual_qa|creative_writing|general>", "conversations": [{"role": "user", "content": "<prompt>"}]}
```

and an evaluation prompt file in the same format with a trailing assistant turn holding the target's answer
(`arbora/data/regenerate/gen_self_distill.py` on the evaluation prompts produces it). The training-time evaluation
reports the accept length per domain label; `general` is the paper's chat domain.

Qwen3-8B:

```bash
bash arbora/data/regenerate/generate_sglang.sh <Qwen3-8B dir> prompts.jsonl gen8b   # one server per GPU, T = 0, <= 4,096 new tokens
envs/aurora/bin/python arbora/data/regenerate/merge_shards.py --prompts prompts.jsonl \
  --out gen8b/responses.jsonl gen8b/shard*.jsonl
TARGET=<Qwen3-8B dir> bash arbora/data/qwen3-8b/prepare.sh gen8b/responses.jsonl eval.jsonl prepared   # CPU
```

`prepared/train.jsonl` is `TRAIN_DATA` below. A training sequence is
`apply_chat_template([user], add_generation_prompt=True, enable_thinking=True)` followed by the stored answer, with the
loss on the answer only, cut at 3,072 tokens; rows with fewer than 32 supervised tokens are dropped when the file is
loaded. `prepare.sh` drops evaluation prompts and duplicates, and also prompts that contain a public test question when
`PUBLIC_BUILT` names a directory of public sets (default `arbora/data/public/built`; see
`arbora/data/common/scan_public_overlap.py`).

**The targets served by vLLM during training** (Qwen3.8-27B, MiniMax-M3.1-Flash, GLM-5.3-Flash, Qwen3.6-35B-A3B,
Gemma-4-31B-it, Muse-Glimmer-30B). The training file holds token ids: one row per answer with `id`, `input_ids` (the
prompt rendered with the target's chat template and thinking on, followed by the target's answer) and `loss_mask` (0 on
the prompt, 1 on the answer). `arbora/data/regenerate/gen_traj.sh` generates such rows for GLM-5.3-Flash and
MiniMax-M3.1-Flash (T = 0, at most 4,096 new tokens, the first 60,000 prompts of a fixed shuffled order), and
`arbora/data/common/tokenized_to_parquet.py` writes them as the Parquet training and evaluation files that the loader
reads as tokenized rows (the last 30 rows become `EVAL_DATA`):

```bash
bash arbora/data/regenerate/gen_traj.sh run minimax-m3.1-flash <target dir> prompts.jsonl traj.jsonl
envs/vllm/bin/python arbora/data/common/tokenized_to_parquet.py traj.jsonl train.parquet eval.parquet
TRAIN_DATA=train.parquet EVAL_DATA=eval.parquet DRAFTER=<drafter dir> TARGET_MODEL=<target dir> \
  arbora/run.sh minimax-m3.1-flash path-scorer runs/minimax-m3.1-flash/path-scorer
```

## Launcher

`arbora/scripts/train_8b_aurora.sh <config> <run dir> [key=value ...]` fills the config's placeholders from

```bash
export TARGET_MODEL=<target dir> TRAIN_DATA=<training file> EVAL_DATA=<evaluation file>
export WARMSTART=<directory with model.safetensors to start from>
```

and runs `python -m torchspec.train_entry` on one 8-GPU node. `arbora/run.sh` calls it with the config and the settings
of each target (`arbora/configs/targets/<target>.sh`); extra `key=value` arguments override the config, e.g.
`training.num_train_steps=20` for a short check. A run writes `<run dir>/config.yaml`, `logs/train.log`,
`eval_metrics.jsonl` and `checkpoints/iter_NNNNNNN/` (model, optimizer and RNG state, plus `hf/`, the model in the
SGLang layout, which serving loads and the next step starts from). `--help` lists the other variables.

Every training step uses 60 sequences, each with up to 512 blocks of 16 tokens that start at randomly chosen anchors,
and AdamW with weight decay 0 and gradient clipping at 1.0. On Qwen3-8B, 6 GPUs train and 2 run the target; on the
other targets, 4 and 4, except GLM-5.3-Flash, whose target takes a second node ([section 7](#7-other-targets-the-vllm-engine)). One epoch of 800K Qwen3-8B rows is 13,325 steps. For another training
file, set `num_train_steps`, `lr_total_steps` and `checkpoint_milestone_steps` for the same number of epochs
(`PRETOKENIZE_CACHE=<dir>` in `prepare.sh` writes the kept-row count to `effective_counts.json`). All configs set
`dataset.length_group_size: 1`, which keeps the order of the training file.

## 1. DFlash drafter

```bash
WARMSTART=<z-lab/Qwen3-8B-DFlash-b16 dir> \
  arbora/scripts/train_8b_aurora.sh arbora/configs/qwen3-8b-drafter.yaml runs/drafter
```

Five epochs from the released Qwen3-8B DFlash drafter: learning rate 1e-3 with 0.5% warm-up and a cosine decay to 0,
and a cross-entropy whose position weights decay with gamma 7. The result,
`runs/drafter/checkpoints/iter_0066625/hf`, is the start of the Qwen3-8B DFlash2 drafter.

## 2. DFlash2

Upstream's DFlash2: grouped convolutions in every drafter layer and a path selector (rank 256, 16 candidates), trained
together with the drafter; the selector by its cross-entropy.

```bash
DRAFTER=runs/drafter/checkpoints/iter_0066625/hf arbora/run.sh qwen3-8b dflash2 runs/qwen3-8b/dflash2
```

The DFlash drafter's weights load into the DFlash2 model as they are; the convolutions start as the identity and the
path selector at random. The whole drafter then trains with DFlash2's loss for one epoch of 13,325 steps: learning rate
1e-3, 0.5% warm-up, cosine decay to 0. DFlash2 uses upstream's anchor sampling and loss normalization. The `hf/` export
of the last checkpoint is the `DRAFTER` of sections 3, 4b and 5.

## 3. Path scorer and selector

The path scorer is the drafter's path selector trained for the tree it builds. For each training block, the tree of the
16 tokens verified per step is built as at inference, and the tree loss (scaling constant β = 1) brings every prefix of the
target's path into it; 0.1 times DFlash2's selector cross-entropy is added. The drafter stays frozen and only the three
`candidate_selector` tensors train, starting from the drafter's trained path selector.

```bash
DRAFTER=<DFlash2 drafter dir> arbora/run.sh <target> path-scorer runs/<target>/path-scorer
```

On every target except Qwen3-8B, `DRAFTER` is a drafter in the SGLang layout, whose `config.json` has a
`dflash_config`. The Qwen3.8-27B drafter (`FutureMLS-Lab/Arbora/qwen3.8-27b/drafter`) and the released Gemma-4-31B-it
drafter are in the format of the speculators library; on these two targets `DRAFTER` is the output of

```bash
envs/aurora/bin/python arbora/path_scorer/export_d2_for_sglang.py <drafter dir> <out dir> --target <target dir>
```

Learning rate 1e-4, 2.5% warm-up, cosine decay to 0: 4,000 steps on Qwen3-8B and Qwen3.8-27B (240K responses), 1,000
steps on GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B and Gemma-4-31B-it (one pass over 60K responses). Training with DFlash2's cross-entropy alone instead of the
tree loss: add `training.dflash2_selector_objective=ce`. `eval/selector_tree_accepted` in `eval_metrics.jsonl` is the
mean number of target-path tokens per block that the tree contains.

On every target except Qwen3-8B, the step reads the drafter's own `config.json` as the drafter config. A
released drafter whose config gives 8 positions per block is first copied with a block size of 16
(`arbora/scripts/drafter_block16.py`), since Arbora drafts 16 positions with the same weights, as in the paper's runs.

`arbora/run.sh <target> serving-files` writes the path scorer to `path-scorer.safetensors`
(`arbora/path_scorer/extract_selector.py`) and puts it into the drafter and into the Arbora experts for serving
(`arbora/path_scorer/build_scorer_export.py`).

`arbora/path_scorer/train_qwen3_8b.sh` trains a path scorer on the Qwen3-8B DFlash drafter of [section 1](#1-dflash-drafter),
which has no path selector, so the scorer starts from random weights (18,400 steps, weight decay 0.01). It is not the
trainer of the path scorer above. It runs the target and the drafter itself, without a target server, on the target's
answers at every anchor, and trains the tree loss and DFlash2's cross-entropy side by side on the same data
(`RUNS="tree ce"`):

```bash
DRAFT=<drafter hf dir> CORPUS=prepared/train.jsonl EVAL=eval.jsonl TARGET=<Qwen3-8B dir> \
  arbora/path_scorer/train_qwen3_8b.sh runs/path-scorer-standalone
```

## 4. Arbora experts

Eight Arbora experts per drafter layer, each an MLP with 1/8 of the hidden size of the frozen MLP: 1,536 on Qwen3-8B,
GLM-5.3-Flash and MiniMax-M3.1-Flash, 2,176 on Qwen3.8-27B, 768 on Qwen3.6-35B-A3B and 2,688 on Gemma-4-31B-it
(`EXPERT_WIDTH` in each target's preset). Draft e adds expert e to the output of the frozen MLP in
every layer. For each training block, every expert drafts the block without gradients, and only the expert with the
most accepted tokens trains on it, with a cross-entropy on the target's tokens whose position weights decay with gamma 7
(ties: the lower weighted cross-entropy). Objective `wta_experts`. The gate and up projections start from
N(0, 0.02²) and the down projection from N(0, 0.001²).

- The training-time evaluation scores each block with its best expert. Serving merges the paths of all drafts: a path that
  several drafts list is kept once with its scores added, and the highest-scoring paths form the tree.
- Config and checkpoint keys keep historical names: `specialist_*`, `num_specialists`, `token_moe*`, `shared_expert` (the
  drafter's frozen MLP), `token_router`, `dflash_router_*`. The router tensors are frozen and never choose an expert.

The same experts can also be trained on a Qwen3-8B DFlash drafter, without convolutions or path selector:

```bash
D=runs/drafter/checkpoints/iter_0066625/hf
arbora/scripts/build_8b_expert_init.sh experts $D inputs/experts-init         # CPU
WARMSTART=inputs/experts-init \
  arbora/scripts/train_8b_aurora.sh arbora/configs/qwen3-8b-arbora-experts.yaml runs/experts
```

## 4b. Arbora experts on a DFlash2 drafter

The Arbora experts of the paper, on every target. They sit inside each DFlash2 layer, next to the frozen MLP. Each
expert's draft of a training block follows the path selector's chain, and the expert whose chain matches the target
longest trains. The path selector stays frozen.

```bash
DRAFTER=<DFlash2 drafter dir> arbora/run.sh <target> experts runs/<target>/experts
PATH_SCORER_RUN=runs/<target>/path-scorer EXPERTS_RUN=runs/<target>/experts \
  DRAFTER=<DFlash2 drafter dir> arbora/run.sh <target> serving-files runs/<target>/serve
```

`DRAFTER` is the same directory as in [section 3](#3-path-scorer-and-selector): on Qwen3.8-27B and Gemma-4-31B-it, the
output of `arbora/path_scorer/export_d2_for_sglang.py`.

The step writes the initial weights with `arbora/scripts/build_dflash2_expert_init.py --width <width> --block-size 16`,
which also sets the block size of the drafter config to 16. Schedules:

- Qwen3-8B: learning rate 1e-3 after 30 warm-up steps, constant until step 1,600, then a cosine decay planned to reach
  zero at step 2,400; the run stops at step 2,000, after 120K sequences.
- Qwen3.8-27B, GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B and Gemma-4-31B-it: learning rate 6e-4 after 11 warm-up steps, constant until step 800,
  then a cosine decay planned to reach zero at step 1,200; the run stops at step 1,000, after 60K sequences.

`serving-files` writes `drafter-path-scorer/` (the drafter with the path scorer, row `arbora-no-experts`) and
`experts-path-scorer/` (the Arbora experts with the path scorer, row `arbora`), in the layout of the
`d2-arbora-experts` serving stack (`architectures: DFlash2ExDDraftModel`). On every target except Qwen3-8B, the
target's hidden states come from the vLLM engine ([section 7](#7-other-targets-the-vllm-engine)).

## 5. Online learning

`arbora/online/online_trainer.py` trains while requests arrive: in `--mode arbora`, one new Arbora expert
(multiple-choice loss) and the path scorer (tree loss), with the drafter and the existing experts frozen; in
`--mode dflash2`, the whole drafter and its path selector. The input stream is JSONL, one completed request per line with
`i`, `prompt_ids` and `output_ids` (or `ref_ids`, the target's answer as token ids); held-out sets (`--test`,
`--other`) have `prompt_ids`, `output_ids` and optionally `domain`.

Live training on Qwen3-8B: `arbora/online/run_live.sh` starts the trainer on two GPUs, one server on a third
(`serve.sh` with `ONLINE=1`, stacks `d2-chain-online` and `d2-arbora-experts-online`) and the stream driver, which sends
the stream one request at a time. Every 120 s the trainer writes new weights and the server loads them in place, without
a restart (selector, the whole DFlash2 drafter, or the Arbora experts with their INT4 copies).

```bash
S=runs/qwen3-8b/serve
envs/aurora/bin/python arbora/path_scorer/extract_selector.py $DRAFTER $S/selector.safetensors
GPU=0 TRAIN_GPUS=1,2 MODE=arbora OUT=runs/online/arbora STREAM=<stream.jsonl> TARGET=<Qwen3-8B dir> \
  SELECTOR=$S/selector.safetensors EXPERTS=$S/experts-path-scorer PATH_SCORER=$S/path-scorer.safetensors \
  TRAIN_ARGS="--lr-draft 1e-3 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0" arbora/online/run_live.sh
```

The settings of the paper's runs:

| Run | `MODE` | `TRAIN_ARGS` |
|---|---|---|
| the path scorer alone | `arbora` | `--new-experts 0 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0` |
| the new Arbora expert alone | `arbora` | `--train-scorer 0 --lr-draft 1e-3 --seqs 4 --max-uses 3 --score 0` |
| the new Arbora expert and the path scorer | `arbora` | `--lr-draft 1e-3 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0` |
| DFlash2, the whole drafter and its path selector | `dflash2` (`DRAFTER=<drafter hf dir>` instead of `EXPERTS` and `PATH_SCORER`) | `--lr-draft 1e-5 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0`, and the same with `--lr-draft 3e-5` and `--lr-draft 1e-4` |

With the new expert, the server serves nine drafts. `--train-drafter 1` in `--mode arbora` also trains the drafter with
its DFlash loss, and its tensors are reloaded in place too (`shared.safetensors`). `--new-experts 0` trains only the path
scorer. `EXPERT_IDS` and `FIRST_DRAFT_SHARED=1` of `serve.sh` serve a subset of the drafts.

The learning rates are chosen by replaying the stream without a server, `CHUNK` requests at a time, on one GPU per run:

```bash
GPUS=0 MODE=arbora OUT=runs/online-sim/arbora STREAM=<stream.jsonl> TARGET=<Qwen3-8B dir> \
  SELECTOR=$S/selector.safetensors EXPERTS=$S/experts-path-scorer PATH_SCORER=$S/path-scorer.safetensors \
  LIMIT=2000 CHUNK=400 EXTRA="--seqs 4 --max-uses 3 --score-every 4 --lr-draft 1e-3 --lr-sel 1e-4" \
  arbora/online/run_sim.sh
envs/aurora/bin/python arbora/online/sim_curves.py runs/online-sim/* --window 1000
```

The stream and the held-out software-engineering turns are built by `arbora/data/swe/build_swe_train_prompts.py`,
`arbora/data/swe/generate_swe_answers.sh`, `arbora/data/swe/build_swe500.py` and `arbora/data/online/build_stream.py`
(its default seed gives the paper's order). `arbora/online/online_eval.py --port <port> --out <stem>
<set>.jsonl:<max new tokens> ...` measures the AL and throughput of the served weights on held-out sets.

## 6. Serving

The serving stacks are pinned SGLang versions with our patches (`arbora/serving/patches/`), built by
`arbora/serving/build_serving.py` under `${ARBORA_BUILD:-build}/serving/<stack>`; `arbora/setup.sh` builds the default
ones, and `build_serving.py --list` shows all:

| Stacks | Upstream SGLang | Serve |
|---|---|---|
| `train-target` | 0.5.12.post1 | the target server of the Qwen3-8B trainer |
| `d2-chain`, `d2-tree`, `d2-arbora-experts` | main `f5866545` | Qwen3-8B, Qwen3.8-27B and Qwen3.6-35B-A3B: the target alone and DFlash2 (`d2-chain`, also on Muse-Glimmer-30B); Arbora w/o experts; Arbora and Arbora w/o path scorer |
| `d2-chain-samp`, `d2-tree-samp`, `d2-arbora-experts-samp` | main `f5866545` | the same at T = 1 |
| `d2-arbora-experts-nsweep` | main `f5866545` | more than 16 tokens verified per step |
| `d2-chain-online`, `d2-arbora-experts-online` | main `f5866545` | online learning, with the in-place reload |
| `d2-tree-swa`, `d2-gemma`, `d2-gemma-tree` | main `f5866545` | Muse-Glimmer-30B and Gemma-4-31B-it |
| `d2-gemma-experts` | main `f5866545` | Gemma-4-31B-it: Arbora |
| `minimax`, `minimax-samp`, `glm`, `glm-samp` | main `03aba9e` | MiniMax-M3.1-Flash and GLM-5.3-Flash, at T = 0 and T = 1 |
| `qwen3-8b`, `ngram` | 0.5.12.post1, main `03aba9e` | the target-only server of the data scripts; n-gram lookup on SGLang without patches |

`arbora/serving/serve.sh TARGET ROW` starts one server with the paper's settings (16 tokens verified per step;
`--help`):

| Row | `DRAFT` | What runs |
|---|---|---|
| `target` | (none) | the target alone |
| `dflash2` | a DFlash2 drafter: released, or the `hf/` export of section 2 | the drafter and its path selector, one path |
| `arbora-no-experts` | `drafter-path-scorer` of `run.sh ... serving-files` | the path scorer's tree on the frozen drafter |
| `arbora` | `experts-path-scorer` of `run.sh ... serving-files` | every Arbora expert drafts, one tree scored by the path scorer |

`arbora/serving/check_al.py` sends a prompt file to that server one request at a time, at T = 0, and prints the AL and
tok/s of every pass; `--out` writes the output ids.

The paper's measurements use the scripts of the same directory: `methods.sh` holds the server settings of every target
and row (including `arbora-no-scorer`, Arbora w/o path scorer, GLM-5.3-Flash, and Arbora on Qwen3.6-35B-A3B and
Gemma-4-31B-it), `launch_server.sh` starts one,
`run_bench.sh` runs passes over a prompt file at one or more numbers of concurrent requests, `run_rounds.sh` alternates
the rows over rounds, and `summarize_rounds.py` tabulates the rounds. They read the serving files under `ARBORA_MODELS`
by the local names at the top of `methods.sh`. Every row of a comparison runs on the same GPUs, every run starts a new
server and sends ten warm-up requests that are not timed, and the AL is the number of output tokens divided by the
number of verification steps. Two rules give the paper's numbers:

- Public benchmarks (up to 512 generated tokens): the rows alternate over three rounds, in a different order every
  round. At T = 0, every cell reports its fastest round, with the AL of that round (`summarize_rounds.py --rule
  fastest`). At T = 1, round k uses random seed k, and every cell reports the throughput of its fastest round and the
  mean AL of the three rounds (`--rule fastest-al-mean`).
- fixed-500 (up to 128 generated tokens): at T = 0, two rounds of two passes per row; the throughput is the mean of the
  three fastest of the four passes, and the AL is the mean of the four (`--rule passes3`). At T = 1, four rounds of one
  pass, round k with seed k; the throughput is the mean of the three fastest rounds, and the AL is the mean of the four
  (`--rule sampling`).

Measurements with concurrent requests and over the number of tokens verified per step report every cell's fastest
round (`--rule fastest`). As the paper explains, on a shared cluster other users' jobs can slow a run down but never
speed it up, so the fastest rounds are the least disturbed; every method is measured with the same rules, and the rows
of a comparison alternate within each round. `run_bench.sh` runs one uncounted warm-up pass by default on Qwen3-8B and
Qwen3.8-27B rows with a drafter (`--warmup-passes` sets another number; the public-benchmark runs use 0).
`arbora/serving/profile/profile_step.sh <qwen3-8b|qwen3.8-27b> <row>` measures the time per step.

`arbora/measure/` holds the drivers of the paper's measurements (public benchmarks, fixed-500, tokens verified per
step, high load, online learning), which call `run_rounds.sh`, `run_bench.sh` and the online tools with the paper's
rounds, and the collectors that compute the reported values from their output; its
[`README.md`](../measure/README.md) lists every script. The commands for each result of the paper are in
[`docs/reproducing.md`](../../docs/reproducing.md).

## 7. Other targets: the vLLM engine

Every target except Qwen3-8B trains with upstream's vLLM engine (`inference.inference_engine_type=vllm`, vLLM nightly
`b8c04dd3b`, environment `vllm`). It captures the target layers named by the drafter's `target_layer_ids` (shifted by
one, vLLM's slot k being the input of layer k) and the last layer, and streams them to the trainer through Mooncake.
`arbora/configs/targets/<target>.sh` holds what each target needs (`qwen3.8-27b`, `minimax-m3.1-flash`,
`glm-5.3-flash`, `qwen3.6-35b-a3b`, `gemma-4-31b-it`, `muse-glimmer-30b`), with the reason next to each setting:

- engine size and the request limit that keeps vLLM from preempting long requests (a preempted request loses its
  hidden-state slots): MiniMax-M3.1-Flash one TP4 engine with 8 requests, GLM-5.3-Flash one TP8 engine with 8, the other
  targets 2 engines of TP2 with 3 or 4 requests each;
- rows cut one token below `max_model_len` (a prompt of exactly `max_model_len` tokens is rejected);
- the Mooncake segment per engine (192 GB for MiniMax-M3.1-Flash and GLM-5.3-Flash, 128 GB for the others);
- MiniMax-M3.1-Flash's vLLM flags (Marlin MoE kernels, fp8 KV and indexer cache, eager mode, hybrid KV manager off);
- the target's weight names (`model.embedding_key`, `model.norm_key`, `model.lm_head_key`).

`run.sh` also sets `SGLANG_TARGET=none` (no SGLang tree on `PYTHONPATH`: its triton stub breaks vLLM's kernels),
`VLLM_USE_V2_MODEL_RUNNER=0` (the V2 runner does not support hidden-state extraction) and an empty
`PYTORCH_CUDA_ALLOC_CONF` (the Mooncake connector refuses expandable segments).

The Arbora experts train with the cross-entropy on the data token, the target's own answer, on every target.
`training.dflash_target_kl=true` with `inference.store_last_hidden_states=true` replaces it by the KL from the target's
distribution (its last hidden state through its own final norm and output head); no preset uses it.

The Gemma-4-31B-it drafter is the released drafter converted from the speculators format by
`arbora/path_scorer/export_d2_for_sglang.py`.

GLM-5.3-Flash trains on two nodes: its FP8 target fills one 8-GPU node (one TP8 vLLM engine), six GPUs of the other node
train, and the hidden states travel between the nodes through Mooncake. The header of
`arbora/configs/targets/glm-5.3-flash.sh` gives the commands that start one Ray cluster over the two nodes. `run.sh`
then runs on the training node with `TRAIN_NODE_IP` (the training node), `TARGET_NODE_IP` (the target node) and
`RAY_ADDRESS` (the Ray cluster, `TRAIN_NODE_IP:<port>`); the target model, the checkout and the environments sit at the
same paths on both nodes.

## Notes

- With the new expert of section 5, the server holds nine experts, 144 draft rows, above the 128 rows of the fused
  expert kernel; it then runs the experts through the Marlin kernels.
- `qwen3-8b-drafter.yaml` and the DFlash expert configs use FlashAttention 4 (`attention_backend: fa4`, H100); on other
  GPUs set `"attention_backend": "flex_attention"` in the drafter config json. The DFlash2 configs use `flex_attention`.
