# Training

Drafters, path scorers and Arbora experts of the paper. Qwen3-8B models are trained with Aurora/TorchSpec
(`aurora/`); Qwen3.8-27B models and the Arbora experts of GLM-5.3-Flash and MiniMax-M3.1-Flash with speculators
(`speculators/patches/`). Path-scorer training is in [`path_scorer/`](path_scorer/README.md), online learning in
[`online/`](online/README.md). Data preparation is described in [`../data/README.md`](../data/README.md). All runs use
H100 80GB GPUs; GLM-5.3-Flash needs two 8-GPU nodes, the other runs one.

Arbora is the path scorer plus the Arbora experts. No router chooses an expert: each draft pass is the frozen drafter with
one Arbora expert in every layer, which adds its residual to the output of the drafter's frozen MLP, and in training each
block updates only the expert that the multiple-choice loss picks. Checkpoint and config keys keep their historical names,
and the docs do not rename them: `specialist_*`, `num_specialists`, `token_moe*`, `shared_expert` (the frozen MLP), `exd`
(`DFlash2ExDDraftModel`, `dflash2_exd`), `token_router`, `router_*`, `dflash_router_*`. The router tensors in a checkpoint
are frozen and never choose an expert, but the trainers keep a load-balance term on them with weight 0.01, as in the
paper's runs: `dflash_router_balance_weight: 0.01` in the Qwen3-8B configs `configs/qwen3-8b-arbora-experts*.yaml` (the 8
experts and their decay stage, the 4-expert runs and the random-expert control; the SWE expert's config sets 0, and the
drafter and wide-MLP configs have no router), and `--balance-weight 0.01` in `train_speculators.sh` (modes `experts` and
`experts-decay`, every target). In the same way `wta` in the `wta_experts` objective, the `D2_WTA*` switches and the
`wta_*` metrics is a historical name of the multiple-choice loss.

| Path | Content |
|---|---|
| `aurora/` | the Aurora/TorchSpec training source for Qwen3-8B ([README](aurora/README.md)) |
| `speculators/patches/` | patches against vllm-project/speculators `0a1b3e0a` |
| `configs/qwen3-8b-*.yaml` | Qwen3-8B training configs; `@NAME@` placeholders are filled by the launcher |
| `configs/draft_models/` | Qwen3-8B drafter architectures (drafter, Arbora experts, SWE expert, wide MLP) |
| `scripts/train_8b_aurora.sh` | Qwen3-8B launcher (6 training GPUs + 2 GPUs running the target in SGLang) |
| `scripts/train_speculators.sh` | speculators launcher for every other target (`speculators_targets.sh` holds the settings per target) |
| `scripts/run_verifier.sh`, `check_verifier.py` | the vLLM server that exports the target's hidden states, and its GPU check |
| `scripts/prepare_experts_inputs.sh`, `make_verifier_view.py` | inputs of the Arbora experts on a released drafter |
| `scripts/build_speculators.sh` | speculators checkouts at the pinned commit + one patch each |
| `scripts/build_8b_expert_init.sh` | Qwen3-8B Arbora expert initial weights (calls the scripts below) |
| `scripts/build_8b_random_expert_init.py`, `slice_8b_experts.py`, `add_8b_experts.py`, `widen_8b_experts.py` | steps of that init |
| `scripts/build_8b_wide_mlp_init.py`, `build_8b_scratch_init.py` | initial weights of the wide MLP and of the from-scratch drafter |
| `scripts/import_zlab_dflash2.py` | released DFlash2 drafter -> speculators checkpoint layout |
| `scripts/build_expert_init.py` | Arbora expert initial weights of a drafter in the speculators layout |
| `scripts/expert_wins.py` | share of blocks each Arbora expert wins, from the training logs (Table 4, Appendix A.3, Training Details) |
| `scripts/swe/` | multi-turn template for the SWE runs and the merge of the SWE expert |

## Setup

Python environments (`envs/aurora`, `envs/speculators`, `envs/vllm`, `envs/vllm-nightly`) come from the repository's
`setup.sh`; the scripts find them under `${ARBORA_ENVS:-<repo>/envs}` and accept `PYTHON_AURORA`, `PYTHON_SPECULATORS`,
`PYTHON_VLLM` and `PYTHON_VLLM_NIGHTLY`. Build outputs go to `${ARBORA_BUILD:-<repo>/build}`.

```bash
training/scripts/build_speculators.sh all                        # both checkouts below
training/scripts/build_speculators.sh drafter-and-path-scorer    # build/training/speculators/drafter-and-path-scorer
training/scripts/build_speculators.sh arbora-experts             # build/training/speculators/arbora-experts
envs/aurora/bin/python serving/build_serving.py train-target     # build/serving/train-target, target server of Qwen3-8B training
```

`setup.sh` already runs these: `build_speculators.sh all` with the `speculators` environment and the `train-target` build
with the `aurora` environment. `build_serving.py` rebuilds a stack in place; `build_speculators.sh <name>` refuses an
existing checkout (`all` skips it), so remove the directory to rebuild it.

Models: `Qwen/Qwen3-8B`, `Qwen/Qwen3.8-27B`, `zai-org/GLM-5.3-Flash`, `MiniMaxAI/MiniMax-M3.1-Flash`, and the released
drafters `z-lab/Qwen3-8B-DFlash-b16`, `z-lab/Qwen3.8-27B-DFlash2`, `incoai/GLM-5.3-Flash-DFlash2`,
`incoai/MiniMax-M3.1-Flash-DFlash2`, each downloaded to a local directory. Our trained weights are on Hugging Face
under `arbora-anon/<name>`; every script also takes local directories.
The runs below produce `arbora-anon/arbora-qwen3-8b-drafter`, `arbora-anon/arbora-qwen3-8b-experts`,
`arbora-anon/arbora-qwen3-8b-swe-expert`, `arbora-anon/arbora-qwen3.8-27b-drafter`, `arbora-anon/arbora-qwen3.8-27b-experts` and
`arbora-anon/arbora-minimax-m3.1-flash-experts`; the path scorers (`arbora-anon/arbora-qwen3-8b-path-scorer`,
`arbora-anon/arbora-qwen3-8b-selector-ce`, `arbora-anon/arbora-qwen3.8-27b-path-scorer`,
`arbora-anon/arbora-minimax-m3.1-flash-path-scorer` and those of the three more targets of Appendix D.2) come from
[`path_scorer/`](path_scorer/README.md). No weights derived
from the GLM-5.3-Flash drafter are released (its license is CC BY-NC-ND 4.0): download the released drafter and train the
path scorer and the Arbora experts with the scripts here. Training data are built from a user-supplied prompt file
([`../data/README.md`](../data/README.md)).

## Qwen3-8B (Aurora)

The Qwen3-8B drafter and Arbora experts are trained with the source in [`aurora/`](aurora/README.md): TorchSpec
(https://github.com/lightseekorg/TorchSpec; our version derives from commit `15edde97db85e1621b0f9dff209524cfae8f6f61`)
as used by the Aurora framework, with our changes for DFlash drafters, Arbora experts and multiple-choice training. The
target server the trainer reads hidden states from is the `train-target` stack.

Common environment of `train_8b_aurora.sh <config> <run dir>`:

```bash
export TARGET_MODEL=<Qwen3-8B dir>
export TRAIN_DATA=<data>/prepared/qwen3-8b/train.jsonl     # data/README.md, section 3
export EVAL_DATA=<evaluation prompt file with Qwen3-8B answers>   # training-time monitor only
```

`EVAL_DATA` is the evaluation prompt file with the target's answers as the assistant turns (`data/README.md`, "Evaluation
prompt file").

The run writes `<run dir>/config.yaml` (resolved config), `logs/train.log`, `eval_metrics.jsonl` and
`checkpoints/iter_NNNNNNN/` (model, optimizer, RNG and data position, plus `hf/`, the exported drafter used for
serving and as a warm start). The tokenized data are cached in `<run dir>/cache` (`CACHE_DIR`).

### Drafter

```bash
WARMSTART=<z-lab Qwen3-8B-DFlash-b16 dir> \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter.yaml runs/qwen3-8b-drafter
```

5 epochs (66,625 steps, 60 sequences per step, up to 512 anchor blocks of 16 tokens per sequence, sequences up to
3,072 tokens), LR 1e-3 with 0.5% warm-up and cosine to 0. Result (`arbora-anon/arbora-qwen3-8b-drafter`): `runs/qwen3-8b-drafter/checkpoints/iter_0066625/hf`.
About 630 GPU-hours.

The step counts of the Qwen3-8B drafter configs (13,325 steps per epoch, 66,625 for 5 epochs) and their per-epoch
checkpoints (`checkpoint_milestone_steps`) are sized to the paper's training file of 800K responses. With another training
file, set `training.num_train_steps`, `training.lr_total_steps` and `training.checkpoint_milestone_steps` for the same
number of epochs (steps per epoch: `steps_per_data_epoch` in `effective_counts.json`, `data/README.md`, section 3).

### Arbora experts

```bash
training/scripts/build_8b_expert_init.sh experts runs/qwen3-8b-drafter/checkpoints/iter_0066625/hf inputs/qwen3-8b-experts-init

# constant-LR stage; stop it after checkpoints/iter_0010000 is written
WARMSTART=inputs/qwen3-8b-experts-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-arbora-experts.yaml runs/qwen3-8b-experts

# decay stage from step 10,000
RESUME_FROM=runs/qwen3-8b-experts/checkpoints/iter_0010000 \
WARMSTART=runs/qwen3-8b-experts/checkpoints/iter_0010000/hf \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-arbora-experts-decay.yaml runs/qwen3-8b-experts-decay
```

- Initial weights: the trained drafter unchanged (its MLP stays frozen) plus 8 random expert MLPs of width 1,536 (one eighth
  of the drafter MLP) per layer: 4 random full-width experts (seed 1) cut to their first 1,536 hidden units, plus 4 new
  eighth-width experts (seed 2).
- Training: only the Arbora experts train. For each block, each of the 8 draft passes (the frozen drafter with one Arbora
  expert in every layer) drafts without gradient, and each position's most probable token is compared with the target;
  the block trains only the Arbora expert whose pass has the longest correct prefix, ties broken by the lower
  decay-weighted cross-entropy (objective `wta_experts`). LR 1e-3, 200 warm-up steps, then constant;
  checkpoints every 2,000 steps (all kept, about 50 GB each). The paper stops after step 10,000, then decays the LR to 0
  over 2,000 steps (cosine, no warm-up) from that checkpoint, keeping model, optimizer, RNG and data position. Result used
  in the paper (`arbora-anon/arbora-qwen3-8b-experts`): `runs/qwen3-8b-experts-decay/checkpoints/iter_0011000/hf`.
- About 255 GPU-hours to step 11,000.

### SWE expert (Table 22, Appendix E.1, An Arbora Expert for a New Domain)

The general drafter of this table is trained like the drafter above at LR 6e-4. The SWE runs need the training file of
[`../data/swe/README.md`](../data/swe/README.md) and a training tree with the multi-turn template:

```bash
envs/aurora/bin/python training/scripts/swe/add_multiturn_template.py --out build/training/aurora-swe

# general drafter at LR 6e-4 (row 1)
WARMSTART=<z-lab Qwen3-8B-DFlash-b16 dir> \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-lr6e4.yaml runs/qwen3-8b-drafter-lr6e4
D6=runs/qwen3-8b-drafter-lr6e4/checkpoints/iter_0066625/hf

# whole drafter retrained on SWE data (row 2): iter_0002760/hf
AURORA_SRC=build/training/aurora-swe TRAIN_DATA=<swe dir>/train.jsonl WARMSTART=$D6 \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-swe-retrain.yaml runs/qwen3-8b-swe-retrain

# one quarter-width SWE expert per layer on the frozen drafter (row 3)
training/scripts/build_8b_expert_init.sh swe $D6 inputs/qwen3-8b-swe-expert-init
AURORA_SRC=build/training/aurora-swe TRAIN_DATA=<swe dir>/train.jsonl WARMSTART=inputs/qwen3-8b-swe-expert-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-swe-expert.yaml runs/qwen3-8b-swe-expert
envs/aurora/bin/python training/scripts/swe/merge_swe_expert.py \
  runs/qwen3-8b-swe-expert/checkpoints/iter_0002760/hf $D6 runs/qwen3-8b-swe-expert-merged
```

The SWE runs train 2 epochs (2,760 steps) with 99 warm-up steps and cosine to 0 at LR 6e-4, on SWE rows only, with
the loss on the last assistant turn. The merged drafter (MLP width 15,360; `arbora-anon/arbora-qwen3-8b-swe-expert`) serves SWE requests; the other requests
run the unchanged LR-6e-4 drafter, so the code and other columns of row 3 equal row 1.

### Other rows of Table 11 (Appendix C.3, Arbora Experts)

These runs give the other checkpoints of the table; `eval/offline/README.md` measures them. `$D` is the drafter above.

```bash
D=runs/qwen3-8b-drafter/checkpoints/iter_0066625/hf

# 4 Arbora experts, width 1/8 and width 1/4: 1 target GPU + 3 training GPUs
training/scripts/build_8b_expert_init.sh e4-eighth $D inputs/qwen3-8b-experts-e4-eighth-init
GPUS=0,1,2,3 WARMSTART=inputs/qwen3-8b-experts-e4-eighth-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-arbora-experts-e4-eighth.yaml runs/qwen3-8b-experts-e4-eighth
training/scripts/build_8b_expert_init.sh e4-quarter $D inputs/qwen3-8b-experts-e4-quarter-init
GPUS=0,1,2,3 WARMSTART=inputs/qwen3-8b-experts-e4-quarter-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-arbora-experts-e4-quarter.yaml runs/qwen3-8b-experts-e4-quarter

# one MLP of width 12,288: constant-LR stage, stop it after checkpoints/iter_0006000 is written, then the decay stage
envs/aurora/bin/python training/scripts/build_8b_wide_mlp_init.py --src $D --dst inputs/qwen3-8b-wide-mlp-init --width 12288
WARMSTART=inputs/qwen3-8b-wide-mlp-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-wide-mlp.yaml runs/qwen3-8b-wide-mlp
RESUME_FROM=runs/qwen3-8b-wide-mlp/checkpoints/iter_0006000 \
WARMSTART=runs/qwen3-8b-wide-mlp/checkpoints/iter_0006000/hf \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-wide-mlp-decay.yaml runs/qwen3-8b-wide-mlp-decay

# five separately trained drafters: the drafter above, the LR-6e-4 drafter of the SWE section, and these three
envs/aurora/bin/python training/scripts/build_8b_scratch_init.py --ref <z-lab Qwen3-8B-DFlash-b16 dir> --out inputs/qwen3-8b-scratch-init
WARMSTART=inputs/qwen3-8b-scratch-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-scratch.yaml runs/qwen3-8b-drafter-scratch
TRAIN_DATA=<gen8b/responses.jsonl without the rows whose prompt is an evaluation prompt> \
WARMSTART=<z-lab Qwen3-8B-DFlash-b16 dir> \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-lr1e4.yaml runs/qwen3-8b-drafter-lr1e4
WARMSTART=$D training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-cont.yaml runs/qwen3-8b-drafter-cont

# 8 Arbora experts, each block training a randomly chosen expert: the initial weights of the 8 experts above, 2,000 steps
WARMSTART=inputs/qwen3-8b-experts-init \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-arbora-experts-random.yaml runs/qwen3-8b-experts-random

# the drafter trained 10,662 more steps: 6,662 steps, then 4,000 more
WARMSTART=$D \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-more-stage1.yaml runs/qwen3-8b-drafter-more1
WARMSTART=runs/qwen3-8b-drafter-more1/checkpoints/iter_0006662/hf \
  training/scripts/train_8b_aurora.sh training/configs/qwen3-8b-drafter-more-stage2.yaml runs/qwen3-8b-drafter-more2

# a second random seed of the 8 Arbora experts, to step 2,000
WARMSTART=inputs/qwen3-8b-experts-init training/scripts/train_8b_aurora.sh \
  training/configs/qwen3-8b-arbora-experts.yaml runs/qwen3-8b-experts-seed43 training.seed=43 training.num_train_steps=2000
```

- 4 Arbora experts: the recipe of the 8 Arbora experts above, stopped at its one checkpoint, step 2,000
  (`checkpoints/iter_0002000/hf`). 1 target GPU and 3 training GPUs at 20 accumulation steps keep the 60 sequences per step. The
  first 1,536 hidden units of each expert are random (seed 1); the quarter-width experts add new draws for the other 1,536
  (seed 3).
- One MLP of width 12,288 per layer on the frozen drafter (config key `extra_mlp_intermediate_size`, as many parameters as the
  8 experts): only that MLP trains, with the decay-weighted CE; it adds its output to the frozen MLP's on the same input. LR 1e-3
  after 200 warm-up steps, then constant, until the stopping rule of `eval/offline/README.md` ends the run after step 6,000; then
  2,000 steps of cosine decay to 0 (`runs/qwen3-8b-wide-mlp-decay/checkpoints/iter_0008000/hf`;
  `eval/offline/merge_extra_mlp.py` makes it a plain drafter).
- From scratch: every Linear weight N(0, 0.02), every RMSNorm weight 1, warm-up ratio 0.04, otherwise the drafter's config
  (`checkpoints/iter_0066625/hf`).
- LR 1e-4: reads the response file of `data/README.md`, section 2, with only the rows whose prompt is an evaluation prompt
  removed (exact match of the user turn) and none of the other cleaning of section 3, as the paper's run did (its file had
  799,500 rows; section 3's cleaning, which the training file of the other drafters went through, removes 104 more: 34
  overlapping the public sets and 70 duplicate prompts), with the chat template `qwen`; the 5-epoch cosine schedule, of
  which the table uses the epoch-2 checkpoint (`checkpoints/iter_0026650/hf`).
- One more epoch: the drafter above trained 13,325 more steps, LR 1e-3 with 0.5% warm-up and cosine to 0 within the epoch
  (`checkpoints/iter_0013325/hf`).
- Random expert (row "8, width 1/8, random", and the checkpoint behind the Random column of Table 3, whose analysis is not
  included): the recipe of the 8 Arbora experts with one change, each block trains one expert drawn uniformly at random
  (objective `wta_experts_random`) instead of the expert with the longest correct prefix; the one checkpoint, step 2,000
  (`checkpoints/iter_0002000/hf`), is compared with step 2,000 of the 8 experts.
- Drafter, 10,662 more steps: the drafter above trains all its parameters 6,662 steps at LR 1e-3 (333 warm-up steps,
  cosine to 0) with the loss only on the positions that decide the accepted length (objective `ref_prefix`: the block's
  correct prefix and its first wrong position), then 4,000 steps at LR 3e-4 (100 warm-up steps, cosine to 0) with the
  decay-weighted CE (`runs/qwen3-8b-drafter-more2/checkpoints/iter_0004000/hf`).
- Second seed (in the text of Appendix C.3, not a row of the table): the 8 Arbora experts with seed 43 instead of 42 (same
  initial weights), compared at step 2,000.

## speculators: common setup

`train_speculators.sh <target> <mode> <out dir>` takes the target's settings from `scripts/speculators_targets.sh`; every
value can be overridden from the environment:

| | `qwen3.8-27b` | `glm-5.3-flash` | `minimax-m3.1-flash` |
|---|---|---|---|
| `TARGET_LAYERS` (hidden-state slots of the drafter) | 5, 19, 33, 47, 61 | 6, 15, 25, 34, 43 (+ 45, the last layer) | 6, 17, 27, 38, 48, 59 (+ 60) |
| `EXPERT_WIDTH` | 2,176 | 1,536 | 1,536 |
| `TRAIN_GPUS` (one rank each) | 3-7 | 0-3 | 4-7 |
| hidden-state server | vLLM 0.25.1, GPUs 0-2 (data parallel 3) | vLLM nightly, all 8 GPUs of a second node (tensor parallel 8) | vLLM nightly, GPUs 0-3 (tensor parallel 4) |
| exchange directory `HS_DIR` | `/dev/shm/hidden_states` | shared storage (`VERIFIER_HOST` set) | `/dev/shm/hidden_states` |
| `NUM_WORKERS` per rank | 8 | 4 | 4 |
| `EXPERTS_STEPS`, `DECAY_MAX_STEPS` | 16,000, 2,000 | 4,000, 1,000 | 4,000, 1,000 |

Blocks of 16 tokens, up to 512 anchors per sequence, loss decay gamma 7, sequences up to 8,192 tokens, AdamW without weight
decay, seed 42, server context 12,288. A part of the training data is held out for validation: 10% for the drafter run
(speculators default), 0.1% for the Arbora expert runs.

## Qwen3.8-27B (speculators)

```bash
export TARGET=<Qwen3.8-27B dir>
export PREP=<prepared dataset dir>     # data/README.md, section 4 (DATA=<traj.jsonl> builds it if missing)
```

### Drafter

```bash
envs/speculators/bin/python training/scripts/import_zlab_dflash2.py <z-lab Qwen3.8-27B-DFlash2 dir> \
  inputs/qwen3.8-27b-zlab-b16 --target $TARGET --block-size 16
INIT=inputs/qwen3.8-27b-zlab-b16 training/scripts/train_speculators.sh qwen3.8-27b drafter runs/qwen3.8-27b-drafter
```

A 4-epoch schedule at LR 1e-4 (0.5% warm-up, cosine), one checkpoint per epoch. The paper uses the epoch-3
checkpoint `runs/qwen3.8-27b-drafter/checkpoints/2` (three more epochs; `arbora-anon/arbora-qwen3.8-27b-drafter`). About 520 GPU-hours to epoch 3.

Appendix C.3 compares the Arbora experts with this drafter trained for 47,800 more steps, all parameters, from the
epoch-3 checkpoint: 36,800 steps at LR 1e-4, then 11,000 steps at LR 3e-5, each a cosine schedule to 0 with 0.5%
warm-up and 0.1% of the data held out for validation (`DRAFTER_*` of `train_speculators.sh`):

```bash
DRAFTER_STEPS=36800 DRAFTER_DATA_RATIO=0.999 INIT=runs/qwen3.8-27b-drafter/checkpoints/2 \
  training/scripts/train_speculators.sh qwen3.8-27b drafter runs/qwen3.8-27b-drafter-more1
DRAFTER_STEPS=11000 DRAFTER_LR=3e-5 DRAFTER_DATA_RATIO=0.999 INIT=runs/qwen3.8-27b-drafter-more1/checkpoints/0 \
  training/scripts/train_speculators.sh qwen3.8-27b drafter runs/qwen3.8-27b-drafter-more2
```

`runs/qwen3.8-27b-drafter-more2/checkpoints/0` is scored with its own path selector.

### Arbora experts

```bash
envs/speculators/bin/python training/scripts/build_expert_init.py \
  --src runs/qwen3.8-27b-drafter/checkpoints/2 --dst inputs/qwen3.8-27b-experts-init --width 2176 --experts 8
# constant-LR stage; the paper uses its step-4,000 checkpoint
INIT=inputs/qwen3.8-27b-experts-init training/scripts/train_speculators.sh qwen3.8-27b experts runs/qwen3.8-27b-experts
# decay stage: checkpoints/step1000 (global step 5,000) is the paper checkpoint (`arbora-anon/arbora-qwen3.8-27b-experts`)
INIT=runs/qwen3.8-27b-experts/checkpoints/step4000 \
  training/scripts/train_speculators.sh qwen3.8-27b experts-decay runs/qwen3.8-27b-experts-decay
```

Same structure as Qwen3-8B: the frozen drafter, 8 random experts of width 2,176 per layer. The objective differs in two
ways (Appendix A.3, Training Details). A pass's draft is the path selector's chain through that pass's candidates, not each
position's most probable token, so each block trains only the Arbora expert whose chain matches the target longest, ties
broken by the lower decay-weighted cross-entropy (`D2_WTA_TIE=ce`). And the loss on the winning expert's pass is DFlash2's
training loss, which keeps the path selector's cross-entropy. LR 6e-4 after 55 warm-up steps, then constant (16,000-step
schedule, model-only checkpoints every 2,000 steps); from step 4,000 a new run with a fresh optimizer decays the LR to 0
over 2,000 steps (cosine). About 36 GPU-hours to the paper checkpoint.

## GLM-5.3-Flash and MiniMax-M3.1-Flash Arbora experts (speculators)

The Qwen3.8-27B recipe on the released drafter, which stays frozen and is not trained further: 8 random experts of width
1,536 (12,288 / 8) per layer; LR 6e-4 after 55 warm-up steps, constant to step 4,000; then a new run from those weights with a
fresh optimizer and a 2,000-step cosine to 0, stopped at its step 1,000 (global step 5,000). Differences from Qwen3.8-27B: 4
training ranks; the training data are the target's own answers to 60,000 prompts ([`../data/README.md`](../data/README.md),
section 5); the hidden-state server is vLLM nightly `b8c04dd3b` (`envs/vllm-nightly`; vLLM 0.25.1 has neither target). vLLM's
slot `k` is the residual stream entering layer `k`, and the drafter's layer id `k` is the output of layer `k`, so the drafter
is imported with `--layer-offset 1`; the export for serving subtracts it again.

### MiniMax-M3.1-Flash (one 8-GPU node)

The target's final norm is zero-centered, `x * (1 + w)`; the `arbora-experts` patch reads this from `use_gemma_norm` in the
target's `config.json`. The Arbora rows use the path scorer trained on the released drafter
([`path_scorer/README.md`](path_scorer/README.md); learning rate 3e-5, step 1,000 in the paper).

```bash
T=<MiniMax-M3.1-Flash dir>; D=<incoai/MiniMax-M3.1-Flash-DFlash2 dir>
data/regenerate/gen_traj.sh run minimax-m3.1-flash $T prompts.jsonl runs/minimax/traj.jsonl
training/scripts/prepare_experts_inputs.sh minimax-m3.1-flash $T $D runs/minimax/traj.jsonl runs/minimax/inputs

export TARGET=$T PREP=runs/minimax/inputs/prepared
INIT=runs/minimax/inputs/init training/scripts/train_speculators.sh minimax-m3.1-flash experts runs/minimax/experts
INIT=runs/minimax/experts/checkpoints/0 \
  training/scripts/train_speculators.sh minimax-m3.1-flash experts-decay runs/minimax/experts-decay

# serving layout (`arbora-anon/arbora-minimax-m3.1-flash-experts`), then the same with the path scorer of
# path_scorer/README.md (`arbora-anon/arbora-minimax-m3.1-flash-path-scorer`): the directory that the rows
# Arbora w/o path scorer and Arbora read
M=${ARBORA_MODELS:-models}
envs/speculators/bin/python training/path_scorer/export_d2_for_sglang.py \
  runs/minimax/experts-decay/checkpoints/0 runs/minimax/experts-sglang --target $T
envs/speculators/bin/python training/path_scorer/build_scorer_export.py \
  runs/minimax/experts-sglang runs/minimax/scorer/lr3e-5.safetensors $M/minimax-m3.1-flash-experts-path-scorer
```

About 3.2 s per step, about 4.6 hours to step 5,000. A checkpoint is about 11 GB. `/dev/shm` holds up to 45 GiB of hidden
states at 4 workers per rank.

### GLM-5.3-Flash (two 8-GPU nodes)

The FP8 target (328 GB) needs all 8 GPUs of a node, so the hidden-state server runs on a second node, and the hidden states
travel through a directory both nodes see (`HS_DIR`, up to 25 GiB in flight). The trainer's transformers version does not
know the target's model type: the trainer reads the target through a view directory (`make_verifier_view.py`) for
`embed_tokens`, `lm_head` and the final norm, a plain RMSNorm. The server serves the target under the view's path as well;
use the same absolute path on both nodes.

The drafter's license (CC BY-NC-ND 4.0) does not allow redistributing derived weights, so no GLM-5.3-Flash weights are
released: the steps below produce the Arbora experts locally, and the path scorer comes from
[`path_scorer/README.md`](path_scorer/README.md).

```bash
T=<GLM-5.3-Flash dir>; D=<incoai/GLM-5.3-Flash-DFlash2 dir>; HS=<directory both nodes see>

# answers: one target server per node
data/regenerate/gen_traj.sh serve glm-5.3-flash $T                                               # node B
EXTRA_URLS=http://<node B>:31000 data/regenerate/gen_traj.sh run glm-5.3-flash $T prompts.jsonl runs/glm/traj.jsonl   # node A
training/scripts/prepare_experts_inputs.sh glm-5.3-flash $T $D runs/glm/traj.jsonl runs/glm/inputs        # node A
VIEW=$(realpath runs/glm/inputs/view)

# hidden-state server: node B, until stopped
TARGET=$VIEW VERIFIER_MODEL=$T HS_DIR=$HS training/scripts/run_verifier.sh glm-5.3-flash

# training: node A, GPUs 0-3
export TARGET=$VIEW PREP=runs/glm/inputs/prepared HS_DIR=$HS VERIFIER_HOST=<node B>
INIT=runs/glm/inputs/init training/scripts/train_speculators.sh glm-5.3-flash experts runs/glm/experts
INIT=runs/glm/experts/checkpoints/0 training/scripts/train_speculators.sh glm-5.3-flash experts-decay runs/glm/experts-decay

# serving layout, with the path scorer of path_scorer/README.md (the run select_lr.py picks; learning rate 1e-4 in
# the paper): the directory that the rows Arbora w/o path scorer and Arbora of GLM-5.3-Flash read
M=${ARBORA_MODELS:-models}
envs/speculators/bin/python training/path_scorer/export_d2_for_sglang.py \
  runs/glm/experts-decay/checkpoints/0 runs/glm/experts-sglang --target $T
envs/speculators/bin/python training/path_scorer/build_scorer_export.py \
  runs/glm/experts-sglang runs/glm/scorer/lr1e-4.safetensors $M/glm-5.3-flash-experts-path-scorer
```

About 2 s per step on the training node, about 3.1 hours to step 5,000. A checkpoint is about 6 GB.

### Checking the hidden-state server

Against a running server, `check_verifier.py` sends one evaluation prompt with the target's own answer the way the trainer
asks and checks the exported file: shape, bf16, token ids, finite values, and that `lm_head(final norm(last layer))` predicts
the answer's next token at 95% of the positions with the target's final norm. The reference is one line of
`eval/serving/clients/lossless_client.py` on a target-only server, for example of the file that
`eval/serving/run_reference.sh minimax-m3.1-flash --eval $EVAL --out reference.jsonl` writes (`eval/serving/README.md`).
`TARGET=$T training/scripts/run_verifier.sh minimax-m3.1-flash` starts the hidden-state server on its own for this check.

```bash
T=<MiniMax-M3.1-Flash dir>; EVAL=<evaluation prompt file>
envs/vllm-nightly/bin/python training/scripts/check_verifier.py minimax-m3.1-flash http://127.0.0.1:8000 $T $EVAL reference.jsonl
```

## Share of blocks each Arbora expert wins (Table 4, Appendix A.3, Training Details)

```bash
envs/aurora/bin/python training/scripts/expert_wins.py 8b \
  runs/qwen3-8b-experts/logs/train.log runs/qwen3-8b-experts-decay/logs/train.log --max-calls-first 100000 --decay-calls 10000
envs/aurora/bin/python training/scripts/expert_wins.py speculators \
  runs/qwen3.8-27b-experts/train.log runs/qwen3.8-27b-experts-decay/train.log --max-step-first 4000 --max-step 1000
```

The Qwen3-8B row weights rank 0's lines by their blocks over the whole run up to step 11,000 (10 forward calls per step):
the constant-LR log up to step 10,000 (`--max-calls-first 100000`, so steps run after that checkpoint are not counted)
and the decay log up to its step 1,000 (`--decay-calls 10000`). The Qwen3.8-27B row averages `train/wta_win_1..8` of the
records logged every 10 steps up to global step 5,000.

## Notes

- `train_8b_aurora.sh` passes extra `key=value` arguments to the trainer, e.g. `training.num_train_steps=20` for a
  smoke test; `train_speculators.sh` takes `MAX_STEPS=20`. Logging goes to an offline wandb directory.
- Each launcher refuses to overwrite an existing `checkpoints/` directory. `RESUME=1 train_speculators.sh <target> drafter ...`
  instead continues from the newest numbered checkpoint there, for a run that has stopped. `experts` and `experts-decay` save
  model-only checkpoints, so they start again in a new directory.
- The seeds of the random starting weights in `build_8b_expert_init.sh`, `widen_8b_experts.py`, `build_8b_wide_mlp_init.py`,
  `build_8b_scratch_init.py` and `build_expert_init.py` are not those of the paper's runs: same distributions, different
  draws. The same holds for the prompt-sampling seeds of `path_scorer/make_train_prompts.py` (`--seed 6`, `--seed 5`) and
  `path_scorer/gen_greedy_qwen3_8b.py` (seed 5); the paper's prompt pool is not released. `eval_seed: 7` of the Qwen3-8B
  configs is not the paper's value either; it seeds only the training-time evaluation and does not change the trained
  weights.
- This repository does not include training the Arbora experts with the tree loss on their merged tree instead of the
  multiple-choice loss (Appendix C.3).
- This repository does not include the check of the experts' stopping point on 500 held-out prompts (Appendix A.3); the
  commands above use the paper's chosen checkpoints, step 11,000 on Qwen3-8B and step 5,000 on the other targets.
- This repository does not include GRAFT and TAPS (Appendix D.4).
- Without its hidden-state server the speculators trainer keeps running on failed requests and skips those samples. A long
  Qwen3.8-27B run with the server on the same machine survives a server hang: `train_speculators.sh` restarts the server after
  2 failed probes, 30 s apart (kills the process group, waits for the GPUs, same command). GLM-5.3-Flash, MiniMax-M3.1-Flash and
  a server on another node stop the trainer after 3 minutes without an answer.
- Disk: a full Qwen3-8B drafter checkpoint is about 17 GB, an Arbora experts checkpoint about 50 GB; a Qwen3.8-27B
  drafter checkpoint is about 9 GB of weights (optimizer states are deleted at the end of a run).
