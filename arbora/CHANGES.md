# Changes relative to TorchSpec

This repository is the current Aurora training framework: it combines the training code of the open-source
[TorchSpec](https://github.com/lightseekorg/TorchSpec), with its DFlash2 drafter, with Arbora. The tables list what
was added to or changed in TorchSpec's code: the path scorer, the Arbora experts, online learning, the serving stacks
and the measurement scripts of the paper. Files under `torchspec/` are relative to that directory; files under
`arbora/` are relative to the repository root. [`docs/details.md`](docs/details.md) describes how to use each part.

## Path scorer

| Files | Change |
|---|---|
| `models/ops/selector_tree.py` (new), `models/dflash2.py` | Selector objective `tree`: the tree loss on the trees the path scorer builds (16 tokens verified per step), plus `dflash2_selector_tree_ce_weight` times DFlash2's selector cross-entropy. The objective `ce` is DFlash2's own. |
| `training/dflash_trainer.py`, `config/train_config.py` | `dflash2_train_selector_only`: the drafter stays frozen and only the three `candidate_selector` tensors train. The run starts from the drafter's trained path selector. |
| `arbora/path_scorer/` | `extract_selector.py` writes the path scorer of a run to one file; `build_scorer_export.py` puts it into a drafter or an Arbora-experts export for serving; `assemble_serving.py` builds a serving file from an existing serving file and newly trained tensors. |
| `arbora/path_scorer/train_qwen3_8b.sh` | A path-scorer trainer for the Qwen3-8B DFlash drafter (the scorer starts from random weights). It runs the target and the drafter itself, without a target server, and trains the tree loss and the cross-entropy side by side. |

## Arbora experts

| Files | Change |
|---|---|
| `models/draft/token_level_moe.py` (new), `models/draft/dflash.py` | Each drafter layer keeps its MLP (`shared_expert`, frozen) and adds Arbora experts whose output is added to the output of that MLP. Each draft uses one expert in every layer. Options that no config of the paper uses: a token router, per-domain and request-level routing (`models/draft/request_router.py`), low-rank experts, one extra always-on MLP. |
| `models/draft/dflash2.py`, `models/dflash2.py` | The Arbora experts inside each DFlash2 layer, next to the frozen MLP, in the layout of the serving model `DFlash2ExDDraftModel`. Each expert's draft of a training block follows the path selector's chain. |
| `models/dflash.py` | Multiple-choice objective `wta_experts`: every expert drafts each block, and only the expert with the most accepted tokens trains on it (ties: the lower position-weighted cross-entropy). `wta_experts_random` trains a random expert per block. |
| `training/dflash_trainer.py`, `config/train_config.py` | `dflash_target_kl` (off; no config of the paper uses it) replaces the cross-entropy on the data token by the KL from the target's distribution. |
| `training/dflash_trainer.py`, `training/optimizer.py`, `training/fsdp.py` | Only the experts train; a drafter with Arbora experts starts from a drafter without them; named parameter groups with their own learning rates. |
| `arbora/scripts/` | Initial weights of the Arbora experts (`build_dflash2_expert_init.py` for DFlash2 drafters, `build_8b_expert_init.sh` for the Qwen3-8B DFlash drafter). |

## Online learning

| Files | Change |
|---|---|
| `arbora/online/` | The online trainer (`online_trainer.py`): a new Arbora expert and the path scorer, or the whole DFlash2 drafter and its path selector, trained on completed requests. `run_live.sh` runs it with one server and the request stream (`stream_driver.py`); `run_sim.sh` replays the stream without a server; `online_eval.py` measures a weight version on held-out sets. |
| `controller/online_serving_al.py` (new), `controller/inference_manager.py`, `inference/engine/sgl_engine_decode.py` | Versioned weight updates of the served drafter, and the serving AL per version. |
| `arbora/serving/patches/f5866545-online.patch` | The server loads new weights in place (`load_format: arbora_online`), without a restart. |

## Serving stacks

| Files | Change |
|---|---|
| `arbora/serving/patches/`, `arbora/serving/build_serving.py` | Our changes to SGLang as patches against pinned upstream versions: tree verification with the path scorer, the Arbora experts in one batched draft pass, sampling at T = 1, more than 16 tokens verified per step, and the in-place reload. `build_serving.py` builds each stack from its upstream version and patches, including `d2-gemma-experts` for the Arbora experts on Gemma-4-31B-it. |
| `arbora/serving/serve.sh` | One server for one row on Qwen3-8B, Qwen3.8-27B or MiniMax-M3.1-Flash, with the settings of the paper. The other targets are served through `launch_server.sh` and `run_rounds.sh`. |
| `arbora/serving/patches/sglang-0.5.12.post1-train-target.patch`, `inference/engine/sgl_engine.py` | SGLang 0.5.12.post1 as the target server of the Qwen3-8B trainer: context length separate from the training sequence length, no automatic truncation, last hidden states when supported. |

## Measurement scripts

| Files | Change |
|---|---|
| `arbora/serving/methods.sh`, `launch_server.sh`, `common.sh` | The server settings of every target and method. |
| `arbora/serving/run_bench.sh`, `run_rounds.sh`, `run_server_rounds.sh`, `clients/` | One server per run; passes over a prompt file at one or more numbers of concurrent requests; rows alternating over rounds. |
| `arbora/serving/summarize_rounds.py`, `confidence_split.py` | Tables of the rounds, per domain and per confidence group. |
| `arbora/serving/profile/` | Time per step from a torch-profiler trace. |
| `arbora/serving/check_al.py` | A quick check of one server with one request at a time. |
| `arbora/measure/` | Drivers that run the paper's measurements with its rounds (public benchmarks, fixed-500, tokens verified per step, high load, online learning), and collectors and merge scripts that compute the reported values. |

## Training framework

| Files | Change |
|---|---|
| `inference/engine/vllm_engine.py`, `arbora/configs/targets/` | Upstream's vLLM engine supplies the target's hidden states for Qwen3.8-27B, MiniMax-M3.1-Flash, GLM-5.3-Flash (target on a second node), Qwen3.6-35B-A3B, Gemma-4-31B-it and Muse-Glimmer-30B; one preset per target. `vllm.extra_args.max_model_len` takes precedence over the training sequence length, and the hidden-state cache keeps the model's dtype under an fp8 KV cache. |
| `models/dflash.py` | Named outputs with the accept length and the loss per sample; anchors drawn at random among the supervised positions; the loss averaged per micro-batch. Upstream's hooks are kept, so upstream's DFlash2 runs on it. |
| `models/ops/masked_flash_attention.py` (new) | A FlashAttention 4 kernel with the DFlash block mask (H100); `flex_attention` remains available. |
| `training/checkpoint.py` | `iter_N` is the checkpoint after N steps; milestone checkpoints that pruning keeps; the `hf/` export in the SGLang layout; a checkpoint that exists but does not load stops the run. |
| `controller/eval.py`, `controller/loop.py`, `controller/training_controller.py` | Accept length during training, overall and per domain, appended to `eval_metrics.jsonl`. |
| `data/target_trajectory_8b.py` (new), `data/template.py`, `data/dataset.py` | Template `qwen3-8b-target-trajectory-v1`: the serving prompt with thinking on, then the target's own answer, with the loss on the answer only; a domain label per row. |
| `ray/train_group.py`, `transfer/mooncake/`, `utils/wandb.py`, `utils/env.py` | `PYTHONPATH` passed to the Ray workers; the Mooncake master found inside its package; W&B offline without credentials. |
| `arbora/setup.sh`, `arbora/run.sh`, `arbora/data/` | Environments and serving stacks in one command; one command per training step and target; generating the target's answers and preparing the training files (`arbora/data/common/tokenized_to_parquet.py` writes tokenized rows as Parquet), the public benchmark sets and the online-learning stream. |

## Settings that differ from upstream's defaults

- The DFlash path draws random anchors among the supervised positions and averages the loss per micro-batch, then over
  the accumulation steps. Upstream's DFlash samples strided anchors and pools the loss over the accumulation window and
  the data-parallel group. DFlash2 uses upstream's anchor sampling and loss.
- The configs set `dataset.length_group_size: 1`, which keeps the order of the training file. Upstream's default sorts
  rows by length in chunks of 32.
- Upstream's DSpark and K3 MLA drafters and the DFlash L1 distillation are not part of this repository.

## Upstream files not included

This repository keeps the `torchspec/` package, its packaging files and the unit tests of the Arbora parts. These
upstream TorchSpec files, which no step in this repository's documentation uses, are not included: the upstream README
and documents, `docker/`, `examples/`, the root `patches/`, `scripts/`, `tools/`, the root `configs/` other than
`sglang_qwen3_8b_dflash.yaml`, the conda `environment.yml`, the other upstream unit tests, and the modules
`megatron.py`, `models/mtp.py`, `models/qwen3_5_mtp.py`, `models/target_hidden.py`, `offline/generate.py`,
`offline/saving_actor.py`, `training/mtp.py` and `transfer/mooncake/deferred_delete.py` with two default configs
that only they used. They are available in [TorchSpec](https://github.com/lightseekorg/TorchSpec).
