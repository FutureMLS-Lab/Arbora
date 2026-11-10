# Setup, repository layout and tests

Details behind the short setup instructions of the [repository README](../README.md).

## Repository layout

| Path | Content |
|---|---|
| `serving/` | `patches/`: our changes to SGLang as patches against pinned upstream versions; `build_serving.py` builds the patched packages ("stacks") |
| `training/aurora/` | the Qwen3-8B training framework (Aurora / TorchSpec with our changes) |
| `training/speculators/patches/` | our changes to speculators (the Qwen3.8-27B drafter and path scorer; the Arbora experts on Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash) |
| `training/configs/`, `training/scripts/` | training configurations and launchers ([training/README.md](../training/README.md)) |
| `training/path_scorer/` | path-scorer training for Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it, candidate dumps, export into a serving drafter ([README](../training/path_scorer/README.md)) |
| `training/online/` | online trainer and group launcher for Qwen3-8B ([README](../training/online/README.md)) |
| `eval/serving/` | throughput, acceptance length (AL), lossless check, measurement protocol, per-step profiles ([README](../eval/serving/README.md)) |
| `eval/offline/` | trace-driven AL of trees and Arbora-expert variants from candidate dumps ([README](../eval/offline/README.md)) |
| `eval/online/` | serving side of online learning: request-stream driver, held-out serving, tables ([README](../eval/online/README.md)) |
| `eval/figures/` | the paper's data figures, read from result files |
| `data/` | building evaluation sets, regenerating target responses, training-file preparation, the online request stream ([README](../data/README.md)) |
| `tests/` | CPU unit tests |

Method ids used by the scripts are `target`, `dflash2`, `ddtree`, `arbora-no-experts`, `arbora-no-scorer`, `arbora` and
`ngram`; the paper's tables use its row names. Checkpoint and config keys keep historical names (`specialist_*`,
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

## Tests

```bash
envs/cpu/bin/python -m pytest -q tests
```

`tests/test_tree_sampling.py` needs torch, triton and scipy and the built stacks `qwen3-8b-samp` and `d2-tree-samp`, which the
`cpu` environment does not provide: there it is skipped. Its docstring has the command for another environment.
