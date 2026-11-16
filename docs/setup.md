# Setup, repository layout and tests

Details behind the short setup instructions of the [repository README](../README.md). The framework's reference,
[`arbora/docs/details.md`](../arbora/docs/details.md), covers training and serving step by step.

## Setup

```bash
arbora/setup.sh                 # every environment and every serving stack
arbora/setup.sh aurora vllm     # only the named environments, then the serving stacks they need
```

Requirements: Linux x86_64, `git` and `patch` on `PATH`, network access to pypi.org, download.pytorch.org, github.com
and wheels.vllm.ai, and an NVIDIA driver for CUDA 13 (CUDA 13.2 for the `vllm` environment). The serving rows with
Arbora experts compile CUDA kernels for H100 when the server starts, so the host needs a CUDA toolkit.

Environments are created under `${ARBORA_ENVS:-envs}/` (Python 3.12, installed with `uv`):

| Environment | Used for | Pinned in |
|---|---|---|
| `aurora` | training on Qwen3-8B (target hidden states from SGLang 0.5.12.post1), online learning, the unit tests | `arbora/requirements-aurora.txt` |
| `vllm` | training on Qwen3.8-27B and MiniMax-M3.1-Flash (target hidden states from vLLM nightly `b8c04dd3b455`) | `arbora/requirements-vllm.txt` |
| `sglang-main` | serving Qwen3-8B and Qwen3.8-27B with DFlash2 drafters (SGLang main `f5866545`) | `arbora/requirements-sglang-main.txt` |
| `sglang-glm` | serving MiniMax-M3.1-Flash and GLM-5.3-Flash (SGLang main `03aba9e`) | `arbora/requirements-sglang-glm.txt` |

Serving stacks are pinned SGLang sources with our patches from `arbora/serving/patches/`.
`arbora/serving/build_serving.py` builds them under `${ARBORA_BUILD:-build}/serving/<stack>/sglang`, and a server puts
its stack first on `PYTHONPATH`. `arbora/setup.sh` builds the stacks of the first six rows below. The others are built
by name with the Python of the environment that serves them, for example
`envs/sglang-main/bin/python arbora/serving/build_serving.py d2-arbora-experts-samp d2-gemma-experts`,
`envs/sglang-glm/bin/python arbora/serving/build_serving.py glm-samp minimax-samp` or
`envs/aurora/bin/python arbora/serving/build_serving.py qwen3-8b`; `build_serving.py --list` shows every stack.

| Stack | Upstream SGLang | Serves |
|---|---|---|
| `train-target` | 0.5.12.post1 | the target server that feeds hidden states to the Qwen3-8B trainer |
| `d2-chain` | main `f5866545` | Qwen3-8B, Qwen3.8-27B and Qwen3.6-35B-A3B: the target alone and DFlash2 |
| `d2-tree` | main `f5866545` | Qwen3-8B, Qwen3.8-27B and Qwen3.6-35B-A3B: Arbora without experts (the path scorer's tree) |
| `d2-arbora-experts` | main `f5866545` | Qwen3-8B, Qwen3.8-27B and Qwen3.6-35B-A3B: Arbora |
| `minimax` | main `03aba9e` | MiniMax-M3.1-Flash: the target alone, DFlash2, Arbora without experts, Arbora |
| `glm` | main `03aba9e` | GLM-5.3-Flash: the target alone, DFlash2, Arbora without experts, Arbora |
| `d2-chain-samp`, `d2-tree-samp`, `d2-arbora-experts-samp` | main `f5866545` | the Qwen rows with the target sampling (T = 1) |
| `d2-arbora-experts-nsweep` | main `f5866545` | Arbora with more than 16 tokens verified per step |
| `d2-chain-online`, `d2-arbora-experts-online` | main `f5866545` | DFlash2 and Arbora with the in-place weight reload of online learning |
| `glm-samp`, `minimax-samp` | main `03aba9e` | GLM-5.3-Flash and MiniMax-M3.1-Flash with the target sampling (T = 1) |
| `d2-tree-swa`, `d2-gemma`, `d2-gemma-tree` | main `f5866545` | the targets with sliding-window layers (Muse-Glimmer-30B) and Gemma-4-31B-it |
| `d2-gemma-experts` | main `f5866545` | Gemma-4-31B-it: Arbora |
| `qwen3-8b` | 0.5.12.post1 | the target-only server of the data scripts (public MT-Bench turn 2, online-learning and software-engineering answers) |
| `ngram` | main `03aba9e`, no patches | the n-gram reference without a drafter |

## Hardware

All measurements of the paper ran on NVIDIA H100 80GB GPUs. Serving uses one GPU for Qwen3-8B, two for Qwen3.8-27B and the
three additional targets (tensor parallel), and eight for MiniMax-M3.1-Flash and GLM-5.3-Flash. Training uses one 8-GPU
node: the target runs on some of its GPUs and streams its hidden states to the trainer on the others (two of the eight
on Qwen3-8B, four on the other targets). GLM-5.3-Flash trains on two nodes: its target fills one, and six GPUs of the
other train (`arbora/configs/targets/glm-5.3-flash.sh`). An online-learning run serves on
one GPU and trains on two others.

`arbora/serving/serve.sh` takes `CUDA_DRIVER_LIB_DIR`, a directory that holds only the CUDA driver libraries; it
becomes `LD_LIBRARY_PATH`. `serve.sh --help`, `run.sh --help` and `setup.sh --help` list all their options.

## Repository layout

| Path | Content |
|---|---|
| `torchspec/` | the training code from the open-source TorchSpec, with our changes: the DFlash2 drafter, the path scorer's tree loss, the Arbora experts and their multiple-choice loss ([`arbora/CHANGES.md`](../arbora/CHANGES.md)) |
| `arbora/setup.sh`, `arbora/run.sh` | environments and serving stacks; one command per training step (`dflash2`, `path-scorer`, `experts`, `serving-files`) and target (`qwen3-8b`, `qwen3.8-27b`, `minimax-m3.1-flash`, `glm-5.3-flash`, `qwen3.6-35b-a3b`, `gemma-4-31b-it`, `muse-glimmer-30b`) |
| `arbora/configs/` | trainer configs, drafter configs, and `targets/<target>.sh` with each target's settings |
| `arbora/scripts/` | the trainer launcher and the initial weights of the Arbora experts |
| `arbora/path_scorer/` | extracting the path scorer and putting it into a serving drafter |
| `arbora/data/` | generating the target's answers and preparing the training files (`regenerate/`, `qwen3-8b/`, `common/tokenized_to_parquet.py`), the public benchmark sets (`public/`), the online-learning stream and the held-out software-engineering turns (`online/`, `swe/`) |
| `arbora/serving/` | SGLang patches and the stack builder; the paper's measurement scripts (`methods.sh`, `launch_server.sh`, `run_bench.sh`, `run_rounds.sh`, `summarize_rounds.py`, `profile/`); a quick check with `serve.sh` and `check_al.py` |
| `arbora/online/` | online trainer, live run with a server, request-stream driver, replay without a server |
| `arbora/measure/` | the drivers of the paper's measurements and the scripts that collect and merge their results ([`README.md`](../arbora/measure/README.md)) |
| `tests/` | unit tests |

The rows of `serve.sh` are `target`, `dflash2`, `arbora-no-experts` and `arbora`. Config and checkpoint keys keep
historical names (`specialist_*`, `num_specialists`, `token_moe*`, `shared_expert`, `token_router`, `dflash_router_*`,
`DFlash2ExDDraftModel`), so that saved weights load. `shared_expert` is the drafter's frozen MLP, and the others name the
Arbora experts and the tensors of a router. The router tensors are frozen and never choose an expert.

## Tests

```bash
envs/aurora/bin/python -m unittest tests.test_arbora_experts tests.test_arbora_dflash2 \
  tests.test_arbora_dflash2_experts tests.test_dflash_arbora
```

These unit tests of the Arbora parts run on a CPU.
