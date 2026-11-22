# `arbora/`

The Arbora part of this repository. The repository is the current Aurora training framework: it combines the training
code of the open-source [TorchSpec](https://github.com/lightseekorg/TorchSpec) (`torchspec/`) with Arbora, which is in
this directory. It trains the DFlash2 drafter, the path scorer and the Arbora experts, serves them on SGLang, and
measures them as in the paper. The [repository README](../README.md) gives the method, the results and the [first
commands](../README.md#get-started); [`docs/details.md`](docs/details.md) is the reference for every step;
[`CHANGES.md`](CHANGES.md) lists what this repository adds to TorchSpec's code.

Every command runs from the repository root.

## Entry points

| Script | What it does | Reference |
|:---|:---|:---|
| `setup.sh` | creates the Python environments with exact versions (`requirements-*.txt`) and builds the patched serving stacks | [setup](../docs/setup.md) |
| `run.sh <target> <step> <out>` | one training step for one target: `dflash2` (Qwen3-8B), `path-scorer`, `experts`, `serving-files` | [path scorer](docs/details.md#3-path-scorer-and-selector), [Arbora experts](docs/details.md#4b-arbora-experts-on-a-dflash2-drafter) |
| `serving/serve.sh <target> <row>` | starts one SGLang server for one row: `target`, `dflash2`, `arbora-no-experts`, `arbora` | [serving](docs/details.md#6-serving) |
| `serving/check_al.py` | sends a prompt file to that server one request at a time and prints AL and tok/s | [serving](docs/details.md#6-serving) |
| `serving/run_rounds.sh`, `serving/run_bench.sh` | the paper's measurements: rows alternating over rounds, every row on its own server | [reproducing the paper](../docs/reproducing.md) |
| `measure/*.sh`, `measure/collect_*.py` | the drivers of the paper's measurements and the collectors of the reported values | [`measure/README.md`](measure/README.md) |
| `online/run_live.sh` | learning a new domain online: one server, one trainer, the request stream | [online learning](docs/details.md#5-online-learning) |

## Directories

| Directory | Content |
|:---|:---|
| `configs/` | trainer configs of the Qwen3-8B runs (`qwen3-8b-*.yaml`), drafter configs (`draft_models/`), and the settings of each target for `run.sh` (`targets/<target>.sh`) |
| `scripts/` | the trainer launcher `train_8b_aurora.sh` and the initial weights of the Arbora experts |
| `path_scorer/` | taking the path scorer out of a training run (`extract_selector.py`) and putting it into a serving drafter (`build_scorer_export.py`, `assemble_serving.py`); converting released drafters in the speculators format (`export_d2_for_sglang.py`); a path-scorer trainer for the Qwen3-8B DFlash drafter that runs the target itself (`train_qwen3_8b.sh`) |
| `data/` | the target's own answers (`regenerate/`), the Qwen3-8B training files (`qwen3-8b/`), the public benchmark sets (`public/`), the online-learning stream and its held-out sets (`online/`, `swe/`) |
| `serving/` | the SGLang patches (`patches/`) and the stack builder (`build_serving.py`); the server settings of every target and row (`methods.sh`, `launch_server.sh`); the measurement scripts and their summaries (`run_rounds.sh`, `run_bench.sh`, `summarize_rounds.py`, `confidence_split.py`, `clients/`); time per step (`profile/`) |
| `measure/` | the drivers of the paper's measurements (public benchmarks, fixed-500, tokens verified per step, high load, online learning) and the scripts that collect and merge their results |
| `online/` | the online trainer (`online_trainer.py`), the live run and its stream driver, replay without a server (`run_sim.sh`, `sim_curves.py`), and the held-out measurement of a weight version (`online_eval.py`) |
| `docs/` | [`details.md`](docs/details.md), the reference |

The targets of `run.sh` are `qwen3-8b`, `qwen3.8-27b`, `minimax-m3.1-flash`, `glm-5.3-flash` (on two nodes),
`qwen3.6-35b-a3b`, `gemma-4-31b-it` and `muse-glimmer-30b`. `serve.sh` serves Qwen3-8B, Qwen3.8-27B and
MiniMax-M3.1-Flash; the measurement scripts in `serving/` serve every target of the paper.

## License

`arbora/` is under the Apache License 2.0 ([`LICENSE`](LICENSE)), except for the third-party components listed in
[`NOTICE`](NOTICE). The code outside `arbora/` is derived from TorchSpec, with our changes, and is under the MIT
License (root `LICENSE`, `THIRDPARTYNOTICES`). Parts of the code of both also contain changes from the Aurora
framework (MIT License); [`LICENSE-aurora`](LICENSE-aurora) holds the license texts of TorchSpec and Aurora.