# Qwen3-8B training framework

`torchspec/` is the training source of the Qwen3-8B drafter, its Arbora experts and its path scorer: TorchSpec
(https://github.com/lightseekorg/TorchSpec, MIT License; our version derives from commit
`15edde97db85e1621b0f9dff209524cfae8f6f61`, 2026-06-27) as used by the Aurora framework, with our changes for DFlash drafters,
Arbora experts and multiple-choice training. `LICENSE` holds the MIT texts of both projects and their third-party notices. The
training configurations of the paper are in `../configs/` and the launch commands in `../README.md`. The target server the
trainer reads hidden states from is the `train-target` serving stack
(`envs/aurora/bin/python serving/build_serving.py train-target`).

| Module | Content |
|---|---|
| `torchspec/train_entry.py` | entry point (`python -m torchspec.train_entry --config <yaml>`) |
| `torchspec/config/` | config schema; a key missing from a yaml takes the default in `train_config.py` |
| `torchspec/models/dflash.py`, `torchspec/models/draft/dflash.py` | DFlash loss and drafter, with the multiple-choice objective (`wta_experts`) and its control that trains a randomly chosen expert per block (`wta_experts_random`) |
| `torchspec/models/draft/token_level_moe.py` | the expert layers (historical file name) |
| `extra_mlp` in `torchspec/models/draft/dflash.py` | one extra always-on MLP per layer, only with `extra_mlp_intermediate_size` in the draft config (the wide-MLP row of Table 11, Appendix C.3, Arbora Experts) |
| `torchspec/models/draft/request_router.py` | an optional per-request domain classifier, not used by any config here |
| `torchspec/training/dflash_trainer.py` | DFlash trainer: freezing, export of `hf/`, evaluation |
| `torchspec/data/target_trajectory_8b.py`, `torchspec/data/template.py` | the `qwen3-8b-target-trajectory-v1` training rows |

Keys and identifiers keep their historical names (`specialist_*`, `token_moe*`, `shared_expert`, `exd`, `token_router`,
`router_*`, `wta_*`); `../README.md` explains them, and the frozen router tensors, which never choose an expert.
The objective `wta_experts` (the multiple-choice loss) trains, per block, only the expert whose draft pass is correct longest.

Scripts that need the training source look for the `torchspec` package here by default; another location is selected
with `AURORA_SRC` (`../scripts/train_8b_aurora.sh`, `../path_scorer/train_qwen3_8b.sh`, `../online/run_online.sh`,
`../online/run_sim.sh`), `--aurora-src` (`../path_scorer/train_qwen3_8b.py`, default `AURORA_SRC`), `--tree`
(`../online/online_trainer.py`, default `AURORA_SRC`; `../../eval/offline/compare_drafts.py`, default
`ARBORA_TRAINING_TREE`), `--src` (`../scripts/swe/add_multiturn_template.py`) or `--training-root`
(`../../data/qwen3-8b/{pretokenize,check_loader}.py`). Everything for Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash,
all serving code and the offline tree analyses on dumps run without it.
