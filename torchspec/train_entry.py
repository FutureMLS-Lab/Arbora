# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Training entry point for Eagle3 speculative decoding."""

import argparse
import re
import os
import sys
import time

# Fix PyTorch 2.9+ TorchInductor GEMM backend regression: without this,
# FlexAttention backward pass hits NoValidChoicesError and training is 3x slower.
# See Phase E in docs/inference/dflash/training_results.md.
os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON")
from collections import namedtuple
from contextlib import contextmanager
from typing import Any, Generator

import ray
import torch
from omegaconf import OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from torchspec import AutoDraftModelConfig
from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.config.utils import generate_draft_model_config
from torchspec.controller import (
    AsyncTrainingController,
    auto_calculate_training_steps,
    build_mooncake_config,
    run_training_loop,
    setup_async_training_with_engines,
    validate_trajectory_export_config,
)
from torchspec.inference.factory import prepare_inference_engines
from torchspec.ray.placement_group import (
    allocate_train_group,
    create_placement_groups,
)
from torchspec.training.trainer_actor import TrainerActor
from torchspec.transfer.mooncake.utils import launch_mooncake_master
from torchspec.utils.env import get_torchspec_env_vars
from torchspec.utils import wandb as wandb_utils
from torchspec.utils.logging import close_tb_writer, init_tracking, logger

_Phase = namedtuple("_Phase", ["name", "duration", "is_async", "blocked"])


class _InitTimer:
    """Lightweight segmented timer for initialization phases."""

    def __init__(self) -> None:
        self._t0 = time.time()
        self._phases: list[_Phase] = []
        self._pending: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Generator[None, None, None]:
        """Time a synchronous phase."""
        start = time.time()
        yield
        self._phases.append(_Phase(name, time.time() - start, is_async=False, blocked=0.0))

    def begin_async(self, name: str) -> None:
        """Mark the start of an async operation (e.g., ray.remote dispatch)."""
        self._pending[name] = time.time()

    def wait(self, name: str, refs) -> Any:
        """Wrap ray.get for async phases. Returns the result."""
        if name not in self._pending:
            raise ValueError(f"No async phase '{name}' was started via begin_async()")
        t_before = time.time()
        result = ray.get(refs)
        t_after = time.time()
        dispatch_time = self._pending.pop(name)
        total = t_after - dispatch_time
        blocked = t_after - t_before
        self._phases.append(_Phase(name, total, is_async=True, blocked=blocked))
        return result

    def log_summary(self) -> None:
        total = time.time() - self._t0
        lines = ["Initialization timing:"]
        for p in self._phases:
            suffix = f"  (blocked {p.blocked:.2f}s)" if p.is_async else ""
            lines.append(f"  {p.name:<48s} {p.duration:>8.2f}s{suffix}")
        lines.append(f"  {'─' * 57}")
        lines.append(f"  {'Total':<48s} {total:>8.2f}s")
        logger.info("\n".join(lines))


def parse_config():
    """Parse YAML config and convert to flat args.

    Supports configs with sections matching the Config dataclass:
    model, dataset, training, debug, inference, logging, mooncake, decode.

    The config is flattened via config_to_flat_args(), with prefixed sections:
    mooncake_*, sglang_*, offline_*, decode_*.
    """

    parser = argparse.ArgumentParser(description="Eagle3 speculative decoding training")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--print-config-only", action="store_true", help="Print resolved config and exit"
    )

    args, unknown = parser.parse_known_args()

    config = load_config(
        config_path=args.config, cli_args=unknown if unknown else None, save_snapshot=True
    )

    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(config))

    if args.print_config_only:
        sys.exit(0)

    flat_args = config_to_flat_args(config)

    flat_args.rank = 0
    flat_args.world_size = flat_args.training_num_nodes * flat_args.training_num_gpus_per_node

    defaults = {
        "colocate": False,
        "dp_size": None,
        "save_debug_train_data": None,
    }
    for key, value in defaults.items():
        if not hasattr(flat_args, key) or getattr(flat_args, key) is None:
            setattr(flat_args, key, value)

    _resolve_batch_size(flat_args)
    _validate_usp_args(flat_args)
    _validate_strict_online_replay(flat_args)

    if (
        getattr(flat_args, "inference_engine_type", None) == "offline"
        and getattr(flat_args, "max_sample_pool_size", 0) <= 0
    ):
        flat_args.max_sample_pool_size = max(
            flat_args.global_batch_size,
            getattr(flat_args, "inference_batch_size", 1)
            * getattr(flat_args, "offline_num_engines", 1)
            * 2,
        )
        logger.info(
            "Offline replay set max_sample_pool_size=%d for bounded Mooncake staging",
            flat_args.max_sample_pool_size,
        )

    return flat_args


def _maybe_create_scratch_draft(args, train_group):
    """Auto-create scratch draft checkpoint for inference engine if not provided."""
    if (
        getattr(args, "train_with_decode", False)
        and getattr(args, "decode_speculative_algorithm", None)
        and getattr(args, "decode_speculative_draft_model_path", None) is None
    ):
        scratch_dir = os.path.join(getattr(args, "output_dir", "./outputs"), "scratch_draft_model")
        os.makedirs(scratch_dir, exist_ok=True)
        logger.info(f"Auto-creating scratch draft checkpoint at {scratch_dir}")
        train_group.save_draft_model_for_serving(scratch_dir)
        args.decode_speculative_draft_model_path = scratch_dir
        logger.info(f"Set decode_speculative_draft_model_path = {scratch_dir}")


def _resolve_batch_size(args):
    """Derive dp_size, per_dp_rank_batch_size, dispatch_batch_size, and global_batch_size."""
    world_size = args.training_num_nodes * args.training_num_gpus_per_node
    if getattr(args, "attention_backend", None) == "usp":
        sp_size = getattr(args, "sp_ulysses_size", 1) * getattr(args, "sp_ring_size", 1)
        if sp_size <= 0:
            raise ValueError(f"USP requires positive sp_size, got {sp_size}")
        if world_size % sp_size != 0:
            raise ValueError(
                f"world_size ({world_size}) must be divisible by USP sp_size ({sp_size})"
            )
        dp_size = getattr(args, "dp_size", None) or (world_size // sp_size)
        if dp_size * sp_size != world_size:
            raise ValueError(
                f"dp_size ({dp_size}) * sp_size ({sp_size}) must equal world_size ({world_size})"
            )
        args.dp_size = dp_size
        args.sp_size = sp_size
        args.per_dp_rank_batch_size = 1
    else:
        dp_size = getattr(args, "dp_size", None) or world_size
        args.dp_size = dp_size
        sp_size = getattr(args, "sp_size", None)
        if sp_size is not None and sp_size != 1:
            raise NotImplementedError(
                f"Sequence parallel is not yet supported (got sp_size={sp_size})"
            )
        sp_size = sp_size or 1
        args.per_dp_rank_batch_size = args.micro_batch_size * sp_size

    accumulation_steps = getattr(args, "draft_accumulation_steps", 1)
    args.global_batch_size = args.per_dp_rank_batch_size * dp_size * accumulation_steps


def _validate_usp_args(args) -> None:
    if getattr(args, "attention_backend", None) != "usp":
        return

    sp_size = getattr(args, "sp_size", None)
    if sp_size is None:
        sp_size = getattr(args, "sp_ulysses_size", 1) * getattr(args, "sp_ring_size", 1)
    if sp_size <= 1:
        raise NotImplementedError(f"USP requires sp_size > 1, got {sp_size}")

    inference_engine_type = getattr(args, "inference_engine_type", "sgl")
    if inference_engine_type != "sgl":
        raise ValueError(
            f"USP currently only supports inference_engine_type=sgl, got {inference_engine_type}"
        )

    fsdp_strategy = getattr(args, "fsdp_strategy", "REPLICATE").upper()
    if fsdp_strategy != "REPLICATE":
        raise NotImplementedError(
            f"USP currently only supports fsdp_strategy=REPLICATE, got {fsdp_strategy}"
        )

    micro_batch_size = getattr(args, "micro_batch_size", 1)
    if micro_batch_size != 1:
        raise NotImplementedError(
            f"USP currently only supports micro_batch_size=1, got {micro_batch_size}"
        )


def _get_draft_model_config(args):
    """Resolve draft model config from args or auto-generate from target model."""

    draft_config_path = getattr(args, "draft_model_config", None)
    if draft_config_path is not None:
        return AutoDraftModelConfig.from_file(draft_config_path)

    config_dict = generate_draft_model_config(
        target_model_path=args.target_model_path,
        cache_dir=getattr(args, "model_download_dir", None),
    )
    return AutoDraftModelConfig.from_dict(config_dict)


def _validate_strict_online_replay(args) -> None:
    """Fail fast unless online sample production is deterministic and lossless.

    """

    if not getattr(args, "strict_online_replay", False):
        return

    errors = []
    if getattr(args, "train_with_decode", False):
        errors.append("training.train_with_decode must be false")
    if int(getattr(args, "max_concurrent_batches", 1)) != 1:
        errors.append("training.max_concurrent_batches must be 1")
    if getattr(args, "shuffle_dataset", True):
        errors.append("dataset.shuffle_dataset must be false")

    inference_gpus = int(getattr(args, "inference_num_gpus", 0))
    gpus_per_engine = int(getattr(args, "inference_num_gpus_per_engine", 0))
    if inference_gpus <= 0 or gpus_per_engine <= 0:
        errors.append("inference GPU counts must be positive")
    elif inference_gpus % gpus_per_engine != 0:
        errors.append("inference_num_gpus must be divisible by inference_num_gpus_per_engine")
    elif inference_gpus // gpus_per_engine != 1:
        errors.append("strict replay requires exactly one target inference engine")

    fingerprint = getattr(args, "dataset_fingerprint", None)
    if not isinstance(fingerprint, str) or not fingerprint.startswith("sha256:"):
        errors.append("dataset.dataset_fingerprint must be an explicit sha256:<digest>")
    elif re.fullmatch(r"sha256:[0-9a-fA-F]{64}", fingerprint) is None:
        errors.append("dataset.dataset_fingerprint must contain a 64-hex SHA-256 digest")
    resume_fingerprint = getattr(args, "resume_contract_fingerprint", None)
    if resume_fingerprint is not None and (
        not isinstance(resume_fingerprint, str)
        or re.fullmatch(r"sha256:[0-9a-fA-F]{64}", resume_fingerprint) is None
    ):
        errors.append(
            "training.resume_contract_fingerprint must be an explicit sha256:<digest>"
        )
    if getattr(args, "eval_data_path", None):
        eval_fingerprint = getattr(args, "eval_dataset_fingerprint", None)
        if (
            not isinstance(eval_fingerprint, str)
            or re.fullmatch(r"sha256:[0-9a-fA-F]{64}", eval_fingerprint) is None
        ):
            errors.append(
                "dataset.eval_dataset_fingerprint must be an explicit "
                "sha256:<digest> when eval_data_path is set"
            )

    inference_batch_size = int(getattr(args, "inference_batch_size", 0))
    global_batch_size = int(getattr(args, "global_batch_size", 0))
    if inference_batch_size <= 0:
        errors.append("inference.inference_batch_size must be positive")
    elif global_batch_size % inference_batch_size != 0:
        errors.append("global_batch_size must be divisible by inference.inference_batch_size")
    if int(getattr(args, "max_sample_pool_size", 0)) < global_batch_size:
        errors.append("inference.max_sample_pool_size must be at least global_batch_size")

    if errors:
        raise ValueError("strict online replay contract failed: " + "; ".join(errors))


def _get_draft_model_config(args):
    """Resolve draft model config from args or auto-generate from target model."""

    draft_config_path = getattr(args, "draft_model_config", None)
    if draft_config_path is not None:
        return AutoDraftModelConfig.from_file(draft_config_path)

    config_dict = generate_draft_model_config(
        target_model_path=args.target_model_path,
        cache_dir=getattr(args, "model_download_dir", None),
    )
    return AutoDraftModelConfig.from_dict(config_dict)


def _validate_and_configure_dflash(args, draft_model_config) -> None:
    """Validate DFlash-specific config and auto-set aux layer IDs.

    Called before dataset loading to fail fast on misconfigurations.
    """
    from torchspec.models.draft.dflash import (
        DFlashConfig,
        build_target_layer_ids,
        resolve_dflash_online_feature_plan,
    )
    from torchspec.models.draft.dflash2 import DFlash2Config
    from torchspec.models.draft.dspark import DSparkConfig

    if not isinstance(draft_model_config, DFlashConfig):
        return

    is_dflash2 = isinstance(draft_model_config, DFlash2Config)
    is_dspark = isinstance(draft_model_config, DSparkConfig)
    algo = "DFlash2" if is_dflash2 else "DSpark" if is_dspark else "DFlash"

    if is_dflash2 and getattr(args, "attention_backend", None) == "usp":
        raise ValueError("DFlash2 does not support training.attention_backend=usp.")

    engine_type = getattr(args, "inference_engine_type", "hf")
    if engine_type not in ("vllm", "sgl", "trtllm", "offline"):
        raise NotImplementedError(
            f"{algo} supports inference_engine_type in "
            f"('vllm', 'sgl', 'trtllm', 'offline'), got '{engine_type}'."
        )
    if getattr(args, "defer_tokenization", False) and not getattr(
        args, "train_with_decode", False
    ):
        raise NotImplementedError(
            f"{algo} supports defer_tokenization=True only with train_with_decode=True."
        )
    domain_anchored_token_moe = bool(
        getattr(draft_model_config, "domain_anchored_token_moe", False)
    )
    if domain_anchored_token_moe:
        request_only_end = int(getattr(args, "dflash_request_prior_only_end", 317))
        ramp_end = int(getattr(args, "dflash_token_residual_ramp_end", 476))
        if request_only_end < 0 or ramp_end <= request_only_end:
            raise ValueError(
                "domain_anchored_token_moe requires "
                "0 <= dflash_request_prior_only_end < dflash_token_residual_ramp_end"
            )
        if float(getattr(args, "dflash_router_balance_weight", 0.0)) != 0.0:
            raise ValueError("domain_anchored_token_moe disables the global uniform balance loss")
        if int(getattr(args, "num_domains", 1)) != 1:
            raise ValueError(
                "domain_anchored_token_moe uses predicted domain probabilities, not oracle "
                "domain labels; set training.num_domains=1"
            )
        for field_name in (
            "dflash_request_router_manifest",
            "dflash_request_router_manifest_sha256",
            "dflash_request_router_checkpoint",
            "dflash_request_router_checkpoint_sha256",
            "dflash_request_router_target_revision",
            "dflash_request_router_chat_template_sha256",
        ):
            if not getattr(args, field_name, None):
                raise ValueError(f"domain_anchored_token_moe requires training.{field_name}")
        from torchspec.models.draft.request_router import validate_request_router_provenance

        validate_request_router_provenance(
            args.dflash_request_router_target_revision,
            args.dflash_request_router_chat_template_sha256,
        )

    block_size = getattr(args, "dflash_block_size", 16)
    if is_dflash2 and block_size != draft_model_config.block_size:
        raise ValueError(
            "training.dflash_block_size must match dflash_config.block_size "
            f"({block_size} != {draft_model_config.block_size})."
        )
    min_loss = getattr(args, "min_loss_tokens", 0)
    if min_loss < 2 * block_size:
        raise ValueError(
            f"{algo} requires dataset.min_loss_tokens >= 2 * training.dflash_block_size "
            f"({min_loss} < {2 * block_size}). Set dataset.min_loss_tokens={2 * block_size}."
        )

    # Target features: decoder-layer outputs captured from the engine, plus the post-final-norm
    # state when a target layer id equals the number of target layers.
    target_layer_ids = getattr(draft_model_config, "target_layer_ids", None)
    target_num_hidden = getattr(draft_model_config, "target_num_hidden_layers", 36)
    if target_layer_ids is None:
        num_target = getattr(draft_model_config, "num_target_layers", 5)
        target_layer_ids = build_target_layer_ids(num_target, target_num_hidden)

    plan = resolve_dflash_online_feature_plan(target_layer_ids, target_num_hidden)
    configured_num_target = int(getattr(draft_model_config, "num_target_layers", 0) or 0)
    if configured_num_target != len(plan.feature_layer_ids):
        raise ValueError(
            "DFlash num_target_layers must match the target feature list: "
            f"num_target_layers={configured_num_target}, "
            f"target_layer_ids={list(plan.feature_layer_ids)}"
        )

    explicit_capture_ids = getattr(args, "aux_hidden_states_layers", None)
    if explicit_capture_ids and tuple(explicit_capture_ids) != plan.capture_layer_ids:
        raise ValueError(
            "inference.aux_hidden_states_layers must contain the unique online decoder "
            f"captures {list(plan.capture_layer_ids)} for DFlash feature contract "
            f"{list(plan.feature_layer_ids)}; got {list(explicit_capture_ids)}"
        )

    args.aux_hidden_states_layers = list(plan.capture_layer_ids)
    args.dflash_feature_layer_ids = list(plan.feature_layer_ids)
    args.dflash_final_hidden_layer_id = plan.final_hidden_layer_id
    args.dflash_num_target_layers = len(plan.feature_layer_ids)
    if plan.uses_last_hidden_states:
        args.store_last_hidden_states = True

    logger.info(
        "%s online feature plan: features=%s, captures=%s, use_last_hidden_states=%s",
        algo,
        list(plan.feature_layer_ids),
        list(plan.capture_layer_ids),
        plan.uses_last_hidden_states,
    )


def _train_async_no_generation(args):
    """Entry point for Eagle3 asynchronous training.

    Supports prefill-only mode (default) and decode mode (train_with_decode=True)
    with speculative decoding. Uses distributed Ray actors with placement groups.
    Engines store tensors in mooncake and return keys to AsyncInferenceManager.
    """
    if (
        getattr(args, "train_with_decode", False)
        and getattr(args, "inference_engine_type", "sgl") != "sgl"
    ):
        raise ValueError("train_with_decode=True requires inference_engine_type=sgl")

    if getattr(args, "inference_engine_type", None) == "offline":
        from torchspec.offline.dataset import (
            OfflineDataset,
            configure_offline_args,
        )

        offline_dataset = OfflineDataset(args.offline_data_path)
        configure_offline_args(offline_dataset, args)

    timer = _InitTimer()

    # [1] Create controller early (lightweight: only needs args + dp_size)
    with timer.phase("Create controller"):
        driver_node_id = ray.get_runtime_context().get_node_id()
        controller = AsyncTrainingController.options(
            runtime_env={"env_vars": get_torchspec_env_vars()},
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=driver_node_id, soft=False),
        ).remote(args, args.dp_size)

    # [1.5] Parse draft config + DFlash validation (before any async work)
    with timer.phase("Parse draft model config"):
        draft_model_config = _get_draft_model_config(args)
        args.draft_model_config_obj = draft_model_config

        _validate_and_configure_dflash(args, draft_model_config)

    # [2] Kick off dataset loading on controller (async — runs on actor while driver continues)
    timer.begin_async("Dataset loading")
    dataset_size_ref = controller.load_dataset.remote(args)
    eval_dataset_size_ref = controller.load_eval_dataset.remote(args)

    # [3] Do initialization that doesn't depend on dataset in parallel
    with timer.phase("Driver-side init"):
        roles = (
            {"training"}
            if getattr(args, "inference_engine_type", None) == "offline"
            else {"training", "inference"}
        )
        pgs = create_placement_groups(args, roles=roles)
        launch_mooncake_master(args)
        mooncake_config = build_mooncake_config(args)

    # [4] Wait for dataset sizes (small ints, unlike the old ray.put of the full dataset)
    dataset_size, eval_dataset_size = timer.wait(
        "Dataset loading", [dataset_size_ref, eval_dataset_size_ref]
    )
    logger.info(f"Dataset loaded on controller: {dataset_size} train, {eval_dataset_size} eval")

    # [5] Auto-calculate training steps (needs dataset_size)
    with timer.phase("Auto-calculate training steps"):
        auto_calculate_training_steps(args, dataset_size)
        validate_trajectory_export_config(args, num_steps=args.num_train_steps)

    # [6] Generate vocab mapping on controller if vocab pruning is enabled
    vocab_mapping = None
    draft_vocab_size = getattr(draft_model_config, "draft_vocab_size", None)
    vocab_size = draft_model_config.vocab_size
    if draft_vocab_size is not None and draft_vocab_size != vocab_size:
        with timer.phase("Vocab mapping"):
            if getattr(args, "keep_initial_vocab_mapping", False):
                logger.info(
                    "keep_initial_vocab_mapping=True: training against the mapping stored in the "
                    "loaded draft weights, so no mapping is computed for this dataset"
                )
            elif getattr(args, "inference_engine_type", None) == "offline":
                mapping_path = os.path.join(args.offline_data_path, "vocab_mapping.pt")
                if not os.path.isfile(mapping_path):
                    raise FileNotFoundError(
                        "Offline replay requires the vocabulary mapping produced during "
                        f"materialization: {mapping_path}"
                    )
                saved_mapping = torch.load(mapping_path, map_location="cpu", weights_only=True)
                vocab_mapping = (saved_mapping["d2t"], saved_mapping["t2d"])
            else:
                logger.info(
                    f"Computing vocab mapping on controller "
                    f"(target={vocab_size}, draft={draft_vocab_size})..."
                )
                vocab_mapping = ray.get(
                    controller.compute_vocab_mapping.remote(vocab_size, draft_vocab_size)
                )
            if vocab_mapping is not None:
                logger.info(
                    f"Generated vocab mapping: "
                    f"d2t={vocab_mapping[0].shape}, t2d={vocab_mapping[1].shape}"
                )

    # [7] Create training actors + inference engines (args now has num_train_steps)
    timer.begin_async("Actor initialization")
    with timer.phase("Allocate actors + dispatch init"):
        train_group = allocate_train_group(
            args=args,
            num_nodes=args.training_num_nodes,
            num_gpus_per_node=args.training_num_gpus_per_node,
            pg=pgs["training"],
            training_class=TrainerActor,
        )
        train_init_refs = train_group.async_init(
            args, role="training", mooncake_config=mooncake_config, with_ref=False
        )

        # Decode mode: create scratch draft checkpoint before inference engines
        # are prepared, since they need decode_speculative_draft_model_path on args.
        # This blocks on train actor init (FSDP gather), so inference engines are
        # dispatched after to maximize parallelism with the wait below.
        _maybe_create_scratch_draft(args, train_group)

        inference_engines, engine_init_refs = prepare_inference_engines(
            args, pgs["inference"], mooncake_config
        )

    # [8] Wait for all actor init to complete concurrently
    n_train = len(train_init_refs)
    logger.info(
        f"Waiting for {n_train} training actors and {len(engine_init_refs)} "
        f"inference engines to initialize in parallel..."
    )
    all_results = timer.wait("Actor initialization", train_init_refs + engine_init_refs)

    train_results = all_results[:n_train]
    assert len(set(train_results)) == 1
    logger.info(
        f"All {n_train} training actors and {len(engine_init_refs)} inference engines initialized"
    )

    if vocab_mapping is not None:
        train_group.set_vocab_buffers(*vocab_mapping)
        logger.info("Loaded vocab mapping into training actors")

    # [9] Setup async training with pre-created controller
    with timer.phase("Setup async training"):
        controller, inference_manager = setup_async_training_with_engines(
            args, train_group, mooncake_config, inference_engines, controller=controller
        )

    timer.log_summary()

    # [10] Run training loop (no ray.put needed — dataset lives on controller)
    run_training_loop(
        args,
        controller,
        inference_manager,
        train_group,
        inference_engines=inference_engines,
        dataset_size=dataset_size,
        eval_dataset_size=eval_dataset_size,
    )


def _finish_primary_tracking(args, exit_code: int) -> None:
    try:
        if (
            getattr(args, "use_wandb", False)
            and getattr(wandb_utils.wandb, "run", None) is not None
        ):
            wandb_utils.wandb.finish(exit_code=exit_code)
    finally:
        close_tb_writer()


def train_async_no_generation(args):
    try:
        init_tracking(args)
        result = _train_async_no_generation(args)
    except BaseException:
        try:
            _finish_primary_tracking(args, exit_code=1)
        except Exception as finish_exc:
            logger.warning(
                "Tracking finalization failed while preserving the training error: "
                f"{finish_exc}"
            )
        raise

    _finish_primary_tracking(args, exit_code=0)
    return result


if __name__ == "__main__":
    args = parse_config()
    train_async_no_generation(args)
