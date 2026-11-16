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

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful

from torchspec.models.draft.eagle4_moe import stack_latent_experts
from torchspec.models.draft.keymap import to_internal_keys
from torchspec.utils.logging import logger


class ModelState(Stateful):
    """Wrapper for model state only."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        model_state_dict, _ = get_state_dict(self.model, optimizers=[])
        return {"model": model_state_dict}

    def load_state_dict(self, state_dict):
        set_state_dict(
            self.model, optimizers=[], model_state_dict=state_dict["model"], optim_state_dict=None
        )


def _fp32_param_names(optimizer) -> list[str]:
    """Names for a ``BF16Optimizer``'s fp32 master copies, in ``fp32_params`` order."""
    return [name for name, param in optimizer.model.named_parameters() if param.requires_grad]


class OptimizerState(Stateful):
    """Wrapper for optimizer + fp32 master params."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self._is_bf16_optimizer = hasattr(optimizer, "sync_fp32_params_from_model")

    def state_dict(self):
        if self._is_bf16_optimizer:
            names = _fp32_param_names(self.optimizer)
            return {
                "optim": self.optimizer.state_dict(),
                # Keyed by name: which parameters are trainable can differ between the run
                # that saved and the run that loads.
                "fp32_params": {
                    name: param.data
                    for name, param in zip(names, self.optimizer.fp32_params, strict=True)
                },
            }
        _, optimizer_state_dict = get_state_dict(self.model, optimizers=[self.optimizer])
        return {"optim": optimizer_state_dict}

    def load_state_dict(self, state_dict):
        if self._is_bf16_optimizer:
            self.optimizer.load_state_dict(state_dict["optim"])
            saved = state_dict.get("fp32_params")
            if saved:
                names = _fp32_param_names(self.optimizer)
                missing = [name for name in names if name not in saved]
                if missing:
                    raise ValueError(
                        "Optimizer checkpoint does not cover every trainable parameter: "
                        f"{missing[:5]}{'...' if len(missing) > 5 else ''}. The saved run trained "
                        "a different parameter set (for example it froze the lm_head and this one "
                        "does not). Use training.continual_training=true to start a fresh "
                        "optimizer from those weights instead of resuming this one."
                    )
                with torch.no_grad():
                    for name, master in zip(names, self.optimizer.fp32_params, strict=True):
                        master.data.copy_(saved[name])
                logger.info("Restored fp32 master params from checkpoint")
            return
        set_state_dict(
            self.model,
            optimizers=[self.optimizer],
            model_state_dict=None,
            optim_state_dict=state_dict["optim"],
        )


class LRSchedulerState(Stateful):
    """Wrapper for LR scheduler state only."""

    def __init__(self, lr_scheduler):
        self.lr_scheduler = lr_scheduler

    def state_dict(self):
        return {"lr_scheduler": self.lr_scheduler.state_dict()}

    def load_state_dict(self, state_dict):
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])


def _materialize_adamw_state(optimizer: Any) -> None:
    """Create the tensor leaves DCP needs to load a fresh AdamW optimizer.

    """
    inner = getattr(optimizer, "optimizer", None)
    fp32_params = getattr(optimizer, "fp32_params", None)
    if not isinstance(inner, torch.optim.AdamW) or fp32_params is None:
        return

    group_by_param = {
        id(parameter): group for group in inner.param_groups for parameter in group["params"]
    }
    for parameter in fp32_params:
        state = inner.state[parameter]
        if state:
            continue
        group = group_by_param.get(id(parameter))
        if group is None:
            raise RuntimeError("FP32 master parameter is absent from AdamW param_groups")
        step_device = (
            parameter.device
            if group.get("capturable", False) or group.get("fused", False)
            else torch.device("cpu")
        )
        state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
        state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        if group.get("amsgrad", False):
            state["max_exp_avg_sq"] = torch.zeros_like(
                parameter,
                memory_format=torch.preserve_format,
            )


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse checkpoint metadata at {path}")
        return {}


def _write_checkpoint_metadata(path: Path, metadata: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    tmp_path.replace(path)


def resolve_initial_draft_checkpoint(path: str) -> Path:
    """Resolve ``model.initial_draft_model_path`` to the ``model.safetensors`` file it names.

    Either the file itself or the directory holding it is accepted; anything else is rejected
    rather than ignored, since a typo here would start a full training run from random weights.
    """
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "model.safetensors"
    if checkpoint_path.suffix != ".safetensors" or not checkpoint_path.is_file():
        raise ValueError(
            "initial_draft_model_path must be a serving-format model.safetensors file "
            f"(or the directory holding it), got {path!r}"
        )
    return checkpoint_path


@torch.no_grad()
def _upgrade_to_eagle4(tensors: dict, expected: dict) -> dict:
    """Initialize the EAGLE-4 parts a published EAGLE3 or EAGLE-4 draft does not carry."""
    # Latent MoE experts are served one key per expert; keys the model does not own keep their
    # serving names through the first to_internal_keys.
    tensors = to_internal_keys(stack_latent_experts(tensors), expected)

    # Pruned head: draft row i predicts target token i + d2t[i]; other rows keep the head the
    # trainer seeded from the target.
    if "d2t" in tensors and "d2t" not in expected:
        d2t = tensors.pop("d2t")
        tensors.pop("t2d", None)
        head = expected["lm_head.weight"].clone()
        head[torch.arange(len(d2t)) + d2t] = tensors["lm_head.weight"].to(head.dtype)
        tensors["lm_head.weight"] = head

    # Post-MLP norm starts as the final norm, as SGLang's EAGLE-4 loader does.
    if "midlayer.post_mlp_layernorm.weight" in expected:
        tensors.setdefault("midlayer.post_mlp_layernorm.weight", tensors["norm.weight"])

    # attn_norm: SVD-factor the stacked EAGLE3 q/k/v into eh_proj (2H -> H) and H-wide q/k/v.
    eh_proj = "midlayer.eh_proj.weight"
    if eh_proj in expected and eh_proj not in tensors:
        qkv = [f"midlayer.self_attn.{p}_proj.weight" for p in "qkv"]
        sizes = [tensors[k].shape[0] for k in qkv]
        u, s, vh = torch.linalg.svd(torch.cat([tensors[k] for k in qkv]).float(), False)
        rank = expected[eh_proj].shape[0]
        tensors[eh_proj] = vh[:rank]
        tensors.update(zip(qkv, (u[:, :rank] * s[:rank]).split(sizes)))
        tensors["midlayer.pre_attention_layernorm.weight"] = torch.ones(rank)

    # MoE: routed experts keep their no-op init (zero down projections) and a shared expert as
    # wide as the dense MLP takes it over. A latent MoE cannot reuse it and starts fresh.
    dense = [f"layers.0.mlp.{p}_proj.weight" for p in ("gate", "up", "down")]
    if "midlayer.mlp.gate.weight" in expected and dense[0] in tensors:
        mlp = {
            k.replace("layers.0.mlp.", "midlayer.mlp.shared_experts."): tensors.pop(k)
            for k in dense
        }
        tensors.update({k: v for k, v in expected.items() if k.startswith("midlayer.mlp.")})
        if all(k in expected and expected[k].shape == v.shape for k, v in mlp.items()):
            tensors.update(mlp)

    return tensors


def _load_initial_weights(
    draft_model: torch.nn.Module,
    path: str,
    *,
    upgrade_keys: set[str],
    allow_missing_embedding: bool,
    error_type: type[Exception] = RuntimeError,
    upgrade=None,
) -> Path:
    """Load shared weights strictly; new modules must be wholly absent or complete."""
    checkpoint_path = resolve_initial_draft_checkpoint(path)
    expected = draft_model.state_dict()
    with safe_open(checkpoint_path, framework="pt", device="cpu") as f:
        tensors = to_internal_keys({key: f.get_tensor(key) for key in f.keys()}, expected)
    if upgrade is not None:
        tensors = upgrade(tensors, expected)

    present_upgrade = upgrade_keys.intersection(tensors)
    if present_upgrade and present_upgrade != upgrade_keys:
        raise error_type(
            f"Incomplete {type(draft_model).__name__} upgrade weights: "
            f"missing={sorted(upgrade_keys - present_upgrade)}"
        )
    allowed_missing = {"embed_tokens.weight"} if allow_missing_embedding else set()
    if not present_upgrade:
        allowed_missing |= upgrade_keys
    missing = set(expected) - set(tensors) - allowed_missing
    unexpected = set(tensors) - set(expected)
    mismatched = {
        key for key in tensors.keys() & expected.keys() if tensors[key].shape != expected[key].shape
    }
    if missing or unexpected or mismatched:
        raise error_type(
            f"Incompatible initial {type(draft_model).__name__} checkpoint: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}, "
            f"shape_mismatch={sorted(mismatched)}"
        )
    # Validate before modifying the model. Retain only explicitly allowed initialization.
    retained = set(expected) - set(tensors)
    draft_model.load_state_dict({**expected, **tensors}, strict=True)
    logger.info(
        "Loaded %d initial draft tensors from %s; retained initialization for %s",
        len(tensors),
        checkpoint_path,
        sorted(retained),
    )
    return checkpoint_path


def load_initial_dflash_weights(draft_model: torch.nn.Module, path: str) -> Path:
    """Warm-start DFlash, DFlash2 or DSpark from a compatible published backbone.

    DFlash2 convolutions/selector or DSpark Markov/confidence heads may be wholly
    absent, retaining their constructor initialization. Partial additions and missing
    backbone weights are errors. The embedding is loaded separately from the target.
    """
    from torchspec.models.draft.dflash2 import DFlash2DraftModel
    from torchspec.models.draft.dspark import DSparkDraftModel

    extra = set()
    if isinstance(draft_model, DFlash2DraftModel):
        extra = {
            key
            for key in draft_model.state_dict()
            if ".attention_conv." in key
            or ".mlp_conv." in key
            or key.startswith("candidate_selector.")
        }
    elif isinstance(draft_model, DSparkDraftModel):
        extra = {
            key
            for key in draft_model.state_dict()
            if key.startswith(("markov_head.", "confidence_head."))
        }
    def drop_target_lm_head(tensors, expected):
        # SGLang exports of DFlash2 drafters carry a copy of the target's lm_head; training uses the target's own.
        if "lm_head.weight" not in expected:
            tensors.pop("lm_head.weight", None)
        return tensors

    return _load_initial_weights(
        draft_model,
        path,
        upgrade_keys=extra,
        allow_missing_embedding=True,
        error_type=ValueError,
        upgrade=drop_target_lm_head,
    )


def load_initial_draft_weights(draft_model: torch.nn.Module, path: str) -> Path:
    """Load published draft weights, including a compatible EAGLE3 -> 3.1 warm start.

    EAGLE's new per-input FC norms may be wholly absent; their unit-scale constructor
    initialization is retained. Post-norm feedback is selected by config.norm_output
    and adds no weights. This changes computation, so it is a training initialization,
    not an output-preserving conversion. Head and vocabulary mappings remain strict.
    The frozen EAGLE embedding may be absent because the trainer loads it from target.
    This path does not restore optimizer or scheduler state.
    """
    from torchspec.models.draft.base import Eagle3DraftModel

    is_eagle = isinstance(draft_model, Eagle3DraftModel)
    extra = {key for key in draft_model.state_dict() if is_eagle and key.startswith("fc_norm.")}
    is_eagle4 = "LlamaForCausalLMEagle4" in (draft_model.config.architectures or ())
    return _load_initial_weights(
        draft_model,
        path,
        upgrade_keys=extra,
        allow_missing_embedding=is_eagle,
        upgrade=_upgrade_to_eagle4 if is_eagle4 else None,
    )


def _rank_rng_path(checkpoint_dir: Path, rank: int) -> Path:
    return checkpoint_dir / f"rng_rank_{rank:05d}.pt"


def _rank_state_fingerprint_path(checkpoint_dir: Path, rank: int) -> Path:
    return checkpoint_dir / f"state_fingerprint_rank_{rank:05d}.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp_path.replace(path)


def _tensor_fingerprint(
    tensor: torch.Tensor,
    *,
    max_elements: int | None,
) -> dict[str, Any]:
    """Hash a tensor without materializing a full model-sized CPU copy.

    """

    global_shape = list(tensor.shape)
    if hasattr(tensor, "to_local"):
        tensor = tensor.to_local()
    local = tensor.detach().reshape(-1)
    numel = local.numel()
    sampled = max_elements is not None and numel > max_elements
    if sampled:
        if max_elements < 2:
            raise ValueError("max_elements must be at least 2")
        indices = (
            torch.arange(max_elements, device=local.device, dtype=torch.int64)
            * (numel - 1)
            // (max_elements - 1)
        )
        local = local.index_select(0, indices)
    raw = local.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return {
        "dtype": str(tensor.dtype),
        "global_shape": global_shape,
        "local_shape": list(tensor.shape),
        "numel": numel,
        "sampled_elements": local.numel(),
        "sampled": sampled,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _component_fingerprint(
    value: Any,
    *,
    max_tensor_elements: int | None = 8192,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    stats = {"tensor_count": 0, "sampled_tensor_count": 0}

    def update(item: Any, path: str) -> None:
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        if isinstance(item, torch.Tensor):
            tensor_result = _tensor_fingerprint(item, max_elements=max_tensor_elements)
            stats["tensor_count"] += 1
            stats["sampled_tensor_count"] += int(tensor_result["sampled"])
            digest.update(b"tensor\0")
            digest.update(
                json.dumps(tensor_result, sort_keys=True, separators=(",", ":")).encode("utf-8")
            )
            return
        if isinstance(item, np.ndarray):
            digest.update(b"numpy\0")
            digest.update(str(item.dtype).encode("utf-8"))
            digest.update(json.dumps(list(item.shape)).encode("utf-8"))
            digest.update(item.tobytes(order="C"))
            return
        if isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                update(key, f"{path}.key")
                update(item[key], f"{path}[{key!r}]")
            return
        if isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("utf-8") + b"\0")
            for index, child in enumerate(item):
                update(child, f"{path}[{index}]")
            return
        if isinstance(item, (set, frozenset)):
            digest.update(type(item).__name__.encode("utf-8") + b"\0")
            for index, child in enumerate(sorted(item, key=repr)):
                update(child, f"{path}[{index}]")
            return
        if isinstance(item, bytes):
            digest.update(b"bytes\0")
            digest.update(item)
            return
        if item is None or isinstance(item, (bool, int, float, str)):
            digest.update(b"scalar\0")
            digest.update(
                json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                    "utf-8"
                )
            )
            return
        digest.update(b"repr\0")
        digest.update(f"{type(item).__module__}.{type(item).__qualname__}:{item!r}".encode("utf-8"))

    update(value, "root")
    return {"sha256": digest.hexdigest(), **stats}


def _resume_state_fingerprint(
    actor: Any,
    *,
    rank_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if rank_state is None:
        rank_state = _capture_rank_state(actor)

    model_tensors = {
        **{f"parameter:{name}": value for name, value in actor.model.named_parameters()},
        **{f"buffer:{name}": value for name, value in actor.model.named_buffers()},
    }
    optimizer_state: dict[str, Any] = {}
    if getattr(actor, "optimizer", None) is not None:
        optimizer_state["state_dict"] = actor.optimizer.state_dict()
        if hasattr(actor.optimizer, "fp32_params"):
            optimizer_state["fp32_params"] = actor.optimizer.fp32_params
    scheduler_state = (
        actor.lr_scheduler.state_dict()
        if getattr(actor, "lr_scheduler", None) is not None
        else None
    )
    rng_state = {key: value for key, value in rank_state.items() if key != "data"}

    return {
        "schema_version": 1,
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "global_step": int(getattr(actor, "global_step", 0)),
        "sampling": {
            "state_max_elements_per_tensor": 8192,
            "online_batch_max_elements_per_tensor": None,
        },
        "components": {
            "model": _component_fingerprint(model_tensors),
            "optimizer": _component_fingerprint(optimizer_state),
            "scheduler": _component_fingerprint(scheduler_state),
            "data": _component_fingerprint(rank_state.get("data")),
            "rng": _component_fingerprint(rng_state),
        },
    }


def write_post_split_batch_fingerprint(
    actor: Any,
    batch: dict[str, Any],
    *,
    split_step: int,
) -> Path:

    fields = {
        key: batch.get(key)
        for key in ("input_ids", "hidden_states", "last_hidden_states", "loss_mask")
    }
    payload = {
        "schema_version": 1,
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "global_step_before_update": int(getattr(actor, "global_step", 0)),
        "split_step": int(split_step),
        "components": {
            key: _component_fingerprint(value, max_tensor_elements=None)
            for key, value in fields.items()
        },
    }
    output_path = (
        Path(actor.args.output_dir)
        / "evidence"
        / f"post_split_batch_rank_{dist.get_rank():05d}.json"
    )
    _atomic_write_json(output_path, payload)
    return output_path


def _capture_rank_state(actor: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(torch.cuda.current_device())
    capture_data_state = getattr(actor, "checkpoint_data_state", None)
    if callable(capture_data_state):
        data_state = capture_data_state()
        if data_state is not None:
            state["data"] = data_state
    return state


def _restore_rank_state(actor: Any, state: dict[str, Any]) -> None:
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if torch.cuda.is_available() and "cuda" in state:
        cuda_state = state["cuda"]
        if isinstance(cuda_state, (list, tuple)):
            torch.cuda.set_rng_state_all(cuda_state)
        else:
            torch.cuda.set_rng_state(cuda_state, device=torch.cuda.current_device())
    if "data" in state:
        restore_data_state = getattr(actor, "restore_checkpoint_data_state", None)
        if not callable(restore_data_state):
            raise RuntimeError(
                "Checkpoint contains data-loader state, but the trainer does not "
                "implement restore_checkpoint_data_state()."
            )
        restore_data_state(state["data"])


def _validate_resume_metadata(metadata: dict[str, Any], *, current_world_size: int) -> None:
    saved_world_size = metadata.get("world_size")
    if saved_world_size is not None and int(saved_world_size) != current_world_size:
        raise RuntimeError(
            "Checkpoint world_size mismatch: "
            f"saved={saved_world_size}, current={current_world_size}. "
            "Exact resume requires the same distributed topology."
        )


def resolve_resume_model_dir(args: Any) -> Path | None:
    """Model directory ``training.load_path`` resolves to, or None if there is nothing to resume.

    Resolution is deliberately soft so a run can point at an output directory that has no
    checkpoint yet, but callers that need weights to actually arrive must check the result
    rather than the path string. With ``training.strict_resume`` every missing piece is an error.
    """
    strict_resume = bool(getattr(args, "strict_resume", False))
    if strict_resume and getattr(args, "continual_training", False):
        raise ValueError("strict_resume and continual_training are mutually exclusive")

    load_root = getattr(args, "load_path", None)
    if load_root is None:
        if strict_resume:
            raise RuntimeError("strict_resume=True requires training.load_path")
        return None

    root_path = Path(load_root).expanduser()
    if not root_path.exists():
        if strict_resume:
            raise FileNotFoundError(f"Checkpoint directory {root_path} not found")
        logger.info(f"Checkpoint directory {root_path} not found; skipping load.")
        return None

    target_step = getattr(args, "ckpt_step", None)
    if target_step is None:
        tracker_file = root_path / "latest_checkpointed_iteration.txt"
        if not tracker_file.exists():
            if strict_resume:
                raise FileNotFoundError(f"Checkpoint tracker {tracker_file} not found")
            logger.info(f"No tracker file at {tracker_file}; skipping load.")
            return None
        target_step = int(tracker_file.read_text().strip())

    model_dir = root_path / f"iter_{target_step:07d}" / "model"
    if not model_dir.exists():
        if strict_resume:
            raise FileNotFoundError(f"Model checkpoint {model_dir} not found")
        logger.info(f"Model checkpoint {model_dir} not found; skipping load.")
        return None
    return model_dir


def load(actor: Any) -> dict[str, Any] | None:
    """Load checkpoint from disk.

    Model weights and optimizer state live in separate directories. A resume requires both:
    restoring weights without the matching optimizer state would leave the fp32 masters stale.
    Use training.continual_training=true to start from the weights alone. The LR scheduler
    state is optional: without it the configured schedule starts at the resumed step.
    """
    model_dir = resolve_resume_model_dir(actor.args)
    if model_dir is None:
        return None

    strict_resume = bool(getattr(actor.args, "strict_resume", False))
    continual_training = getattr(actor.args, "continual_training", False)
    checkpoint_dir = model_dir.parent
    target_step = int(checkpoint_dir.name.removeprefix("iter_"))
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"
    metadata = _read_checkpoint_metadata(checkpoint_dir / "meta.json")
    if strict_resume and not metadata:
        raise RuntimeError(
            f"Checkpoint metadata {checkpoint_dir / 'meta.json'} is missing or invalid"
        )
    if strict_resume:
        _validate_resume_metadata(metadata, current_world_size=dist.get_world_size())

    # Load model weights (always)
    model_state = ModelState(actor.model)
    state_dict = {"model_state": model_state}

    try:
        dcp.load(state_dict=state_dict, checkpoint_id=str(model_dir))
        logger.info(f"Loaded model from {model_dir}")
    except Exception as e:
        # A model directory that exists but does not load is a broken resume, not a fresh start.
        raise RuntimeError(f"Failed to load model from {model_dir}") from e

    # Keep optimizer/LR state out of continual training so it starts fresh.
    load_optimizer = not continual_training and hasattr(actor, "optimizer")
    if load_optimizer and optimizer_dir.exists():
        _materialize_adamw_state(actor.optimizer)
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        optim_state_dict = {"optim_state": optimizer_state}
        try:
            dcp.load(state_dict=optim_state_dict, checkpoint_id=str(optimizer_dir))
            logger.info(f"Loaded optimizer from {optimizer_dir}")
        except Exception as e:
            # The model is already restored but the fp32 masters still hold their pre-load
            # values, and the first step would copy those back over the loaded weights.
            raise RuntimeError(
                f"Failed to load optimizer from {optimizer_dir}: {e}. The model weights were "
                "restored, so continuing would let stale fp32 master params overwrite them on "
                "the first optimizer step. Set training.continual_training=true to start a "
                "fresh optimizer from these weights."
            ) from e
    elif load_optimizer:
        raise RuntimeError(
            f"No optimizer checkpoint at {optimizer_dir}. Resuming without it would leave the "
            "fp32 master params holding their pre-load values, which the first optimizer step "
            "would copy over the restored weights. Set training.continual_training=true to "
            "start a fresh optimizer from these weights."
        )

    # Load LR scheduler state (optional)
    load_lr_scheduler = (
        not continual_training and hasattr(actor, "lr_scheduler") and lr_scheduler_dir.exists()
    )
    if load_lr_scheduler:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        try:
            dcp.load(state_dict=lr_scheduler_state_dict, checkpoint_id=str(lr_scheduler_dir))
            logger.info(f"Loaded LR scheduler from {lr_scheduler_dir}")
        except Exception as e:
            raise RuntimeError(f"Failed to load LR scheduler from {lr_scheduler_dir}") from e
    elif hasattr(actor, "lr_scheduler"):
        if strict_resume:
            raise FileNotFoundError(f"LR scheduler checkpoint {lr_scheduler_dir} not found")
        logger.info(
            f"LR scheduler checkpoint not found at {lr_scheduler_dir}, skipping LR scheduler load."
        )

    rng_state = None
    rank = dist.get_rank()
    rng_path = _rank_rng_path(checkpoint_dir, rank)
    if not rng_path.exists() and not strict_resume:
        rng_path = checkpoint_dir / "rng.pt"
    if rng_path.exists():
        rng_state = torch.load(rng_path, map_location="cpu", weights_only=False)
    elif strict_resume:
        raise FileNotFoundError(f"Per-rank RNG checkpoint {rng_path} not found")

    return {
        "rng": rng_state,
        "metadata": metadata,
        "iteration": target_step,
        "checkpoint_dir": checkpoint_dir,
        "optimizer_dir": optimizer_dir,
    }


def _restore_fp32_master_params(actor: Any, optim_dir: Path) -> None:
    """Sync BF16Optimizer's fp32 master params after model-only checkpoint load.

    When optimizer state is skipped for continual training, the fp32 master copies
    still hold pre-checkpoint (random init) values.  The first optimizer step
    would copy these back to the model, overwriting the loaded weights.

    Strategy: temporarily load the optimizer checkpoint to recover the fp32 master
    params, then restore the freshly configured param_groups and clear Adam state
    so continual training still uses the new optimizer hyperparameters. Falls
    back to copying from the bf16 model weights if the optimizer checkpoint is
    unavailable.
    """
    opt = actor.optimizer
    if not hasattr(opt, "fp32_params"):
        return

    if optim_dir.exists() and (optim_dir / ".metadata").exists():
        try:
            fresh_param_groups = [
                {key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
                for group in opt.optimizer.param_groups
            ]
            optim_state = OptimizerState(actor.model, opt)
            optim_sd = {"optim_state": optim_state}
            dcp.load(state_dict=optim_sd, checkpoint_id=str(optim_dir))
            for group, fresh_group in zip(opt.optimizer.param_groups, fresh_param_groups):
                params = group["params"]
                group.clear()
                group.update(copy.deepcopy(fresh_group))
                group["params"] = params
            opt.optimizer.state.clear()
            logger.info(f"Loaded fp32 master params from {optim_dir}")
            return
        except Exception as e:
            logger.warning(f"Failed to load fp32 params from optimizer checkpoint: {e}")

    if hasattr(opt, "sync_fp32_params_from_model"):
        opt.sync_fp32_params_from_model()
        logger.info("Synced optimizer fp32 master params from bf16 model weights (lossy)")


def finalize_load(actor: Any, checkpoint_payload: dict[str, Any] | None) -> None:
    if checkpoint_payload is None:
        dist.barrier()
        return

    continual_training = getattr(actor.args, "continual_training", False)
    strict_resume = bool(getattr(actor.args, "strict_resume", False))

    metadata = checkpoint_payload.get("metadata") or {}
    if metadata and not continual_training:
        _validate_resume_metadata(metadata, current_world_size=dist.get_world_size())

    if checkpoint_payload.get("rng") is not None and not continual_training:
        _restore_rank_state(actor, checkpoint_payload["rng"])

    iteration = checkpoint_payload.get("iteration")
    if metadata and not continual_training:
        actor.global_step = int(metadata.get("global_step", actor.global_step))
        next_step = metadata.get("next_step") or metadata.get("next_inference_id")
        if next_step is not None:
            actor.args.start_step = next_step
    elif iteration is not None and not continual_training:
        if getattr(actor.args, "start_step", None) is None:
            actor.args.start_step = iteration

    if continual_training and hasattr(actor, "optimizer"):
        _restore_fp32_master_params(actor, checkpoint_payload["optimizer_dir"])

    torch.cuda.synchronize()
    if strict_resume:
        rank = dist.get_rank()
        checkpoint_dir = Path(checkpoint_payload["checkpoint_dir"])
        saved_path = _rank_state_fingerprint_path(checkpoint_dir, rank)
        if not saved_path.exists():
            raise FileNotFoundError(
                f"strict_resume checkpoint has no state fingerprint for rank {rank}: {saved_path}"
            )
        saved = json.loads(saved_path.read_text())
        restored = _resume_state_fingerprint(actor)
        restored["source_checkpoint_fingerprint"] = str(saved_path)
        restored["matches_checkpoint"] = (
            restored["global_step"] == saved.get("global_step")
            and restored["world_size"] == saved.get("world_size")
            and restored["components"] == saved.get("components")
        )
        output_path = (
            Path(actor.args.output_dir)
            / "evidence"
            / f"restored_state_fingerprint_rank_{rank:05d}.json"
        )
        _atomic_write_json(output_path, restored)
        if not restored["matches_checkpoint"]:
            raise RuntimeError(
                f"strict_resume restored-state fingerprint mismatch on rank {rank}; "
                f"evidence={output_path}"
            )
    dist.barrier()


def save(actor: Any, step: int) -> None:
    """Save checkpoint to disk.

    Saves model weights and optimizer state to separate directories.
    This allows loading weights without optimizer or deleting optimizer before loading.

    """
    torch.cuda.synchronize()

    base_dir = Path(actor.args.checkpoint_dir).expanduser()
    step_id = step
    checkpoint_dir = base_dir / f"iter_{step_id:07d}"
    model_dir = checkpoint_dir / "model"
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"

    if dist.get_rank() == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        optimizer_dir.mkdir(parents=True, exist_ok=True)
        lr_scheduler_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    # Save model weights
    model_state = ModelState(actor.model)
    state_dict = {"model_state": model_state}
    dcp.save(state_dict, checkpoint_id=str(model_dir))

    if hasattr(actor, "optimizer") and actor.optimizer is not None:
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        optim_state_dict = {"optim_state": optimizer_state}
        dcp.save(optim_state_dict, checkpoint_id=str(optimizer_dir))

    if hasattr(actor, "lr_scheduler") and actor.lr_scheduler is not None:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        dcp.save(lr_scheduler_state_dict, checkpoint_id=str(lr_scheduler_dir))

    rank = dist.get_rank()
    rng_path = _rank_rng_path(checkpoint_dir, rank)
    rng_tmp_path = rng_path.with_suffix(rng_path.suffix + ".tmp")
    rank_state = _capture_rank_state(actor)
    torch.save(rank_state, rng_tmp_path)
    rng_tmp_path.replace(rng_path)
    state_fingerprint = _resume_state_fingerprint(actor, rank_state=rank_state)
    _atomic_write_json(
        _rank_state_fingerprint_path(checkpoint_dir, rank),
        state_fingerprint,
    )
    dist.barrier()

    if rank == 0:
        metadata = {
            "iteration": step_id,
            "step": step,
            "inference_id": step,  # compat: old checkpoints use this key
            "next_step": step,
            "next_inference_id": step,
            "global_step": actor.global_step,
            "world_size": dist.get_world_size(),
            "timestamp": time.time(),
        }
        _write_checkpoint_metadata(checkpoint_dir / "meta.json", metadata)

        tracker_file = base_dir / "latest_checkpointed_iteration.txt"
        tracker_file.write_text(str(step_id))
        logger.info(f"Saved checkpoint to {checkpoint_dir}")

    dist.barrier()
