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

from collections.abc import Mapping
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchspec.training.lr_scheduler import LRSchedulerWithWarmup
from torchspec.utils.logging import print_on_rank0


def _copy_tensors_(destinations, sources):
    has_dtensor = any(isinstance(tensor, DTensor) for tensor in destinations) or any(
        isinstance(tensor, DTensor) for tensor in sources
    )
    if has_dtensor:
        for destination, source in zip(destinations, sources, strict=True):
            destination.copy_(source)
        return
    torch._foreach_copy_(destinations, sources)


class BF16Optimizer:
    def __init__(
        self,
        model,
        lr,
        weight_decay=0.0,
        max_grad_norm=0.5,
        total_steps=800_000,
        warmup_ratio=0.015,
        decay_style="cosine",
        min_lr=0.0,
        wsd_decay_steps=None,
        wsd_decay_style=None,
        parameter_groups: Optional[Mapping[str, Any]] = None,
    ):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.max_grad_norm = max_grad_norm
        self.fp32_params = [p.detach().clone().to(torch.float32) for p in self.model_params]
        self.fp32_grads = [torch.zeros_like(mp) for mp in self.fp32_params]
        for mp in self.fp32_params:
            mp.requires_grad = True

        optimizer_params = self.fp32_params
        if parameter_groups:
            model_param_ids = {id(parameter) for parameter in self.model_params}
            grouped_param_ids: dict[int, str] = {}
            normalized_groups: dict[str, dict[str, Any]] = {}
            for group_name, group_spec in parameter_groups.items():
                if not group_name or group_name == "default":
                    raise ValueError(
                        "named optimizer groups must have a non-empty name other than 'default'"
                    )
                if isinstance(group_spec, Mapping):
                    if "params" not in group_spec:
                        raise ValueError(
                            f"optimizer group {group_name!r} must define 'params'"
                        )
                    parameters = group_spec["params"]
                    multiplier = group_spec.get(
                        "lr_multiplier",
                        group_spec.get("multiplier", 1.0),
                    )
                    update_start_step = group_spec.get("update_start_step", 0)
                else:
                    try:
                        parameters, multiplier = group_spec
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"optimizer group {group_name!r} must be either "
                            "(parameters, lr_multiplier) or a mapping with "
                            "'params', optional 'lr_multiplier', and optional "
                            "'update_start_step'"
                        ) from exc
                    update_start_step = 0
                multiplier = float(multiplier)
                if multiplier <= 0:
                    raise ValueError(
                        f"optimizer group {group_name!r} must have a positive LR multiplier"
                    )
                update_start_step = int(update_start_step)
                if update_start_step < 0:
                    raise ValueError(
                        f"optimizer group {group_name!r} update_start_step must be non-negative"
                    )
                normalized_groups[group_name] = {
                    "multiplier": multiplier,
                    "update_start_step": update_start_step,
                }
                for parameter in parameters:
                    parameter_id = id(parameter)
                    if parameter_id not in model_param_ids:
                        raise ValueError(
                            f"optimizer group {group_name!r} contains a parameter "
                            "that is not a trainable model parameter"
                        )
                    if parameter_id in grouped_param_ids:
                        previous_name = grouped_param_ids[parameter_id]
                        raise ValueError(
                            f"a parameter appears in optimizer groups "
                            f"{previous_name!r} and {group_name!r}"
                        )
                    grouped_param_ids[parameter_id] = group_name

            grouped_master_params: dict[str, list[torch.Tensor]] = {
                group_name: [] for group_name in normalized_groups
            }
            default_master_params = []
            for parameter, master_parameter in zip(self.model_params, self.fp32_params):
                assignment = grouped_param_ids.get(id(parameter))
                if assignment is None:
                    default_master_params.append(master_parameter)
                else:
                    grouped_master_params[assignment].append(master_parameter)

            optimizer_params = []
            if default_master_params:
                optimizer_params.append(
                    {
                        "name": "default",
                        "params": default_master_params,
                        "lr": lr,
                        "max_lr": lr,
                        "min_lr": min_lr,
                        "update_start_step": 0,
                    }
                )
            for group_name, master_parameters in grouped_master_params.items():
                if not master_parameters:
                    raise ValueError(f"optimizer group {group_name!r} is empty")
                group_config = normalized_groups[group_name]
                multiplier = group_config["multiplier"]
                optimizer_params.append(
                    {
                        "name": group_name,
                        "params": master_parameters,
                        "lr": lr * multiplier,
                        "max_lr": lr * multiplier,
                        "min_lr": min_lr * multiplier,
                        "lr_multiplier": multiplier,
                        "update_start_step": group_config["update_start_step"],
                    }
                )

        self.optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=lr,
            weight_decay=weight_decay,
            fused=True,
        )
        if not getattr(self.optimizer, "_step_supports_amp_scaling", False):
            raise RuntimeError(
                "BF16Optimizer requires fused AdamW with device-side found_inf support"
            )
        self.scheduler = LRSchedulerWithWarmup(
            self.optimizer,
            max_lr=lr,
            total_steps=total_steps,
            warmup_steps=int(warmup_ratio * total_steps),
            decay_style=decay_style,
            min_lr=min_lr,
            wsd_decay_steps=wsd_decay_steps,
            wsd_decay_style=wsd_decay_style,
        )

    def step(self, closure=None):
        """Perform optimizer step with gradient clipping.

        Args:
            closure: Ignored, for compatibility with PyTorch optimizer interface.

        Returns:
            grad_norm: The gradient norm before clipping (for logging).
        """
        current_schedule_step = self.scheduler.last_epoch
        inactive_master_param_ids = {
            id(parameter)
            for group in self.optimizer.param_groups
            if current_schedule_step < int(group.get("update_start_step", 0))
            for parameter in group["params"]
        }

        with torch.no_grad():
            grad_destinations = []
            grad_sources = []
            for p, mp, g in zip(self.model_params, self.fp32_params, self.fp32_grads):
                if id(mp) in inactive_master_param_ids:
                    mp.grad = None
                    continue
                if p.grad is not None:
                    grad_destinations.append(g)
                    grad_sources.append(p.grad)
                    mp.grad = g
                else:
                    mp.grad = None
            if grad_destinations:
                _copy_tensors_(grad_destinations, grad_sources)

        grad_norm = torch.nn.utils.clip_grad_norm_(self.fp32_params, self.max_grad_norm)

        # Fused AdamW consumes this device scalar through the same path used by
        # GradScaler. A nonzero value skips parameter, moment, weight-decay, and
        # optimizer-step updates without synchronizing the CUDA scalar to Python.
        found_inf = (~torch.isfinite(grad_norm)).to(dtype=torch.float32)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            # A sharded rank may be the only one that observes a nonfinite
            # gradient. All training ranks must make the same update decision.
            collective_found_inf = (
                found_inf.to_local() if isinstance(found_inf, DTensor) else found_inf
            )
            dist.all_reduce(collective_found_inf, op=dist.ReduceOp.MAX)
        self.optimizer.found_inf = found_inf
        self.optimizer.step()

        self.optimizer.zero_grad()
        self.scheduler.step()
        with torch.no_grad():
            _copy_tensors_(self.model_params, self.fp32_params)
            for p in self.model_params:
                p.grad = None

        return grad_norm

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
        print_on_rank0("Successfully loaded optimizer state_dict.")

    def sync_fp32_params_from_model(self):
        """Reinitialize fp32_params from model params. Call after loading model checkpoint."""
        with torch.no_grad():
            _copy_tensors_(self.fp32_params, self.model_params)

    def state_dict(self):
        return self.optimizer.state_dict()

    def get_learning_rate(self, group_name: Optional[str] = None):
        if group_name is None:
            return self.optimizer.param_groups[0]["lr"]
        for group in self.optimizer.param_groups:
            if group.get("name") == group_name:
                return group["lr"]
        raise KeyError(f"optimizer parameter group {group_name!r} does not exist")

    @property
    def state(self):
        return self.optimizer.state

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @property
    def lr_scheduler(self):
        return self.scheduler
