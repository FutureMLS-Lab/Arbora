
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch
import torch.nn as nn

REQUEST_ROUTER_FORMAT = "dflash-frozen-domain-classifier"
REQUEST_ROUTER_TARGET_LAYERS = (1, 9, 17, 25, 33)
REQUEST_ROUTER_POOLING = ("mean", "max", "last")
REQUEST_ROUTER_DOMAIN_ORDER = (
    "code",
    "creative_writing",
    "factual_qa",
    "general",
    "math",
)
REQUEST_ROUTER_FEATURE_DIM = 61_440
REQUEST_ROUTER_STD_FLOOR = 1e-6
REQUEST_ROUTER_CLAMP = (-10.0, 10.0)

RequestRouterHeadType = Literal["linear", "mlp"]


class RequestRouterOutput(NamedTuple):

    logits: torch.Tensor
    probabilities: torch.Tensor
    prompt_mask: torch.Tensor


@dataclass(frozen=True)
class RequestRouterManifest:

    path: Path
    sha256: str
    checkpoint_path: Path
    checkpoint_sha256: str
    target_revision: str
    chat_template_sha256: str
    target_layers: tuple[int, ...]
    pooling: tuple[str, ...]
    feature_dimension: int
    feature_contract_sha256: str
    head_type: RequestRouterHeadType
    head_hidden_dimension: int | None
    temperature: float
    domain_order: tuple[str, ...]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_sha256(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a SHA256 string")
    digest = value.removeprefix("sha256:")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(
            f"{field} must be a SHA256 value with 64 lower-case hexadecimal characters"
        )
    return digest


def validate_request_router_provenance(
    target_revision: Any,
    chat_template_sha256: Any,
) -> tuple[str, str]:

    if not isinstance(target_revision, str) or (
        len(target_revision) != 40
        or any(character not in "0123456789abcdef" for character in target_revision)
    ):
        raise ValueError(
            "training.dflash_request_router_target_revision must be an exact "
            "40-character lowercase Git revision"
        )
    chat_template_digest = _normalise_sha256(
        chat_template_sha256,
        field="training.dflash_request_router_chat_template_sha256",
    )
    return target_revision, chat_template_digest


def request_router_feature_contract(
    *,
    target_layers: Sequence[int] = REQUEST_ROUTER_TARGET_LAYERS,
    pooling: Sequence[str] = REQUEST_ROUTER_POOLING,
    feature_dimension: int = REQUEST_ROUTER_FEATURE_DIM,
    std_floor: float = REQUEST_ROUTER_STD_FLOOR,
    clamp: tuple[float, float] = REQUEST_ROUTER_CLAMP,
) -> dict[str, Any]:

    return {
        "dtype": "float32",
        "feature_dimension": int(feature_dimension),
        "pooling": list(pooling),
        "prompt_mask": (
            "attention_mask AND position < first_position(loss_mask == 1)"
        ),
        "standardization": {
            "clamp": [float(clamp[0]), float(clamp[1])],
            "fit_split": "train",
            "std_floor": float(std_floor),
        },
        "target_layers": [int(layer) for layer in target_layers],
    }


def request_router_feature_contract_sha256(
    *,
    target_layers: Sequence[int] = REQUEST_ROUTER_TARGET_LAYERS,
    pooling: Sequence[str] = REQUEST_ROUTER_POOLING,
    feature_dimension: int = REQUEST_ROUTER_FEATURE_DIM,
    std_floor: float = REQUEST_ROUTER_STD_FLOOR,
    clamp: tuple[float, float] = REQUEST_ROUTER_CLAMP,
) -> str:

    encoded = json.dumps(
        request_router_feature_contract(
            target_layers=target_layers,
            pooling=pooling,
            feature_dimension=feature_dimension,
            std_floor=std_floor,
            clamp=clamp,
        ),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def prompt_prefix_mask(
    attention_mask: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:

    if attention_mask.ndim != 2 or loss_mask.ndim != 2:
        raise ValueError(
            "attention_mask and loss_mask must both have shape [batch, sequence]"
        )
    if attention_mask.shape != loss_mask.shape:
        raise ValueError(
            "attention_mask and loss_mask must have identical shapes, got "
            f"{tuple(attention_mask.shape)} and {tuple(loss_mask.shape)}"
        )
    if attention_mask.device != loss_mask.device:
        raise ValueError("attention_mask and loss_mask must be on the same device")

    attended = attention_mask.to(dtype=torch.bool)
    supervised = loss_mask == 1
    has_supervised_token = supervised.any(dim=1)
    if not bool(has_supervised_token.all().item()):
        bad_rows = (~has_supervised_token).nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"every request must contain a loss_mask == 1 token; bad rows={bad_rows}")

    first_supervised = supervised.to(dtype=torch.int64).argmax(dim=1)
    positions = torch.arange(
        attention_mask.shape[1],
        device=attention_mask.device,
        dtype=first_supervised.dtype,
    )
    prompt = attended & (positions.unsqueeze(0) < first_supervised.unsqueeze(1))
    has_prompt_token = prompt.any(dim=1)
    if not bool(has_prompt_token.all().item()):
        bad_rows = (~has_prompt_token).nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"every request must contain an attended prompt token; bad rows={bad_rows}")
    return prompt


def _ordered_hidden_states(
    target_hidden_states: Sequence[torch.Tensor] | Mapping[int, torch.Tensor],
    target_layers: Sequence[int],
) -> list[torch.Tensor]:
    if isinstance(target_hidden_states, Mapping):
        missing = [layer for layer in target_layers if layer not in target_hidden_states]
        if missing:
            raise ValueError(f"missing target hidden states for layers {missing}")
        return [target_hidden_states[layer] for layer in target_layers]

    states = list(target_hidden_states)
    if len(states) != len(target_layers):
        raise ValueError(
            f"expected {len(target_layers)} ordered target hidden states, got {len(states)}"
        )
    return states


def pool_prompt_prefix_features(
    target_hidden_states: Sequence[torch.Tensor] | Mapping[int, torch.Tensor],
    attention_mask: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    target_layers: Sequence[int] = REQUEST_ROUTER_TARGET_LAYERS,
    expected_feature_dimension: int | None = REQUEST_ROUTER_FEATURE_DIM,
) -> torch.Tensor:

    prompt = prompt_prefix_mask(attention_mask, loss_mask)
    ordered_states = _ordered_hidden_states(target_hidden_states, target_layers)
    batch_size, sequence_length = prompt.shape
    hidden_dimension: int | None = None
    pooled: list[torch.Tensor] = []

    prompt_3d = prompt.unsqueeze(-1)
    prompt_count = prompt.sum(dim=1, keepdim=True).to(dtype=torch.float32)
    positions = torch.arange(sequence_length, device=prompt.device)
    last_positions = torch.where(
        prompt,
        positions.unsqueeze(0),
        torch.full_like(positions.unsqueeze(0), -1),
    ).amax(dim=1)

    for layer, hidden_states in zip(target_layers, ordered_states, strict=True):
        if hidden_states.ndim != 3:
            raise ValueError(
                f"target layer {layer} hidden states must have shape [batch, sequence, hidden]"
            )
        if hidden_states.shape[:2] != (batch_size, sequence_length):
            raise ValueError(
                f"target layer {layer} shape {tuple(hidden_states.shape[:2])} does not match "
                f"mask shape {(batch_size, sequence_length)}"
            )
        if hidden_states.device != prompt.device:
            raise ValueError(f"target layer {layer} and masks must be on the same device")
        if hidden_dimension is None:
            hidden_dimension = hidden_states.shape[-1]
        elif hidden_states.shape[-1] != hidden_dimension:
            raise ValueError(
                f"target layer {layer} hidden dimension {hidden_states.shape[-1]} does not "
                f"match {hidden_dimension}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError(f"target layer {layer} hidden states must be floating point")

        states_fp32 = hidden_states.float()
        mean = (states_fp32 * prompt_3d).sum(dim=1) / prompt_count
        maximum = states_fp32.masked_fill(~prompt_3d, -torch.inf).amax(dim=1)
        last = states_fp32[
            torch.arange(batch_size, device=states_fp32.device),
            last_positions,
        ]
        pooled.extend((mean, maximum, last))

    features = torch.cat(pooled, dim=-1)
    if not bool(torch.isfinite(features).all().item()):
        raise ValueError("pooled prompt features contain NaN or Inf")
    if expected_feature_dimension is not None and features.shape[-1] != expected_feature_dimension:
        raise ValueError(
            f"expected prompt feature dimension {expected_feature_dimension}, "
            f"got {features.shape[-1]}"
        )
    return features


class RequestFeatureStandardizer(nn.Module):

    def __init__(
        self,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        *,
        feature_dimension: int | None = None,
        std_floor: float = REQUEST_ROUTER_STD_FLOOR,
        clamp: tuple[float, float] = REQUEST_ROUTER_CLAMP,
    ) -> None:
        super().__init__()
        if mean is None or std is None:
            if mean is not None or std is not None:
                raise ValueError("normalization mean and std must be provided together")
            if feature_dimension is None or feature_dimension <= 0:
                raise ValueError("feature_dimension must be positive when statistics are absent")
            mean = torch.zeros(feature_dimension, dtype=torch.float32)
            std = torch.ones(feature_dimension, dtype=torch.float32)
        if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
            raise ValueError("normalization mean and std must be same-shaped rank-1 tensors")
        if mean.numel() == 0:
            raise ValueError("normalization tensors cannot be empty")
        if std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive, got {std_floor}")
        if clamp[0] >= clamp[1]:
            raise ValueError(f"invalid clamp range {clamp}")

        mean_fp32 = mean.detach().clone().float()
        std_fp32 = std.detach().clone().float()
        if mean_fp32.device.type != "meta":
            if not bool(torch.isfinite(mean_fp32).all().item()):
                raise ValueError("normalization mean contains NaN or Inf")
            if not bool(torch.isfinite(std_fp32).all().item()) or bool(
                (std_fp32 < 0).any().item()
            ):
                raise ValueError("normalization std must be finite and non-negative")

        self.std_floor = float(std_floor)
        self.clamp_min = float(clamp[0])
        self.clamp_max = float(clamp[1])
        self.register_buffer("mean", mean_fp32)
        self.register_buffer("std", std_fp32)
        self.register_buffer("active_mask", std_fp32 >= self.std_floor)

    def _apply(self, fn):
        super()._apply(fn)
        self.mean.data = self.mean.data.float()
        self.std.data = self.std.data.float()
        return self

    def validate_state(self) -> None:
        if not bool(torch.isfinite(self.mean).all().item()):
            raise ValueError("loaded normalization mean contains NaN or Inf")
        if not bool(torch.isfinite(self.std).all().item()) or bool((self.std < 0).any().item()):
            raise ValueError("loaded normalization std must be finite and non-negative")
        expected_active = self.std >= self.std_floor
        if self.active_mask.dtype is not torch.bool or not torch.equal(
            self.active_mask, expected_active
        ):
            raise ValueError("loaded dead-dimension mask disagrees with std_floor")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.mean.numel():
            raise ValueError(
                f"expected features [batch, {self.mean.numel()}], got {tuple(features.shape)}"
            )
        features_fp32 = features.float()
        safe_std = torch.where(self.active_mask, self.std, torch.ones_like(self.std))
        standardized = (features_fp32 - self.mean) / safe_std
        standardized = torch.where(
            self.active_mask,
            standardized,
            torch.zeros_like(standardized),
        )
        return standardized.clamp_(self.clamp_min, self.clamp_max)


class FrozenRequestRouter(nn.Module):

    def __init__(
        self,
        *,
        feature_dimension: int | None = None,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        head_type: RequestRouterHeadType,
        temperature: float,
        head_hidden_dimension: int | None = None,
        target_layers: Sequence[int] = REQUEST_ROUTER_TARGET_LAYERS,
        domain_order: Sequence[str] = REQUEST_ROUTER_DOMAIN_ORDER,
        std_floor: float = REQUEST_ROUTER_STD_FLOOR,
        clamp: tuple[float, float] = REQUEST_ROUTER_CLAMP,
    ) -> None:
        super().__init__()
        if head_type not in ("linear", "mlp"):
            raise ValueError(f"unsupported domain-classifier head type {head_type!r}")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and positive, got {temperature}")

        self.target_layers = tuple(int(layer) for layer in target_layers)
        self.domain_order = tuple(str(domain) for domain in domain_order)
        if len(set(self.domain_order)) != len(self.domain_order):
            raise ValueError("domain_order entries must be unique")
        if len(self.domain_order) < 2:
            raise ValueError("domain classifier needs at least two domains")

        self.standardizer = RequestFeatureStandardizer(
            mean,
            std,
            feature_dimension=feature_dimension,
            std_floor=std_floor,
            clamp=clamp,
        )
        feature_dimension = self.standardizer.mean.numel()
        num_domains = len(self.domain_order)
        self.head_type = head_type
        if head_type == "linear":
            if head_hidden_dimension is not None:
                raise ValueError("linear domain classifier must not define head_hidden_dimension")
            self.head_hidden_dimension = None
            self.head = nn.Linear(
                feature_dimension,
                num_domains,
                bias=True,
                dtype=torch.float32,
            )
        else:
            if head_hidden_dimension is None or head_hidden_dimension <= 0:
                raise ValueError("MLP domain classifier needs a positive head_hidden_dimension")
            self.head_hidden_dimension = int(head_hidden_dimension)
            self.head = nn.Sequential(
                nn.Linear(
                    feature_dimension,
                    self.head_hidden_dimension,
                    bias=True,
                    dtype=torch.float32,
                ),
                nn.GELU(),
                nn.Linear(
                    self.head_hidden_dimension,
                    num_domains,
                    bias=True,
                    dtype=torch.float32,
                ),
            )
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))
        self._validated_manifest: RequestRouterManifest | None = None
        self.freeze()

    @classmethod
    def from_manifest(cls, manifest: RequestRouterManifest) -> FrozenRequestRouter:

        router = cls(
            feature_dimension=manifest.feature_dimension,
            head_type=manifest.head_type,
            head_hidden_dimension=manifest.head_hidden_dimension,
            temperature=manifest.temperature,
            target_layers=manifest.target_layers,
            domain_order=manifest.domain_order,
        )
        router._validated_manifest = manifest
        return router

    @property
    def feature_dimension(self) -> int:
        return self.standardizer.mean.numel()

    def freeze(self) -> FrozenRequestRouter:
        super().train(False)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return self

    def train(self, mode: bool = True) -> FrozenRequestRouter:
        del mode
        return self.freeze()

    def _apply(self, fn):
        super()._apply(fn)
        for parameter in self.parameters():
            parameter.data = parameter.data.float()
            if parameter.grad is not None:
                parameter.grad.data = parameter.grad.data.float()
        self.temperature.data = self.temperature.data.float()
        return self.freeze()

    def validate_state(self) -> None:
        self.standardizer.validate_state()
        if (
            self.temperature.ndim != 0
            or not bool(torch.isfinite(self.temperature).item())
            or self.temperature.item() <= 0.0
        ):
            raise ValueError("loaded temperature must be a finite positive scalar")
        for name, tensor in self.state_dict().items():
            if name == "standardizer.active_mask":
                continue
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"loaded router tensor {name!r} contains NaN or Inf")
        if any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("frozen domain-classifier parameters unexpectedly require gradients")

    def _predict_features(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            standardized = self.standardizer(features)
            raw_logits = self.head(standardized.float()).float()
            logits = raw_logits / self.temperature
            probabilities = torch.softmax(logits, dim=-1)
        return logits, probabilities

    def forward_features(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        return self._predict_features(features)

    def forward(
        self,
        target_hidden_states: Sequence[torch.Tensor] | Mapping[int, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> RequestRouterOutput:
        with torch.no_grad():
            prompt = prompt_prefix_mask(attention_mask, loss_mask)
            features = pool_prompt_prefix_features(
                target_hidden_states,
                attention_mask,
                loss_mask,
                target_layers=self.target_layers,
                expected_feature_dimension=self.feature_dimension,
            )
            logits, probabilities = self._predict_features(features)
            return RequestRouterOutput(logits, probabilities, prompt)

    def load_frozen_checkpoint(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        expected_sha256: str | None = None,
        map_location: str | torch.device = "cpu",
    ) -> str:

        manifest = self._validated_manifest
        if manifest is None:
            raise RuntimeError(
                "load_frozen_checkpoint requires construction through "
                "FrozenRequestRouter.from_manifest"
            )
        path = (
            manifest.checkpoint_path
            if checkpoint_path is None
            else Path(checkpoint_path).resolve()
        )
        actual_sha256 = sha256_file(path)
        if actual_sha256 != manifest.checkpoint_sha256:
            raise ValueError(
                "domain-classifier checkpoint SHA256 disagrees with manifest: "
                f"expected {manifest.checkpoint_sha256}, got {actual_sha256}"
            )
        if expected_sha256 is not None:
            expected = _normalise_sha256(expected_sha256, field="expected_sha256")
            if actual_sha256 != expected:
                raise ValueError(
                    f"domain-classifier checkpoint SHA256 mismatch: expected {expected}, "
                    f"got {actual_sha256}"
                )

        try:
            checkpoint_payload = torch.load(
                path,
                map_location=map_location,
                weights_only=True,
            )
        except TypeError as error:
            raise RuntimeError(
                "domain-classifier loading requires torch.load(weights_only=True)"
            ) from error
        checkpoint = _require_mapping(checkpoint_payload, field="checkpoint payload")
        if checkpoint.get("format") != REQUEST_ROUTER_FORMAT:
            raise ValueError("checkpoint payload format does not match manifest format")
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("checkpoint payload state_dict must be a mapping")
        checkpoint_metadata = _require_mapping(
            checkpoint.get("metadata"),
            field="checkpoint payload metadata",
        )
        expected_metadata = {
            "chat_template_sha256": manifest.chat_template_sha256,
            "domain_order": list(manifest.domain_order),
            "feature_contract_sha256": manifest.feature_contract_sha256,
            "pooling": list(manifest.pooling),
            "target_layers": list(manifest.target_layers),
            "target_revision": manifest.target_revision,
        }
        for key, expected_value in expected_metadata.items():
            if checkpoint_metadata.get(key) != expected_value:
                raise ValueError(
                    f"checkpoint metadata {key!r} mismatch: expected {expected_value!r}, "
                    f"got {checkpoint_metadata.get(key)!r}"
                )

        use_assign = any(tensor.device.type == "meta" for tensor in self.state_dict().values())
        try:
            self.load_state_dict(dict(state_dict), strict=True, assign=use_assign)
        except RuntimeError as error:
            raise ValueError(
                "domain-classifier checkpoint state_dict does not match manifest"
            ) from error
        self.freeze()
        self.validate_state()
        if not math.isclose(
            self.temperature.item(),
            manifest.temperature,
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"checkpoint temperature {self.temperature.item()} does not match "
                f"manifest temperature {manifest.temperature}"
            )
        return actual_sha256


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _require_exact_sequence(
    value: Any,
    *,
    field: str,
    expected: Sequence[Any],
) -> tuple[Any, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a JSON array")
    actual = tuple(value)
    if actual != tuple(expected):
        raise ValueError(f"{field} mismatch: expected {tuple(expected)!r}, got {actual!r}")
    return actual


def load_request_router_manifest(
    manifest_path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_target_revision: str | None = None,
    expected_chat_template_sha256: str | None = None,
    expected_feature_dimension: int = REQUEST_ROUTER_FEATURE_DIM,
) -> RequestRouterManifest:

    path = Path(manifest_path).resolve()
    manifest_bytes = path.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    if expected_sha256 is not None:
        expected = _normalise_sha256(
            expected_sha256,
            field="expected_sha256",
        )
        if manifest_sha256 != expected:
            raise ValueError(
                f"domain-classifier manifest SHA256 mismatch: expected {expected}, "
                f"got {manifest_sha256}"
            )

    try:
        payload = json.loads(manifest_bytes)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid domain-classifier manifest JSON: {path}") from error
    manifest = _require_mapping(payload, field="manifest")
    if manifest.get("format") != REQUEST_ROUTER_FORMAT:
        raise ValueError(
            f"unexpected domain-classifier format {manifest.get('format')!r}; "
            f"expected {REQUEST_ROUTER_FORMAT!r}"
        )

    checkpoint_record = _require_mapping(manifest.get("checkpoint"), field="checkpoint")
    checkpoint_file = checkpoint_record.get("file")
    if not isinstance(checkpoint_file, str) or not checkpoint_file:
        raise ValueError("checkpoint.file must be a non-empty relative path")
    checkpoint_relative = Path(checkpoint_file)
    if checkpoint_relative.is_absolute() or ".." in checkpoint_relative.parts:
        raise ValueError("checkpoint.file must stay inside the manifest directory")
    checkpoint_path = (path.parent / checkpoint_relative).resolve()
    try:
        checkpoint_path.relative_to(path.parent)
    except ValueError as error:
        raise ValueError("checkpoint.file resolves outside the manifest directory") from error

    recorded_checkpoint_sha256 = _normalise_sha256(
        checkpoint_record.get("sha256"),
        field="checkpoint.sha256",
    )

    target = _require_mapping(manifest.get("target"), field="target")
    target_revision = target.get("revision")
    if not isinstance(target_revision, str) or not target_revision:
        raise ValueError("target.revision must be a non-empty string")
    if expected_target_revision is not None and target_revision != expected_target_revision:
        raise ValueError(
            f"target revision mismatch: expected {expected_target_revision!r}, "
            f"got {target_revision!r}"
        )
    chat_template_sha256 = _normalise_sha256(
        target.get("chat_template_sha256"),
        field="target.chat_template_sha256",
    )
    if expected_chat_template_sha256 is not None:
        expected_chat_sha = _normalise_sha256(
            expected_chat_template_sha256,
            field="expected_chat_template_sha256",
        )
        if chat_template_sha256 != expected_chat_sha:
            raise ValueError(
                f"chat-template SHA256 mismatch: expected {expected_chat_sha}, "
                f"got {chat_template_sha256}"
            )

    feature = _require_mapping(manifest.get("feature_contract"), field="feature_contract")
    target_layers = _require_exact_sequence(
        feature.get("target_layers"),
        field="feature_contract.target_layers",
        expected=REQUEST_ROUTER_TARGET_LAYERS,
    )
    pooling = _require_exact_sequence(
        feature.get("pooling"),
        field="feature_contract.pooling",
        expected=REQUEST_ROUTER_POOLING,
    )
    feature_dimension = feature.get("dimension")
    if feature_dimension != expected_feature_dimension:
        raise ValueError(
            f"feature dimension mismatch: expected {expected_feature_dimension}, "
            f"got {feature_dimension!r}"
        )

    normalization = _require_mapping(manifest.get("normalization"), field="normalization")
    if normalization.get("fit_split") != "train":
        raise ValueError("normalization.fit_split must be 'train'")
    if normalization.get("std_floor") != REQUEST_ROUTER_STD_FLOOR:
        raise ValueError(
            f"normalization.std_floor must be {REQUEST_ROUTER_STD_FLOOR}"
        )
    clamp = _require_exact_sequence(
        normalization.get("clamp"),
        field="normalization.clamp",
        expected=REQUEST_ROUTER_CLAMP,
    )
    recorded_feature_sha256 = _normalise_sha256(
        feature.get("sha256"),
        field="feature_contract.sha256",
    )
    expected_feature_sha256 = request_router_feature_contract_sha256(
        target_layers=target_layers,
        pooling=pooling,
        feature_dimension=feature_dimension,
        std_floor=REQUEST_ROUTER_STD_FLOOR,
        clamp=(float(clamp[0]), float(clamp[1])),
    )
    if recorded_feature_sha256 != expected_feature_sha256:
        raise ValueError(
            "feature-contract SHA256 mismatch: "
            f"expected {expected_feature_sha256}, got {recorded_feature_sha256}"
        )

    domain_order = _require_exact_sequence(
        manifest.get("domain_order"),
        field="domain_order",
        expected=REQUEST_ROUTER_DOMAIN_ORDER,
    )
    head = _require_mapping(manifest.get("head"), field="head")
    head_type = head.get("type")
    if head_type not in ("linear", "mlp"):
        raise ValueError(f"head.type must be 'linear' or 'mlp', got {head_type!r}")
    head_hidden_dimension = head.get("hidden_dimension")
    if head_type == "linear" and head_hidden_dimension is not None:
        raise ValueError("linear head.hidden_dimension must be null")
    if head_type == "mlp" and (
        not isinstance(head_hidden_dimension, int) or head_hidden_dimension <= 0
    ):
        raise ValueError("MLP head.hidden_dimension must be a positive integer")

    temperature = manifest.get("temperature")
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError("temperature must be a finite positive number")

    return RequestRouterManifest(
        path=path,
        sha256=manifest_sha256,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=recorded_checkpoint_sha256,
        target_revision=str(target_revision),
        chat_template_sha256=chat_template_sha256,
        target_layers=tuple(int(layer) for layer in target_layers),
        pooling=tuple(str(item) for item in pooling),
        feature_dimension=int(feature_dimension),
        feature_contract_sha256=expected_feature_sha256,
        head_type=head_type,
        head_hidden_dimension=head_hidden_dimension,
        temperature=float(temperature),
        domain_order=tuple(str(domain) for domain in domain_order),
    )


def load_frozen_request_router(
    manifest_path: str | Path,
    *,
    expected_target_revision: str,
    expected_chat_template_sha256: str,
    expected_manifest_sha256: str | None = None,
    expected_checkpoint_sha256: str | None = None,
    expected_feature_dimension: int = REQUEST_ROUTER_FEATURE_DIM,
    map_location: str | torch.device = "cpu",
) -> tuple[FrozenRequestRouter, RequestRouterManifest]:

    manifest = load_request_router_manifest(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
        expected_target_revision=expected_target_revision,
        expected_chat_template_sha256=expected_chat_template_sha256,
        expected_feature_dimension=expected_feature_dimension,
    )
    router = FrozenRequestRouter.from_manifest(manifest)
    router.load_frozen_checkpoint(
        expected_sha256=expected_checkpoint_sha256,
        map_location=map_location,
    )
    return router, manifest


__all__ = [
    "FrozenRequestRouter",
    "REQUEST_ROUTER_CLAMP",
    "REQUEST_ROUTER_DOMAIN_ORDER",
    "REQUEST_ROUTER_FEATURE_DIM",
    "REQUEST_ROUTER_FORMAT",
    "REQUEST_ROUTER_POOLING",
    "REQUEST_ROUTER_STD_FLOOR",
    "REQUEST_ROUTER_TARGET_LAYERS",
    "RequestFeatureStandardizer",
    "RequestRouterManifest",
    "RequestRouterOutput",
    "load_frozen_request_router",
    "load_request_router_manifest",
    "pool_prompt_prefix_features",
    "prompt_prefix_mask",
    "request_router_feature_contract",
    "request_router_feature_contract_sha256",
    "sha256_file",
    "validate_request_router_provenance",
]
