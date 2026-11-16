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

"""Eval-specific setup and runtime helpers for the controller loop."""

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import ray
import wandb
from tqdm import tqdm

from torchspec.training.checkpoint import _read_checkpoint_metadata, _write_checkpoint_metadata
from torchspec.utils.logging import logger

EVAL_CACHE_IDLE_TIMEOUT = 300.0
_EVAL_METRICS_ENV = "TORCHSPEC_EVAL_METRICS_PATH"
_EVAL_METRICS_SCHEMA_VERSION = 1


@dataclass
class EvalSetupState:
    eval_interval: int
    eval_enabled: bool
    eval_cache_loaded: bool
    eval_cache_path: str | None
    best_eval_score: float
    eval_dispatch_bs: int
    eval_dataset_size: int
    dp_size: int
    initial_eval_submit_count: int = 0


def _check_idle_timeout(
    dispatched_samples: int, last_progress_at: float, total_samples: int
) -> None:
    idle_for = time.monotonic() - last_progress_at
    if idle_for >= EVAL_CACHE_IDLE_TIMEOUT:
        raise TimeoutError(
            "Timed out while waiting for eval cache generation "
            f"(no progress during eval for {idle_for:.1f}s, "
            f"idle_timeout={EVAL_CACHE_IDLE_TIMEOUT:.1f}s, "
            f"dispatched={dispatched_samples}/{total_samples} samples)"
        )


def update_checkpoint_eval_meta(
    checkpoint_dir: str | None,
    step: int,
    eval_metrics: dict,
    current_best: float,
) -> float:
    """Append eval metrics to checkpoint meta.json and track best checkpoint."""
    if not checkpoint_dir or not eval_metrics:
        return current_best

    base_dir = Path(checkpoint_dir).expanduser()
    step_id = step
    meta_path = base_dir / f"iter_{step_id:07d}" / "meta.json"

    metadata = _read_checkpoint_metadata(meta_path)
    if not metadata:
        logger.warning(f"Checkpoint meta.json not found at {meta_path}, skipping eval meta update")
        return current_best

    for key, value in eval_metrics.items():
        if key.startswith("eval/") and key != "eval/step":
            metadata[key] = value
    _write_checkpoint_metadata(meta_path, metadata)

    score = eval_metrics.get(
        "eval/macro5/accept_length",
        eval_metrics.get("eval/accept_length"),
    )
    if score is not None and score > current_best:
        current_best = score
        (base_dir / "best_checkpointed_iteration.txt").write_text(str(step_id))
        _write_checkpoint_metadata(base_dir / "best_meta.json", metadata)
        logger.info(f"New best checkpoint: iter_{step_id:07d} (true_accept_length={score:.2f})")

    return current_best


def generate_eval_cache(
    controller,
    train_group,
    eval_state: EvalSetupState,
) -> None:
    """Drain eval results from inference and cache on each trainer."""
    eval_dataset_size = eval_state.eval_dataset_size
    dp_size = eval_state.dp_size
    dispatch_bs = eval_state.eval_dispatch_bs
    eval_cache_path = eval_state.eval_cache_path

    last_progress_at = time.monotonic()
    logger.info(
        f"Caching eval hidden states from inference engine "
        f"({eval_dataset_size} samples, dispatch_bs={dispatch_bs})..."
    )
    dispatched_samples = 0
    next_submit_idx = eval_state.initial_eval_submit_count
    eval_progress = tqdm(total=eval_dataset_size, desc="Eval caching", unit="sample")

    cached_per_rank = [0] * dp_size
    while dispatched_samples < eval_dataset_size:
        dispatch_counts = ray.get(controller.try_dispatch_eval_batch.remote())
        if dispatch_counts is not None:
            if (
                not isinstance(dispatch_counts, list)
                or len(dispatch_counts) != dp_size
                or any(
                    isinstance(count, bool) or not isinstance(count, int) or count < 0
                    for count in dispatch_counts
                )
            ):
                raise RuntimeError(
                    f"invalid eval dispatch counts from controller: {dispatch_counts!r}"
                )
            dispatched_now = sum(dispatch_counts)
            if dispatched_now <= 0:
                raise RuntimeError("eval controller returned an empty dispatch")
            if dispatched_samples + dispatched_now > eval_dataset_size:
                raise RuntimeError(
                    "eval controller dispatched more samples than expected: "
                    f"{dispatched_samples}+{dispatched_now}>{eval_dataset_size}"
                )

            cached_per_rank = [
                previous + count
                for previous, count in zip(cached_per_rank, dispatch_counts)
            ]
            observed_cache_counts = train_group.cache_eval_samples(dispatch_counts)
            if list(observed_cache_counts) != cached_per_rank:
                raise RuntimeError(
                    "eval trainer cache counts do not match controller dispatch: "
                    f"expected={cached_per_rank}, observed={observed_cache_counts}"
                )
            dispatched_samples += dispatched_now
            if next_submit_idx < eval_dataset_size:
                next_end = min(next_submit_idx + dispatch_bs, eval_dataset_size)
                submitted = ray.get(
                    controller.submit_eval_chunk.remote(next_submit_idx, next_end)
                )
                if submitted != next_end - next_submit_idx:
                    raise RuntimeError(
                        f"eval controller submitted {submitted} rows for "
                        f"[{next_submit_idx}:{next_end}]"
                    )
                next_submit_idx = next_end
            last_progress_at = time.monotonic()
            eval_progress.update(dispatched_now)
        else:
            _check_idle_timeout(dispatched_samples, last_progress_at, eval_dataset_size)
            time.sleep(0.01)

    eval_progress.close()

    ray.get(controller.finalize_eval_dispatch.remote())
    if dispatched_samples != eval_dataset_size or sum(cached_per_rank) != eval_dataset_size:
        raise RuntimeError(
            "eval caching finalized with a count mismatch: "
            f"dispatched={dispatched_samples}, cached={sum(cached_per_rank)}, "
            f"expected={eval_dataset_size}"
        )
    logger.info(f"Eval caching complete ({dispatched_samples} samples)")
    if eval_cache_path:
        train_group.async_save_eval_cache(eval_cache_path)
        logger.info(f"Eval cache save started (async) to {eval_cache_path}")


def _eval_metrics_path(
    output_dir: str | None,
    metrics_path: str | None = None,
) -> Path:
    if metrics_path:
        return Path(metrics_path).expanduser()
    override = os.environ.get(_EVAL_METRICS_ENV)
    if override:
        return Path(override).expanduser()
    if not output_dir:
        raise ValueError(
            f"eval requires output_dir or {_EVAL_METRICS_ENV} for durable metrics evidence"
        )
    return Path(output_dir).expanduser() / "eval" / "metrics.jsonl"


def _normalize_eval_metrics(eval_metrics: dict) -> dict[str, int | float]:
    normalized: dict[str, int | float] = {}
    for key, raw_value in eval_metrics.items():
        if not isinstance(key, str) or not key.startswith("eval/"):
            raise ValueError(f"invalid eval metric key {key!r}")
        value = raw_value.item() if hasattr(raw_value, "item") else raw_value
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"eval metric {key!r} is not numeric: {value!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"eval metric {key!r} is not finite: {value!r}")
        normalized[key] = int(value) if isinstance(value, int) else float(value)
    return normalized


def _append_eval_metrics(
    *,
    output_dir: str | None,
    metrics_path: str | None = None,
    step: int,
    eval_metrics: dict,
) -> Path:
    path = _eval_metrics_path(output_dir, metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": _EVAL_METRICS_SCHEMA_VERSION,
        "step": int(step),
        "metrics": _normalize_eval_metrics(eval_metrics),
    }

    existing_for_step = []
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"invalid durable eval JSONL at {path}:{line_number}: {exc}"
                    ) from exc
                if existing.get("step") == step:
                    existing_for_step.append(existing)
    if len(existing_for_step) > 1:
        raise RuntimeError(f"durable eval JSONL has duplicate records for step {step}: {path}")
    if existing_for_step:
        if existing_for_step[0] != record:
            raise RuntimeError(
                f"durable eval JSONL conflicts with newly computed metrics at step {step}: {path}"
            )
        return path

    payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        written = os.write(fd, payload)
        if written != len(payload):
            raise OSError(
                f"short append to durable eval JSONL: wrote {written}/{len(payload)} bytes"
            )
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def run_eval(
    step: int,
    train_group,
    eval_enabled: bool,
    output_dir: str | None = None,
    metrics_path: str | None = None,
) -> dict:
    """Run forward-only eval from cache. Assumes eval cache is already populated."""
    if not eval_enabled:
        return {}
    eval_started = time.perf_counter()
    eval_results = train_group.run_eval()
    eval_wallclock_seconds = time.perf_counter() - eval_started
    eval_metrics = eval_results[0] if eval_results else {}
    if eval_metrics:
        if not math.isfinite(eval_wallclock_seconds) or eval_wallclock_seconds <= 0:
            raise RuntimeError(
                "eval wallclock must be positive and finite, got "
                f"{eval_wallclock_seconds!r}"
            )
        eval_metrics["eval/wallclock_seconds"] = eval_wallclock_seconds
        eval_metrics["eval/step"] = step
        evidence_path = _append_eval_metrics(
            output_dir=output_dir,
            metrics_path=metrics_path,
            step=step,
            eval_metrics=eval_metrics,
        )
        if wandb.run is not None:
            wandb.log(eval_metrics)
        score = eval_metrics.get(
            "eval/macro5/accept_length",
            eval_metrics.get("eval/accept_length", 0),
        )
        logger.info(
            f"Step {step} eval: "
            f"loss={eval_metrics.get('eval/avg_loss', 0):.4f}, "
            f"acc={eval_metrics.get('eval/avg_acc', 0):.4f}, "
            f"true_accept_length={score:.2f}, evidence={evidence_path}"
        )
    return eval_metrics


def _eval_cache_key(args) -> str:
    domain_map = getattr(args, "domain_map", None)
    if domain_map is not None:
        try:
            domain_map = dict(domain_map)
        except (TypeError, ValueError) as exc:
            raise ValueError("domain_map must be a mapping for eval cache identity") from exc
    aux_hidden_states_layers = getattr(args, "aux_hidden_states_layers", None)
    if aux_hidden_states_layers is not None:
        # OmegaConf ListConfig is not JSON-serializable.
        aux_hidden_states_layers = list(aux_hidden_states_layers)
    identity = {
        "eval_data_path": (
            getattr(args, "offline_data_path", "")
            if getattr(args, "inference_engine_type", None) == "offline"
            else getattr(args, "eval_data_path", "")
        ),
        "aux_hidden_states_layers": aux_hidden_states_layers,
        "eval_dataset_fingerprint": getattr(args, "eval_dataset_fingerprint", None),
        "domain_map": domain_map,
        "target_model_path": getattr(args, "target_model_path", ""),
        "max_seq_length": getattr(args, "max_seq_length", 0),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:20]


def setup_eval(controller, train_group, args, eval_dataset_size: int) -> EvalSetupState:
    """Prepare eval runtime settings and optionally load/submit eval cache input."""
    eval_interval = args.eval_interval
    eval_enabled = eval_dataset_size > 0
    eval_cache_path: str | None = None
    eval_cache_loaded = False
    initial_eval_submit_count = 0

    eval_dispatch_bs = min(args.dp_size, eval_dataset_size)

    best_eval_score = -float("inf")
    if eval_enabled and args.checkpoint_dir:
        best_meta_path = Path(args.checkpoint_dir).expanduser() / "best_meta.json"
        if best_meta_path.exists():
            existing = _read_checkpoint_metadata(best_meta_path)
            score = existing.get(
                "eval/macro5/accept_length",
                existing.get("eval/accept_length"),
            )
            if score is not None:
                best_eval_score = score
                logger.info(f"Resumed best eval score: {best_eval_score:.2f}")

    if eval_enabled:
        cache_dir = os.path.abspath(getattr(args, "cache_dir", "./cache"))
        cache_key = _eval_cache_key(args)
        eval_cache_path = os.path.join(cache_dir, "eval_cache", cache_key)

        loaded = train_group.load_eval_cache(eval_cache_path)
        if (
            len(loaded) == args.dp_size
            and all(isinstance(count, int) and count >= 0 for count in loaded)
            and sum(loaded) == eval_dataset_size
        ):
            eval_cache_loaded = True
            logger.info(
                f"Eval: loaded cached tensors from {eval_cache_path} "
                f"(per-rank counts={loaded})"
            )
        else:
            train_group.clear_eval_cache()
            inference_batch_size = args.inference_batch_size
            initial_eval_submit_count = min(
                eval_dataset_size,
                max(eval_dispatch_bs * 2, inference_batch_size),
            )
            submitted = ray.get(
                controller.submit_eval_chunk.remote(0, initial_eval_submit_count)
            )
            if submitted != initial_eval_submit_count:
                raise RuntimeError(
                    f"eval controller submitted {submitted}/"
                    f"{initial_eval_submit_count} initial rows"
                )
            logger.info(
                f"Eval: {eval_dataset_size} samples, dispatch_bs={eval_dispatch_bs}, "
                f"initial_submit={initial_eval_submit_count}"
            )

    return EvalSetupState(
        eval_interval=eval_interval,
        eval_enabled=eval_enabled,
        eval_cache_loaded=eval_cache_loaded,
        eval_cache_path=eval_cache_path,
        best_eval_score=best_eval_score,
        eval_dispatch_bs=eval_dispatch_bs,
        eval_dataset_size=eval_dataset_size,
        dp_size=args.dp_size,
        initial_eval_submit_count=initial_eval_submit_count,
    )
