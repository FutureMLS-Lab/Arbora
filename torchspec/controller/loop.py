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

"""Pipeline training loop: main training loop with sync training and async inference."""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import ray
import wandb
from tqdm import tqdm

from torchspec.controller.eval import (
    generate_eval_cache,
    run_eval,
    setup_eval,
    update_checkpoint_eval_meta,
)
from torchspec.utils.logging import get_tb_writer, logger

_TRAJECTORY_FORMAT = "dflash-model-only-trajectory"
_TRAJECTORY_ARTIFACT_NAMES = (
    "config.json",
    "model.safetensors",
    "export_manifest.json",
)


def _served_draft_artifact_manifest(model_dir: Path) -> dict[str, dict[str, int]]:
    artifacts = {}
    for name in _TRAJECTORY_ARTIFACT_NAMES:
        path = model_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"served draft export is missing non-empty artifact {path}")
        artifacts[name] = {"bytes": path.stat().st_size}
    for name in ("config.json", "export_manifest.json"):
        path = model_dir / name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid served draft JSON artifact at {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"served draft JSON artifact must be an object: {path}")
    return artifacts


def _write_training_metrics(metrics: dict, train_step: int, inference_step: int) -> None:
    loss = metrics.get("train/avg_loss")
    if isinstance(loss, (int, float)):
        logger.info(f"TRAIN_STEP step={train_step} loss={loss:.6f}")

    if getattr(wandb, "run", None) is not None:
        wandb.log(metrics)

    tb_writer = get_tb_writer()
    if tb_writer is not None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                scalar_step = inference_step if key.startswith("inference/") else train_step
                tb_writer.add_scalar(key, value, scalar_step)


def _maybe_sync_draft_weights(args, completed_steps, train_group, inference_engines):
    """Sync draft model weights to inference engines (decode mode only)."""
    weight_sync_enabled = getattr(args, "decode_weight_sync_enabled", False)
    weight_sync_interval = getattr(args, "decode_weight_sync_interval", 500)
    if not (
        getattr(args, "train_with_decode", False)
        and weight_sync_enabled
        and inference_engines
        and weight_sync_interval > 0
        and completed_steps > 0
        and completed_steps % weight_sync_interval == 0
    ):
        return

    output_dir = getattr(args, "output_dir", None)
    if not output_dir:
        raise ValueError("online weight sync requires output_dir for served draft evidence")
    draft_version = f"draft-step-{completed_steps}"
    served_root = Path(output_dir).expanduser() / "served_drafts"
    final_dir = served_root / draft_version
    staging_dir = served_root / f".{draft_version}.incomplete"
    served_root.mkdir(parents=True, exist_ok=True)

    exported_now = False
    try:
        if final_dir.exists():
            marker_path = final_dir / "_SUCCESS.json"
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"invalid served draft marker at {marker_path}: {exc}") from exc
            expected_artifacts = _served_draft_artifact_manifest(final_dir)
            if (
                marker.get("format") != "dflash-served-draft-v1"
                or marker.get("optimizer_step") != completed_steps
                or marker.get("draft_version") != draft_version
                or marker.get("artifacts") != expected_artifacts
            ):
                raise RuntimeError(f"served draft evidence mismatch at {final_dir}")
            model_dir = final_dir
            logger.info(f"Step {completed_steps}: reusing retained served draft {final_dir}")
        else:
            if staging_dir.exists():
                raise RuntimeError(
                    f"refusing to overwrite partial served draft evidence at {staging_dir}"
                )
            logger.info(f"Step {completed_steps}: exporting served draft to {staging_dir}")
            train_group.save_draft_model_for_serving(str(staging_dir))
            artifact_manifest = _served_draft_artifact_manifest(staging_dir)
            model_dir = staging_dir
            exported_now = True

        logger.info(f"Step {completed_steps}: updating {len(inference_engines)} engine(s)")
        update_results = ray.get(
            [
                engine.update_weights_from_disk.remote(
                    str(model_dir), draft_version
                )
                for engine in inference_engines
            ]
        )
        for i, res in enumerate(update_results):
            if not res.get("success"):
                raise RuntimeError(
                    f"Draft hot-swap failed on engine {i}: {res.get('message')}"
                )
            if res.get("weight_version") != draft_version:
                raise RuntimeError(
                    f"Draft hot-swap version mismatch on engine {i}: "
                    f"expected={draft_version}, got={res.get('weight_version')!r}"
                )
            logger.info(
                f"Engine {i}: success=True, version={res.get('weight_version')}, "
                f"message={res.get('message')}"
            )
        if exported_now:
            marker_payload = {
                "format": "dflash-served-draft-v1",
                "optimizer_step": completed_steps,
                "draft_version": draft_version,
                "artifacts": artifact_manifest,
            }
            for artifact_name in _TRAJECTORY_ARTIFACT_NAMES:
                artifact_fd = os.open(staging_dir / artifact_name, os.O_RDONLY)
                try:
                    os.fsync(artifact_fd)
                finally:
                    os.close(artifact_fd)
            marker_path = staging_dir / "_SUCCESS.json"
            with marker_path.open("w", encoding="utf-8") as marker_handle:
                marker_handle.write(json.dumps(marker_payload, indent=2, sort_keys=True) + "\n")
                marker_handle.flush()
                os.fsync(marker_handle.fileno())
            staging_fd = os.open(
                staging_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(staging_fd)
            finally:
                os.close(staging_fd)
            staging_dir.rename(final_dir)
            served_root_fd = os.open(
                served_root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(served_root_fd)
            finally:
                os.close(served_root_fd)
        logger.info(
            f"SERVED_DRAFT_RETAINED version={draft_version} path={final_dir} "
            f"engines={len(inference_engines)}"
        )
    except Exception:
        logger.exception(f"Step {completed_steps}: required draft weight sync failed")
        raise


def _is_save_interval_step(step: int, interval: int) -> bool:
    return interval > 0 and step % interval == 0


def _is_checkpoint_step(args, step: int) -> bool:
    milestones = getattr(args, "checkpoint_milestone_steps", None) or []
    if step in milestones:
        return True
    if not _is_save_interval_step(step, args.save_interval):
        return False
    return not any(abs(step - int(m)) <= 100 for m in milestones)


def _is_trajectory_export_step(args, step: int) -> bool:
    export_steps = getattr(args, "trajectory_export_steps", None) or []
    return step in export_steps


def _scheduled_eval_due(
    eval_interval: int,
    step: int,
    *,
    save_due: bool,
    trajectory_due: bool,
) -> bool:
    interval_due = eval_interval > 0 and step % eval_interval == 0
    return not save_due and (interval_due or trajectory_due)


def _run_eval_once(
    step: int,
    train_group,
    eval_enabled: bool,
    output_dir: str | None,
    eval_history: dict[int, dict],
) -> dict:
    if step not in eval_history:
        eval_history[step] = run_eval(
            step,
            train_group,
            eval_enabled,
            output_dir=output_dir,
        )
    return eval_history[step]


def _run_start_eval_and_submit_training_dataset(
    args,
    controller,
    train_group,
    *,
    start_step: int,
    steps_per_epoch: int,
    eval_enabled: bool,
) -> None:
    """Optionally evaluate the initial drafter, then submit the first training prompt.

    """
    if bool(getattr(args, "eval_at_start", False)) and start_step == 0:
        if not eval_enabled:
            raise ValueError("eval_at_start=true requires a non-empty eval dataset")
        baseline_metrics_path = os.environ.get(
            "TORCHSPEC_EVAL_BASELINE_METRICS_PATH"
        )
        if not baseline_metrics_path:
            raise ValueError(
                "eval_at_start=true requires "
                "TORCHSPEC_EVAL_BASELINE_METRICS_PATH, kept separate from "
                "TORCHSPEC_EVAL_METRICS_PATH"
            )
        run_eval(
            0,
            train_group,
            True,
            output_dir=getattr(args, "output_dir", None),
            metrics_path=baseline_metrics_path,
        )

    resume_epoch = start_step // steps_per_epoch if steps_per_epoch > 0 else 0
    resume_skip = (
        (start_step % steps_per_epoch) * args.global_batch_size
        if start_step > 0
        else 0
    )
    ray.get(
        controller.submit_training_dataset.remote(
            epoch=resume_epoch,
            skip=resume_skip,
        )
    )


def validate_trajectory_export_config(
    args,
    *,
    num_steps: int | None = None,
    start_step: int | None = None,
) -> None:
    export_steps = list(getattr(args, "trajectory_export_steps", None) or [])
    if not export_steps:
        return
    if getattr(args, "checkpoint_save_hf_format", False):
        raise ValueError(
            "checkpoint_save_hf_format cannot be combined with trajectory_export_steps"
        )
    if not getattr(args, "output_dir", None):
        raise ValueError("trajectory_export_steps requires a non-empty output_dir")
    if any(
        isinstance(step, bool) or not isinstance(step, int) or step <= 0
        for step in export_steps
    ):
        raise ValueError("trajectory_export_steps must contain positive integer optimizer steps")
    if export_steps != sorted(set(export_steps)):
        raise ValueError("trajectory_export_steps must be strictly increasing and unique")
    if num_steps is None:
        num_steps = getattr(args, "num_train_steps", None)
    if num_steps is not None and any(step > num_steps for step in export_steps):
        raise ValueError(f"trajectory_export_steps cannot exceed num_train_steps={num_steps}")
    if start_step is not None and any(step <= start_step for step in export_steps):
        raise ValueError(
            "trajectory_export_steps for a resumed job must all be greater than "
            f"start_step={start_step}"
        )

    resume_fingerprint = getattr(args, "resume_contract_fingerprint", None)
    if not isinstance(resume_fingerprint, str) or re.fullmatch(
        r"sha256:[0-9a-f]{64}", resume_fingerprint
    ) is None:
        raise ValueError(
            "trajectory_export_steps requires resume_contract_fingerprint="
            "sha256:<64 lowercase hex characters>"
        )


def _validate_resume_window(start_step: int, num_steps: int) -> None:
    if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0:
        raise ValueError(f"checkpoint returned invalid start_step={start_step!r}")
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"training requires positive num_train_steps, got {num_steps!r}")
    if start_step >= num_steps:
        raise ValueError(
            "refusing a no-op or backwards training run: "
            f"checkpoint start_step={start_step} must be less than num_train_steps={num_steps}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _trajectory_model_identity_from_args(args) -> dict | None:
    draft_config = getattr(args, "draft_model_config_obj", None)
    if draft_config is None:
        return None
    token_moe = bool(getattr(draft_config, "token_moe", False))
    return {
        "token_moe": token_moe,
        "num_experts": int(getattr(draft_config, "num_experts", 1) or 1),
        "router_top_k": int(getattr(draft_config, "router_top_k", 1) or 1),
        "router_semantics": (
            "per-token-per-layer-hard-top1" if token_moe else "dense-shared-mlp"
        ),
    }


def _read_trajectory_model_identity(hf_dir: Path) -> dict:
    manifest_path = hf_dir / "export_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"invalid trajectory export manifest at {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(f"trajectory export manifest must be a JSON object: {manifest_path}")

    if manifest.get("format") != "dflash-hf-sglang":
        raise RuntimeError(
            f"unexpected DFlash export format in {manifest_path}: {manifest.get('format')!r}"
        )
    identity = {
        "token_moe": manifest.get("token_moe"),
        "num_experts": manifest.get("num_experts"),
        "router_top_k": manifest.get("router_top_k"),
        "router_semantics": manifest.get("router_semantics"),
    }
    if not isinstance(identity["token_moe"], bool):
        raise RuntimeError(f"invalid token_moe field in {manifest_path}")
    if (
        isinstance(identity["num_experts"], bool)
        or not isinstance(identity["num_experts"], int)
        or identity["num_experts"] <= 0
    ):
        raise RuntimeError(f"invalid num_experts field in {manifest_path}")
    if identity["router_top_k"] != 1:
        raise RuntimeError(f"invalid router_top_k field in {manifest_path}")
    expected_semantics = (
        "per-token-per-layer-hard-top1"
        if identity["token_moe"]
        else "dense-shared-mlp"
    )
    if identity["router_semantics"] != expected_semantics:
        raise RuntimeError(f"inconsistent router_semantics field in {manifest_path}")
    return identity


def _trajectory_artifact_manifest(hf_dir: Path) -> dict[str, dict[str, int | str]]:
    config_path = hf_dir / "config.json"
    try:
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid trajectory model config at {config_path}: {exc}") from exc
    if not isinstance(config_payload, dict):
        raise RuntimeError(f"trajectory model config must be a JSON object: {config_path}")

    artifacts = {}
    for name in _TRAJECTORY_ARTIFACT_NAMES:
        path = hf_dir / name
        if not path.is_file():
            raise RuntimeError(f"trajectory export is missing required artifact {path}")
        size = path.stat().st_size
        if size <= 0:
            raise RuntimeError(f"trajectory export artifact is empty: {path}")
        artifacts[name] = {
            "bytes": size,
            "sha256": _sha256_file(path),
        }
    return artifacts


def _trajectory_marker_payload(
    args,
    *,
    step: int,
    model_identity: dict,
    artifacts: dict[str, dict[str, int | str]],
) -> dict:
    return {
        "format": _TRAJECTORY_FORMAT,
        "optimizer_step": step,
        "resume_capable": False,
        "dataset_fingerprint": getattr(args, "dataset_fingerprint", None),
        "resume_contract_fingerprint": getattr(args, "resume_contract_fingerprint", None),
        "target_model_path": getattr(args, "target_model_path", None),
        "draft_model_config": getattr(args, "draft_model_config", None),
        "model_identity": model_identity,
        "artifacts": artifacts,
    }


def _validate_completed_trajectory_export(args, final_dir: Path, step: int) -> None:
    marker_path = final_dir / "_SUCCESS.json"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid trajectory success marker at {marker_path}: {exc}") from exc
    if not isinstance(marker, dict):
        raise RuntimeError(f"trajectory success marker must be a JSON object: {marker_path}")

    hf_dir = final_dir / "hf"
    model_identity = _read_trajectory_model_identity(hf_dir)
    expected_from_args = _trajectory_model_identity_from_args(args)
    if expected_from_args is not None and model_identity != expected_from_args:
        raise RuntimeError(
            "trajectory export model identity does not match the current draft config: "
            f"saved={model_identity}, current={expected_from_args}"
        )
    artifacts = _trajectory_artifact_manifest(hf_dir)
    expected = _trajectory_marker_payload(
        args,
        step=step,
        model_identity=model_identity,
        artifacts=artifacts,
    )
    if marker != expected:
        mismatches = {
            key: (marker.get(key), value)
            for key, value in expected.items()
            if marker.get(key) != value
        }
        raise RuntimeError(
            f"trajectory success marker does not match current artifacts/contract: {mismatches}"
        )


def _export_trajectory_checkpoint(args, train_group, step: int) -> Path:
    """Atomically export one model-only trajectory checkpoint.

    """

    output_dir = getattr(args, "output_dir", None)
    if not output_dir:
        raise ValueError("trajectory_export_steps requires a non-empty output_dir")

    trajectory_root = Path(output_dir).expanduser() / "trajectories"
    final_dir = trajectory_root / f"iter_{step:07d}"
    staging_dir = trajectory_root / f".iter_{step:07d}.incomplete"
    success_marker = final_dir / "_SUCCESS.json"
    if success_marker.is_file():
        if staging_dir.exists():
            raise RuntimeError(
                "Refusing an ambiguous trajectory state with both a completed "
                f"export and preserved staging directory: {final_dir}, {staging_dir}"
            )
        _validate_completed_trajectory_export(args, final_dir, step)
        logger.info(f"Trajectory export already complete at {final_dir}; skipping")
        return final_dir
    if final_dir.exists():
        raise RuntimeError(
            f"Refusing to overwrite incomplete trajectory export at {final_dir}"
        )

    if staging_dir.exists():
        raise RuntimeError(
            f"Refusing to overwrite preserved partial trajectory export at {staging_dir}"
        )

    trajectory_root.mkdir(parents=True, exist_ok=True)
    logger.info(f"Exporting model-only trajectory checkpoint to {final_dir}...")
    train_group.save_draft_model_for_serving(str(staging_dir / "hf"))
    hf_dir = staging_dir / "hf"
    model_identity = _read_trajectory_model_identity(hf_dir)
    expected_from_args = _trajectory_model_identity_from_args(args)
    if expected_from_args is not None and model_identity != expected_from_args:
        raise RuntimeError(
            "trajectory export model identity does not match the current draft config: "
            f"saved={model_identity}, current={expected_from_args}"
        )
    marker_payload = _trajectory_marker_payload(
        args,
        step=step,
        model_identity=model_identity,
        artifacts=_trajectory_artifact_manifest(hf_dir),
    )
    (staging_dir / "_SUCCESS.json").write_text(
        json.dumps(marker_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    staging_dir.rename(final_dir)
    logger.info(f"Completed model-only trajectory export at {final_dir}")
    return final_dir


def _save_training_checkpoint(
    args,
    train_group,
    step: int,
    *,
    force_sync: bool = False,
) -> None:

    train_group.save_model(step, force_sync=force_sync)
    if getattr(args, "checkpoint_save_hf_format", False):
        hf_dir = Path(args.checkpoint_dir).expanduser() / f"iter_{step:07d}" / "hf"
        logger.info(f"Exporting portable DFlash checkpoint to {hf_dir}...")
        train_group.save_draft_model_for_serving(str(hf_dir))


def _cleanup_old_checkpoints(
    checkpoint_dir: str | None,
    max_checkpoints: int,
    protected_steps=None,
) -> None:
    """Delete old checkpoints, keeping only the most recent `max_checkpoints`.

    Checkpoint directories are named ``iter_NNNNNNN`` where N is the step number.
    The ``latest_checkpointed_iteration.txt`` and ``best_*`` files are preserved.
    """
    if not checkpoint_dir or max_checkpoints <= 0:
        return

    base_dir = Path(checkpoint_dir).expanduser()
    if not base_dir.exists():
        return

    # Find all iter_* directories, sorted by step number
    iter_dirs = sorted(
        (d for d in base_dir.iterdir() if d.is_dir() and re.match(r"iter_\d+", d.name)),
        key=lambda d: int(re.search(r"\d+", d.name).group()),
    )

    protected = {int(s) for s in (protected_steps or [])}
    if protected:
        keep_dirs = [
            d
            for d in iter_dirs
            if int(re.search(r"\d+", d.name).group()) in protected
        ]
        iter_dirs = [d for d in iter_dirs if d not in keep_dirs]

    if len(iter_dirs) <= max_checkpoints:
        return

    # Delete oldest checkpoints, keep the newest max_checkpoints
    to_delete = iter_dirs[: len(iter_dirs) - max_checkpoints]
    for old_dir in to_delete:
        logger.info(f"Removing old checkpoint: {old_dir}")
        try:
            shutil.rmtree(old_dir)
        except OSError as e:
            logger.warning(f"Failed to remove old checkpoint {old_dir}: {e}")


def _safe_training_cleanup(
    args,
    controller,
    inference_manager,
    inference_future,
    inference_engines=None,
    training_completed=False,
) -> None:
    fatal_cleanup_errors = []
    if inference_manager is not None:
        try:
            ray.get(inference_manager.stop.remote())
        except Exception as exc:
            logger.warning(f"Failed to stop inference manager: {exc}")
        if inference_future is not None:
            try:
                ray.get(inference_future)
            except Exception as exc:
                fatal_cleanup_errors.append(("inference drain", exc))
                logger.error(
                    f"Inference manager run loop exited with error during cleanup: {exc}"
                )
        try:
            ray.get(
                inference_manager.flush_metrics.remote(
                    None, True, bool(training_completed)
                )
            )
        except Exception as exc:
            fatal_cleanup_errors.append(("final online serving AL flush", exc))
            logger.error(f"Final durable online serving AL flush failed: {exc}")

    if inference_engines:
        logger.info(f"Shutting down {len(inference_engines)} inference engine(s)...")
        shutdown_refs = []
        for engine in inference_engines:
            try:
                shutdown_refs.append(engine.shutdown.remote())
            except Exception as exc:
                logger.warning(f"Failed to initiate engine shutdown: {exc}")
        for ref in shutdown_refs:
            try:
                ray.get(ref, timeout=30)
            except Exception as exc:
                logger.warning(f"Engine shutdown timed out or failed: {exc}")

    if controller is not None:
        try:
            ray.get(controller.shutdown.remote(), timeout=60)
        except Exception as exc:
            logger.warning(f"Failed to shutdown controller queues: {exc}")

    mooncake_master_actor = getattr(args, "_mooncake_master_actor", None)
    if mooncake_master_actor is not None:
        try:
            ray.get(mooncake_master_actor.shutdown.remote(), timeout=10)
        except Exception as exc:
            logger.warning(f"Failed to shutdown mooncake master actor: {exc}")

    if fatal_cleanup_errors:
        labels = ", ".join(label for label, _ in fatal_cleanup_errors)
        raise RuntimeError(f"fatal training cleanup failure(s): {labels}") from fatal_cleanup_errors[0][1]


def training_loop(
    args,
    controller,
    inference_manager,
    train_group,
    inference_engines=None,
    dataset_size=None,
    eval_dataset_size=None,
):
    """Run the training loop with sync training and async inference.

    Training is synchronous - waits for each step to complete.
    Inference runs in background, continuously producing data.

    Each optimizer step (with draft_accumulation_steps dispatches):
      1. Controller dispatches per_dp_rank_batch_size * dp_size samples, accumulation_steps times
      2. Each DP rank receives per_dp_rank_batch_size * accumulation_steps samples total
      3. train_from_queue(num_batches=accumulation_steps) processes all micro-batches
      4. Optimizer steps after the last micro-batch

    completed_steps counts optimizer steps (consistent with lr_total_steps).

    Args:
        args: Configuration arguments.
        controller: AsyncTrainingController ray actor handle (dataset already loaded).
        inference_manager: AsyncInferenceManager ray actor handle.
        train_group: Training group with set_train_queues method.
        dataset_size: Number of training samples. If None, queried from controller.
        eval_dataset_size: Number of eval samples. If None, queried from controller. 0 means no eval.
    """
    if dataset_size is None:
        dataset_size = ray.get(controller.get_dataset_size.remote())
    if dataset_size <= 0:
        raise ValueError(
            f"Training dataset size is {dataset_size}. "
            f"Ensure controller.load_dataset() was called before run_training_loop()."
        )
    if eval_dataset_size is None:
        eval_dataset_size = ray.get(controller.get_eval_dataset_size.remote())

    num_steps = args.num_train_steps
    start_step = ray.get(train_group._actor_handlers[0].get_global_step.remote())
    _validate_resume_window(start_step, num_steps)
    validate_trajectory_export_config(
        args,
        num_steps=num_steps,
        start_step=start_step,
    )

    # ── Eval setup ──────────────────────────────────────────────
    eval_state = setup_eval(controller, train_group, args, eval_dataset_size)

    # Inference engine is alive. Run eval hs generation first.
    if eval_state.eval_enabled and not eval_state.eval_cache_loaded:
        generate_eval_cache(controller, train_group, eval_state)

    eval_interval = eval_state.eval_interval
    eval_enabled = eval_state.eval_enabled
    best_eval_score = eval_state.best_eval_score
    eval_history: dict[int, dict] = {}

    dp_size = (
        getattr(args, "dp_size", None) or args.training_num_nodes * args.training_num_gpus_per_node
    )
    accumulation_steps = getattr(args, "draft_accumulation_steps", 1)
    # steps_per_epoch in optimizer steps, pre-computed in auto_calculate_training_steps
    steps_per_epoch = getattr(args, "steps_per_epoch", dataset_size // args.global_batch_size)
    if steps_per_epoch == 0:
        steps_per_epoch = 1
    num_epochs = getattr(args, "num_epochs", 1)

    # Submit training data AFTER eval hs generation so that training prompts don't
    # leak into the inference pipeline during eval.
    _run_start_eval_and_submit_training_dataset(
        args,
        controller,
        train_group,
        start_step=start_step,
        steps_per_epoch=steps_per_epoch,
        eval_enabled=eval_enabled,
    )

    logger.info(
        f"Starting: num_steps={num_steps}, num_epochs={num_epochs}, "
        f"steps_per_epoch={steps_per_epoch}, global_batch_size={args.global_batch_size}, "
        f"accumulation_steps={accumulation_steps}, "
        f"dp_size={dp_size}, per_dp_rank_batch_size={args.per_dp_rank_batch_size}"
    )

    enable_perf = getattr(args, "enable_perf_metrics", True)
    prefetch_batches = max(accumulation_steps, getattr(args, "prefetch_depth", 0))

    completed_steps = start_step
    current_epoch = completed_steps // steps_per_epoch + 1
    steps_in_current_epoch = completed_steps % steps_per_epoch
    if start_step > 0:
        logger.info(f"Resuming from step {start_step} (epoch {current_epoch})")
    dispatch_attempts = 0
    consecutive_failures = 0
    queued_batches = 0
    last_saved_step: int | None = None
    previous_dispatch_wait: float | None = None
    progress = tqdm(total=num_steps, desc="Training", unit="step", initial=start_step)
    while completed_steps < num_steps:
        remaining_steps = min(
            num_steps - completed_steps,
            steps_per_epoch - steps_in_current_epoch,
        )
        target_queued_batches = min(
            prefetch_batches,
            remaining_steps * accumulation_steps,
        )
        if enable_perf:
            t_dispatch = time.time()
        status = None
        while queued_batches < target_queued_batches:
            dispatch_attempts += 1

            dispatched = ray.get(controller.try_dispatch_batch.remote())
            if dispatched:
                queued_batches += 1
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if queued_batches >= accumulation_steps:
                    # The current step can run while inference refills the pool.
                    target_queued_batches = queued_batches
                    consecutive_failures = 0
                    continue

                # Only fetch status when needed for logging or reload decision
                if dispatch_attempts % 100 == 0 or consecutive_failures >= 500:
                    status = ray.get(controller.get_full_status.remote())

                if dispatch_attempts % 100 == 0 and status is not None:
                    logger.debug(
                        f"Epoch {current_epoch}, Step {completed_steps}: "
                        f"dispatch failed {dispatch_attempts} times "
                        f"(consecutive={consecutive_failures}), "
                        f"pool_size={status['sample_pool_size']}, "
                        f"need={status['dispatch_batch_size']}"
                    )

                should_reload = False
                if steps_in_current_epoch >= steps_per_epoch:
                    should_reload = True
                elif (
                    consecutive_failures >= 500
                    and (completed_steps > 0 or queued_batches > 0)
                    and status is not None
                    and status["sample_pool_size"] < status["dispatch_batch_size"]
                    and status.get("prompt_buffer_size", 0) == 0
                ):
                    logger.warning(
                        f"Pool insufficient for dispatch "
                        f"(pool_size={status['sample_pool_size']}, "
                        f"need={status['dispatch_batch_size']}, "
                        f"{queued_batches}/{accumulation_steps} batches queued, "
                        f"{steps_in_current_epoch}/{steps_per_epoch} steps in epoch). "
                        f"Reloading dataset."
                    )
                    should_reload = True

                if should_reload:
                    if completed_steps < num_steps:
                        current_epoch += 1
                        steps_in_current_epoch = 0
                        consecutive_failures = 0
                        logger.info(f"Dataset exhausted, reloading (epoch {current_epoch})...")
                        ray.get(controller.reload_dataset.remote())
                    else:
                        logger.info("Max steps reached, stopping")
                        break

                time.sleep(0.01)
        else:
            # The current optimizer step is fully queued.
            if enable_perf:
                dispatch_wait = time.time() - t_dispatch
            else:
                dispatch_wait = 0.0

            train_futures = [
                actor.train_from_queue.remote(
                    step=completed_steps,
                    num_batches=accumulation_steps,
                )
                for actor in train_group._actor_handlers
            ]

            train_results = ray.get(train_futures)
            queued_batches -= accumulation_steps
            completed_steps += 1
            status = ray.get(controller.get_full_status.remote())

            # Log metrics from training (use rank 0's metrics - they're already all-reduced)
            metrics = train_results[0] if train_results and train_results[0] else {}
            metric_step = int(metrics.pop("_metrics_step", completed_steps))
            metric_dispatch_wait = (
                previous_dispatch_wait
                if metric_step != completed_steps and previous_dispatch_wait is not None
                else dispatch_wait
            )
            previous_dispatch_wait = dispatch_wait
            if metrics:
                # Add step counters for wandb x-axis (required in shared mode)
                metrics["train/step"] = metric_step
                metrics["inference/step"] = completed_steps

                # Add inference metrics (e2e_latency, spec metrics, etc.)
                inference_metrics = ray.get(
                    inference_manager.flush_metrics.remote(completed_steps)
                )
                metrics.update(inference_metrics)

                if enable_perf:
                    metrics["perf/dispatch_wait"] = metric_dispatch_wait
                    step_time = metrics.get("perf/step_time", 0)
                    if step_time > 0:
                        metrics["perf/train_capacity"] = args.global_batch_size / step_time
                    metrics["perf/sample_pool_size"] = status["sample_pool_size"]
                    metrics["perf/prompt_buffer_size"] = status["prompt_buffer_size"]
                    metrics["perf/inference_speed_window"] = status["inference_speed"]
                    metrics["perf/training_speed_window"] = status["training_speed"]

                    if metric_step % 5 == 0 or metric_step <= 5:
                        data_t = metrics.get("perf/data_time", 0)
                        compute_t = metrics.get("perf/compute_time", 0)
                        fwd_t = metrics.get("perf/forward_time", 0)
                        bwd_t = metrics.get("perf/backward_time", 0)
                        opt_t = metrics.get("perf/optimizer_time", 0)
                        logger.info(
                            f"TIMING step={metric_step}: "
                            f"step={step_time:.3f}s "
                            f"data={data_t:.3f}s "
                            f"compute={compute_t:.3f}s "
                            f"[fwd={fwd_t:.3f}s bwd={bwd_t:.3f}s opt={opt_t:.3f}s] "
                            f"dispatch={metric_dispatch_wait:.3f}s "
                            f"pool={status['sample_pool_size']} "
                            f"prompts={status['prompt_buffer_size']}"
                        )

                _write_training_metrics(metrics, metric_step, completed_steps)

            # ── Eval at explicit interval (if configured) ─────────
            # Skip if a checkpoint save is about to run (it will eval anyway)
            save_due = _is_checkpoint_step(args, completed_steps)
            trajectory_due = _is_trajectory_export_step(args, completed_steps)
            if _scheduled_eval_due(
                eval_interval,
                completed_steps,
                save_due=save_due,
                trajectory_due=trajectory_due,
            ):
                _run_eval_once(
                    completed_steps,
                    train_group,
                    eval_enabled,
                    getattr(args, "output_dir", None),
                    eval_history,
                )

            steps_in_current_epoch += 1
            dispatch_attempts = 0

            postfix = {
                "loss": f"{metrics.get('train/avg_loss', 0):.3f}",
                "acc": f"{metrics.get('train/avg_acc', 0):.3f}",
                "acc_len": f"{metrics.get('train/simulated_acc_len', 0):.2f}",
                "thru": f"{status['inference_speed']:.1f}",
            }
            if enable_perf:
                postfix["I"] = f"{metrics.get('perf/infer_capacity', 0):.1f}"
                postfix["T"] = f"{metrics.get('perf/train_capacity', 0):.1f}"
                postfix["wait"] = f"{dispatch_wait:.1f}s"
                postfix["pool"] = status["sample_pool_size"]
            postfix["epoch"] = f"{current_epoch}/{num_epochs}"
            # Set postfix before update so tqdm emits only one line
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)

            if save_due:
                eval_metrics = _run_eval_once(
                    completed_steps,
                    train_group,
                    eval_enabled,
                    getattr(args, "output_dir", None),
                    eval_history,
                )
                logger.info(f"Saving checkpoint at step {completed_steps}...")
                _save_training_checkpoint(args, train_group, completed_steps)
                last_saved_step = completed_steps
                best_eval_score = update_checkpoint_eval_meta(
                    args.checkpoint_dir, completed_steps, eval_metrics, best_eval_score
                )
                max_ckpts = getattr(args, "max_checkpoints", 0)
                if max_ckpts > 0:
                    _cleanup_old_checkpoints(
                        args.checkpoint_dir,
                        max_ckpts,
                        getattr(args, "checkpoint_milestone_steps", None),
                    )

            epoch_completed = steps_in_current_epoch >= steps_per_epoch
            if epoch_completed:
                logger.info(
                    f"Epoch {current_epoch} completed ({steps_in_current_epoch} steps). "
                    f"Total steps: {completed_steps}/{num_steps}"
                )

                if (
                    args.save_per_epoch
                    and args.checkpoint_dir
                    and last_saved_step != completed_steps
                ):
                    eval_metrics = _run_eval_once(
                        completed_steps,
                        train_group,
                        eval_enabled,
                        getattr(args, "output_dir", None),
                        eval_history,
                    )
                    logger.info(
                        f"Saving checkpoint at end of epoch {current_epoch} "
                        f"(step {completed_steps})..."
                    )
                    _save_training_checkpoint(args, train_group, completed_steps)
                    last_saved_step = completed_steps
                    best_eval_score = update_checkpoint_eval_meta(
                        args.checkpoint_dir, completed_steps, eval_metrics, best_eval_score
                    )
                    max_ckpts = getattr(args, "max_checkpoints", 0)
                    if max_ckpts > 0:
                        _cleanup_old_checkpoints(
                        args.checkpoint_dir,
                        max_ckpts,
                        getattr(args, "checkpoint_milestone_steps", None),
                    )

            if trajectory_due and completed_steps < num_steps:
                _export_trajectory_checkpoint(args, train_group, completed_steps)

            _maybe_sync_draft_weights(args, completed_steps, train_group, inference_engines)

            if epoch_completed:
                if completed_steps < num_steps:
                    current_epoch += 1
                    steps_in_current_epoch = 0
                    logger.info(f"Dataset exhausted, reloading (epoch {current_epoch})...")
                    ray.get(controller.reload_dataset.remote())
                else:
                    logger.info("Max steps reached")
                    break
            continue

        # Inner while broke (max steps reached during reload), break outer loop
        break

    final_train_results = train_group.flush_pending_train_metrics()
    if not isinstance(final_train_results, (list, tuple)):
        final_train_results = []
    final_metrics = final_train_results[0] if final_train_results and final_train_results[0] else {}
    if final_metrics:
        final_metric_step = int(final_metrics.pop("_metrics_step", completed_steps))
        final_metrics["train/step"] = final_metric_step
        final_metrics["inference/step"] = completed_steps
        if enable_perf and previous_dispatch_wait is not None:
            final_metrics["perf/dispatch_wait"] = previous_dispatch_wait
            step_time = final_metrics.get("perf/step_time", 0)
            if step_time > 0:
                final_metrics["perf/train_capacity"] = args.global_batch_size / step_time
        _write_training_metrics(final_metrics, final_metric_step, completed_steps)

    progress.close()

    if (
        args.checkpoint_dir
        and last_saved_step != completed_steps
        and getattr(args, "save_final_checkpoint", True)
    ):
        eval_metrics = _run_eval_once(
            completed_steps,
            train_group,
            eval_enabled,
            getattr(args, "output_dir", None),
            eval_history,
        )
        logger.info(f"Saving final checkpoint at step {completed_steps}...")
        _save_training_checkpoint(
            args,
            train_group,
            completed_steps,
            force_sync=True,
        )
        best_eval_score = update_checkpoint_eval_meta(
            args.checkpoint_dir, completed_steps, eval_metrics, best_eval_score
        )
        max_ckpts = getattr(args, "max_checkpoints", 0)
        if max_ckpts > 0:
            _cleanup_old_checkpoints(
                args.checkpoint_dir,
                max_ckpts,
                getattr(args, "checkpoint_milestone_steps", None),
            )

    if _is_trajectory_export_step(args, completed_steps):
        _export_trajectory_checkpoint(args, train_group, completed_steps)

    final_status = ray.get(controller.get_full_status.remote())
    logger.info(
        f"Training completed: {completed_steps} steps in {final_status['elapsed_seconds']:.1f}s | "
        f"avg inference={final_status['avg_inference_speed']:.1f} entries/s | "
        f"avg training={final_status['avg_training_speed']:.1f} entries/s"
    )


def run_training_loop(
    args,
    controller,
    inference_manager,
    train_group,
    inference_engines=None,
    dataset_size=None,
    eval_dataset_size=None,
):
    inference_future = inference_manager.run.remote()
    try:
        result = training_loop(
            args,
            controller,
            inference_manager,
            train_group,
            inference_engines=inference_engines,
            dataset_size=dataset_size,
            eval_dataset_size=eval_dataset_size,
        )
    except BaseException as primary_error:
        try:
            _safe_training_cleanup(
                args=args,
                controller=controller,
                inference_manager=inference_manager,
                inference_future=inference_future,
                inference_engines=inference_engines,
                training_completed=False,
            )
        except BaseException as cleanup_error:
            logger.exception(
                "Training cleanup also failed while preserving the primary exception"
            )
            if hasattr(primary_error, "add_note"):
                primary_error.add_note(
                    f"Cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}"
                )
        raise
    else:
        _safe_training_cleanup(
            args=args,
            controller=controller,
            inference_manager=inference_manager,
            inference_future=inference_future,
            inference_engines=inference_engines,
            training_completed=True,
        )
        return result
