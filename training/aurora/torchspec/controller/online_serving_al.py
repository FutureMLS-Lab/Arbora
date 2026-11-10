
from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from numbers import Integral
from pathlib import Path

from torchspec.utils.logging import logger

_METRICS_ENV = "TORCHSPEC_ONLINE_SERVING_METRICS_PATH"
_DOMAIN_LEDGER_ENV = "TORCHSPEC_ONLINE_SERVING_DOMAIN_LEDGER_PATH"
_SCHEMA_VERSION = 2
_RAW_KEYS = (
    "completion_tokens",
    "spec_verify_ct",
    "spec_num_correct_drafts",
    "spec_num_proposed_drafts",
)


def _as_nonnegative_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"online serving metric {name!r} must be an integer, got {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError(f"online serving metric {name!r} must be nonnegative, got {value}")
    return value


def _load_prompt_ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}:{line_number}: {exc}") from exc
            raw_id = row.get("id")
            if not isinstance(raw_id, str) or not raw_id:
                raise ValueError(f"{path}:{line_number} requires non-empty string 'id'")
            if raw_id in seen:
                raise ValueError(f"duplicate id={raw_id!r} in {path}:{line_number}")
            seen.add(raw_id)
            ids.append(raw_id)
    return ids


def _load_domain_ledger(args, domain_ids_by_name: dict[str, int]) -> dict[str, int] | None:
    ledger_override = os.environ.get(_DOMAIN_LEDGER_ENV)
    if not domain_ids_by_name and not ledger_override:
        return None
    if not ledger_override:
        raise ValueError(f"online serving domain aggregation requires {_DOMAIN_LEDGER_ENV}")

    ledger_path = Path(ledger_override).expanduser()
    if not ledger_path.is_file():
        raise FileNotFoundError(f"online serving domain ledger not found: {ledger_path}")

    train_data_path = getattr(args, "train_data_path", None)
    if not isinstance(train_data_path, (str, os.PathLike)):
        raise ValueError("online serving domain ledger validation requires one train_data_path")
    train_path = Path(train_data_path).expanduser()
    if not train_path.is_file():
        raise FileNotFoundError(f"online serving prompt dataset not found: {train_path}")

    prompt_ids = _load_prompt_ids(train_path)
    expected_rows = _as_nonnegative_int(
        "online_serving_expected_ledger_rows",
        getattr(args, "online_serving_expected_ledger_rows", len(prompt_ids)),
    )
    if len(prompt_ids) != expected_rows:
        raise ValueError(
            f"online serving prompt dataset must contain {expected_rows} unique ids, "
            f"found {len(prompt_ids)}"
        )
    if not domain_ids_by_name or expected_rows % len(domain_ids_by_name):
        raise ValueError("online serving ledger rows must divide evenly across domain_map")
    expected_per_domain = expected_rows // len(domain_ids_by_name)

    domain_by_data_id: dict[str, int] = {}
    ledger_ids: list[str] = []
    domain_counts: Counter[str] = Counter()
    with ledger_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {ledger_path}:{line_number}: {exc}"
                ) from exc
            ledger_index = row.get("ledger_index")
            expected_index = line_number - 1
            if ledger_index != expected_index:
                raise ValueError(
                    f"non-contiguous ledger_index in {ledger_path}:{line_number}: "
                    f"expected {expected_index}, got {ledger_index!r}"
                )
            output_id = row.get("output_id")
            source_domain = row.get("source_domain")
            if not isinstance(output_id, str) or not output_id:
                raise ValueError(
                    f"{ledger_path}:{line_number} requires non-empty string 'output_id'"
                )
            if output_id in domain_by_data_id:
                raise ValueError(
                    f"duplicate output_id={output_id!r} in {ledger_path}:{line_number}"
                )
            if source_domain not in domain_ids_by_name:
                raise ValueError(
                    f"unknown source_domain={source_domain!r} in {ledger_path}:{line_number}"
                )
            ledger_ids.append(output_id)
            domain_by_data_id[output_id] = domain_ids_by_name[source_domain]
            domain_counts[source_domain] += 1

    if len(ledger_ids) != expected_rows:
        raise ValueError(
            f"online serving domain ledger must contain {expected_rows} unique output_ids, "
            f"found {len(ledger_ids)}"
        )
    if ledger_ids != prompt_ids:
        mismatch = next(
            (
                index,
                prompt_ids[index] if index < len(prompt_ids) else None,
                ledger_ids[index] if index < len(ledger_ids) else None,
            )
            for index in range(max(len(prompt_ids), len(ledger_ids)))
            if index >= len(prompt_ids)
            or index >= len(ledger_ids)
            or prompt_ids[index] != ledger_ids[index]
        )
        raise ValueError(
            "online serving domain ledger must cover the prompt dataset in identical order: "
            f"first_mismatch={mismatch}"
        )
    bad_counts = {
        name: domain_counts[name]
        for name in domain_ids_by_name
        if domain_counts[name] != expected_per_domain
    }
    if bad_counts:
        raise ValueError(
            f"online serving domain ledger must contain {expected_per_domain} rows per domain; "
            f"got {bad_counts}"
        )
    return domain_by_data_id


class OnlineServingALCollector:

    def __init__(self, args):
        self._offline_disabled = not bool(getattr(args, "train_with_decode", True))
        self._output_dir = getattr(args, "output_dir", None)
        domain_map = getattr(args, "domain_map", None) or {}
        self._domain_names: dict[int, str] = {}
        domain_ids_by_name: dict[str, int] = {}
        for name, raw_domain_id in domain_map.items():
            domain_id = _as_nonnegative_int(f"domain_map[{name!r}]", raw_domain_id)
            if domain_id in self._domain_names:
                raise ValueError(f"duplicate domain id {domain_id} in domain_map")
            domain_name = str(name)
            self._domain_names[domain_id] = domain_name
            domain_ids_by_name[domain_name] = domain_id
        self._domain_by_data_id = (
            None if self._offline_disabled else _load_domain_ledger(args, domain_ids_by_name)
        )
        num_train_steps = getattr(args, "num_train_steps", None)
        global_batch_size = getattr(args, "global_batch_size", None)
        num_epochs = getattr(args, "num_epochs", None)
        self._expected_training_examples: int | None = None
        self._expected_data_id_occurrences: int | None = None
        self._full_ledger_pass_contract = False
        if num_train_steps is not None and global_batch_size is not None:
            num_train_steps = _as_nonnegative_int("num_train_steps", num_train_steps)
            global_batch_size = _as_nonnegative_int(
                "global_batch_size", global_batch_size
            )
            self._expected_training_examples = num_train_steps * global_batch_size
        if num_epochs is not None:
            num_epochs = _as_nonnegative_int("num_epochs", num_epochs)
        if (
            self._domain_by_data_id is not None
            and self._expected_training_examples is not None
            and isinstance(num_epochs, int)
            and num_epochs > 0
            and self._expected_training_examples
            == len(self._domain_by_data_id) * num_epochs
        ):
            self._full_ledger_pass_contract = True
            self._expected_data_id_occurrences = num_epochs
        self._groups: dict[tuple[str, int], dict[str, int]] = {}
        self._group_engine_counts: dict[tuple[str, int], Counter[int]] = {}
        self._run_version_engine_counts: Counter[tuple[str, int]] = Counter()
        self._data_id_counts: Counter[str] = Counter()
        self._run_totals = {
            "request_count": 0,
            "completion_tokens_sum": 0,
            "spec_verify_ct_sum": 0,
            "spec_num_correct_drafts_sum": 0,
            "spec_num_proposed_drafts_sum": 0,
        }
        self._run_id = uuid.uuid4().hex
        self._flush_sequence = 0
        self._last_completed_step: int | None = None

    def record(self, entry, output: dict) -> None:
        if self._offline_disabled:
            return
        entry_metadata = getattr(entry, "metadata", None) or {}
        if entry_metadata.get("torchspec_eval_prefill") is True:
            return
        missing = [key for key in _RAW_KEYS if key not in output]
        if missing:
            raise RuntimeError(f"incomplete online serving AL counts; missing {missing}")

        output_metadata = output.get("metadata", {}) or {}
        draft_version = output_metadata.get("draft_weight_version")
        if not isinstance(draft_version, str) or not draft_version:
            raise RuntimeError("online serving AL requires actual draft_weight_version")
        if "inference_engine_rank" not in output_metadata:
            raise RuntimeError("online serving AL requires actual inference_engine_rank")
        inference_engine_rank = _as_nonnegative_int(
            "inference_engine_rank", output_metadata["inference_engine_rank"]
        )

        data_id = getattr(entry, "data_id", None)
        if not isinstance(data_id, str) or not data_id:
            raise RuntimeError("online serving AL requires a non-empty string data_id")
        if self._domain_by_data_id is not None:
            if data_id not in self._domain_by_data_id:
                raise RuntimeError(
                    f"online serving data_id={data_id!r} is absent from the frozen domain ledger"
                )
            domain_id = self._domain_by_data_id[data_id]
            if "domain_id" in entry_metadata:
                metadata_domain_id = _as_nonnegative_int(
                    "domain_id", entry_metadata["domain_id"]
                )
                if metadata_domain_id != domain_id:
                    raise RuntimeError(
                        f"online serving domain mismatch for data_id={data_id!r}: "
                        f"ledger={domain_id}, metadata={metadata_domain_id}"
                    )
        else:
            if "domain_id" not in entry_metadata:
                raise RuntimeError("online serving AL requires a frozen domain ledger or domain_id")
            domain_id = _as_nonnegative_int("domain_id", entry_metadata["domain_id"])
        if self._domain_names and domain_id not in self._domain_names:
            raise RuntimeError(f"online serving domain_id={domain_id} is absent from domain_map")

        values = {key: _as_nonnegative_int(key, output[key]) for key in _RAW_KEYS}
        if values["spec_verify_ct"] == 0:
            raise ValueError("online serving spec_verify_ct must be positive")
        if values["spec_num_correct_drafts"] > values["spec_num_proposed_drafts"]:
            raise ValueError("online serving correct draft count exceeds proposed count")
        group = self._groups.setdefault(
            (draft_version, domain_id),
            {
                "request_count": 0,
                "completion_tokens_sum": 0,
                "spec_verify_ct_sum": 0,
                "spec_num_correct_drafts_sum": 0,
                "spec_num_proposed_drafts_sum": 0,
            },
        )
        group["request_count"] += 1
        self._group_engine_counts.setdefault(
            (draft_version, domain_id), Counter()
        )[inference_engine_rank] += 1
        self._run_version_engine_counts[(draft_version, inference_engine_rank)] += 1
        self._data_id_counts[data_id] += 1
        self._run_totals["request_count"] += 1
        for key in _RAW_KEYS:
            group[f"{key}_sum"] += values[key]
            self._run_totals[f"{key}_sum"] += values[key]

    def _metrics_path(self) -> Path:
        override = os.environ.get(_METRICS_ENV)
        if override:
            return Path(override).expanduser()
        if not self._output_dir:
            raise ValueError(f"online serving AL requires output_dir or {_METRICS_ENV}")
        return Path(self._output_dir).expanduser() / "online_serving_metrics.jsonl"

    @staticmethod
    def _validated_step(completed_step: int | None) -> int | None:
        if completed_step is None:
            return None
        if isinstance(completed_step, bool) or not isinstance(completed_step, Integral):
            raise TypeError(f"completed_step must be an integer, got {completed_step!r}")
        completed_step = int(completed_step)
        if completed_step < 0:
            raise ValueError(f"completed_step must be nonnegative, got {completed_step}")
        return completed_step

    def flush(
        self,
        completed_step: int | None,
        *,
        final: bool = False,
        training_completed: bool = False,
    ) -> dict[str, float]:
        if self._offline_disabled:
            return {}
        completed_step = self._validated_step(completed_step)
        if completed_step is None:
            completed_step = self._last_completed_step
        if not self._groups and not final:
            self._last_completed_step = completed_step
            return {}

        flush_sequence = self._flush_sequence
        flush_kind = "final" if final else "step"
        records = []
        total_requests = 0
        total_completion = 0
        total_verify = 0
        total_correct = 0
        total_proposed = 0
        domain_totals: dict[int, dict[str, int]] = {}
        for (draft_version, domain_id), sums in sorted(self._groups.items()):
            verify_sum = sums["spec_verify_ct_sum"]
            proposed_sum = sums["spec_num_proposed_drafts_sum"]
            record = {
                "schema_version": _SCHEMA_VERSION,
                "record_type": "online_serving_al_window",
                "run_id": self._run_id,
                "flush_sequence": flush_sequence,
                "flush_kind": flush_kind,
                "flush_after_optimizer_step": completed_step,
                "draft_version": draft_version,
                "domain_id": domain_id,
                "domain": self._domain_names.get(domain_id, str(domain_id)),
                **sums,
                "inference_engine_request_counts": {
                    str(rank): count
                    for rank, count in sorted(
                        self._group_engine_counts[(draft_version, domain_id)].items()
                    )
                },
                "pooled_spec_accept_length": sums["completion_tokens_sum"] / verify_sum,
                "pooled_spec_accept_rate": (
                    sums["spec_num_correct_drafts_sum"] / proposed_sum
                    if proposed_sum
                    else 0.0
                ),
            }
            records.append(record)
            total_requests += sums["request_count"]
            total_completion += sums["completion_tokens_sum"]
            total_verify += verify_sum
            total_correct += sums["spec_num_correct_drafts_sum"]
            total_proposed += proposed_sum
            domain_sum = domain_totals.setdefault(
                domain_id, {"completion_tokens_sum": 0, "spec_verify_ct_sum": 0}
            )
            domain_sum["completion_tokens_sum"] += sums["completion_tokens_sum"]
            domain_sum["spec_verify_ct_sum"] += verify_sum

        if final:
            run_verify = self._run_totals["spec_verify_ct_sum"]
            run_proposed = self._run_totals["spec_num_proposed_drafts_sum"]
            occurrence_histogram = Counter(self._data_id_counts.values())
            observed_occurrences = list(self._data_id_counts.values())
            ledger_size = (
                len(self._domain_by_data_id)
                if self._domain_by_data_id is not None
                else None
            )
            version_engine_counts = {}
            for (version, rank), count in sorted(self._run_version_engine_counts.items()):
                version_engine_counts.setdefault(version, {})[str(rank)] = count
            records.append(
                {
                    "schema_version": _SCHEMA_VERSION,
                    "record_type": "online_serving_al_run_final",
                    "run_id": self._run_id,
                    "flush_sequence": flush_sequence,
                    "flush_kind": flush_kind,
                    "flush_after_optimizer_step": completed_step,
                    "training_completed": bool(training_completed),
                    "tail_group_count": len(self._groups),
                    **self._run_totals,
                    "final_tail_request_count": total_requests,
                    "final_tail_completion_tokens_sum": total_completion,
                    "final_tail_spec_verify_ct_sum": total_verify,
                    "final_tail_spec_num_correct_drafts_sum": total_correct,
                    "final_tail_spec_num_proposed_drafts_sum": total_proposed,
                    "domain_ledger_size": ledger_size,
                    "unique_data_id_count": len(self._data_id_counts),
                    "domain_ledger_fully_covered": (
                        set(self._data_id_counts) == set(self._domain_by_data_id)
                        if self._domain_by_data_id is not None
                        else None
                    ),
                    "expected_training_example_count": self._expected_training_examples,
                    "full_ledger_pass_contract": self._full_ledger_pass_contract,
                    "expected_data_id_occurrences": self._expected_data_id_occurrences,
                    "min_data_id_occurrences": (
                        min(observed_occurrences) if observed_occurrences else None
                    ),
                    "max_data_id_occurrences": (
                        max(observed_occurrences) if observed_occurrences else None
                    ),
                    "data_id_occurrence_histogram": {
                        str(occurrences): count
                        for occurrences, count in sorted(occurrence_histogram.items())
                    },
                    "draft_version_engine_request_counts": version_engine_counts,
                    "pooled_spec_accept_length": (
                        self._run_totals["completion_tokens_sum"] / run_verify
                        if run_verify
                        else None
                    ),
                    "pooled_spec_accept_rate": (
                        self._run_totals["spec_num_correct_drafts_sum"]
                        / run_proposed
                        if run_proposed
                        else None
                    ),
                }
            )

        path = self._metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        ).encode()
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            written = os.write(fd, payload)
            if written != len(payload):
                raise OSError(
                    "short append to durable online serving JSONL: "
                    f"wrote {written}/{len(payload)} bytes"
                )
            os.fsync(fd)
        finally:
            os.close(fd)

        domain_als = {}
        domain_al_payload = {}
        for domain_id, sums in sorted(domain_totals.items()):
            if not sums["spec_verify_ct_sum"]:
                continue
            domain_name = self._domain_names.get(domain_id, str(domain_id))
            domain_al = sums["completion_tokens_sum"] / sums["spec_verify_ct_sum"]
            domain_als[domain_id] = domain_al
            domain_al_payload[domain_name] = domain_al
        macro5 = None
        if len(self._domain_names) == 5 and set(domain_als) == set(self._domain_names):
            macro5 = sum(domain_als.values()) / 5

        logger.info(
            "ONLINE_SERVING_AL "
            + json.dumps(
                {
                    "run_id": self._run_id,
                    "flush_sequence": flush_sequence,
                    "flush_kind": flush_kind,
                    "flush_after_optimizer_step": completed_step,
                    "training_completed": bool(training_completed) if final else None,
                    "request_count": total_requests,
                    "completion_tokens_sum": total_completion,
                    "spec_verify_ct_sum": total_verify,
                    "spec_num_correct_drafts_sum": total_correct,
                    "spec_num_proposed_drafts_sum": total_proposed,
                    "run_request_count": self._run_totals["request_count"],
                    "run_completion_tokens_sum": self._run_totals[
                        "completion_tokens_sum"
                    ],
                    "run_spec_verify_ct_sum": self._run_totals[
                        "spec_verify_ct_sum"
                    ],
                    "run_spec_num_correct_drafts_sum": self._run_totals[
                        "spec_num_correct_drafts_sum"
                    ],
                    "run_spec_num_proposed_drafts_sum": self._run_totals[
                        "spec_num_proposed_drafts_sum"
                    ],
                    "unique_data_id_count": len(self._data_id_counts),
                    "data_id_occurrence_histogram": {
                        str(occurrences): count
                        for occurrences, count in sorted(
                            Counter(self._data_id_counts.values()).items()
                        )
                    },
                    "domain_pooled_spec_accept_length": domain_al_payload,
                    "macro5_pooled_spec_accept_length": macro5,
                    "pooled_spec_accept_length": (
                        total_completion / total_verify if total_verify else None
                    ),
                    "pooled_spec_accept_rate": (
                        total_correct / total_proposed if total_proposed else None
                    ),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        self._groups.clear()
        self._group_engine_counts.clear()
        self._flush_sequence += 1
        self._last_completed_step = completed_step
        if not total_verify:
            return {}
        metrics = {
            "inference/pooled_spec_accept_length": total_completion / total_verify,
            "inference/pooled_spec_accept_rate": (
                total_correct / total_proposed if total_proposed else 0.0
            ),
        }
        for domain_id, domain_al in domain_als.items():
            domain_name = self._domain_names.get(domain_id, str(domain_id))
            metrics[f"inference/domain_{domain_name}_pooled_spec_accept_length"] = domain_al
        if macro5 is not None:
            metrics["inference/macro5_pooled_spec_accept_length"] = macro5
        return metrics
