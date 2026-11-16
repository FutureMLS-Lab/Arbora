"""Expected differences from upstream TorchSpec tests in this version, and CPU-only import stubs.

Upstream test files are kept unchanged so that upstream merges stay clean; the tests below exercise
interfaces this version changed on purpose and are marked as expected failures with the reason.
"""

import sys

import pytest

# mooncake needs libcuda at import time; without a GPU driver the CPU tests use a stand-in module.
try:
    import mooncake.store  # noqa: F401
except ImportError:
    import types
    from unittest import mock

    sys.modules["mooncake"] = types.ModuleType("mooncake")
    sys.modules["mooncake.store"] = mock.MagicMock()

_REASONS = {
    "tests/test_dflash.py": "this version keeps its own DFlash wrapper: named-tuple outputs, its own anchor sampling and per-micro-batch loss mean; L1 distillation not ported (see arbora/CHANGES.md)",
    "tests/test_dflash2.py": "this version's DFlash wrapper returns named tuples with more fields (acceptance length, loss terms)",
    "tests/test_dspark.py": "DSpark / K3 MLA drafters are not supported in this version (arbora/CHANGES.md)",
    "tests/test_loop_cleanup.py": "the training loop and controller take extra arguments here (eval of every row, online serving metrics)",
    "tests/test_sgl_engine_decode.py": "decode mode here requires the served draft weight_version in every response",
    "tests/test_mooncake_force_delete.py": "every sample's four keys are deleted, including the optional ones",
    "tests/test_mooncake_master.py": "mooncake_master is also looked for inside the pip package",
}

_EXPECTED_DIFFERENCES = {
    "tests/test_dflash.py::TestDFlashVerifierNorm::test_forward_drops_last_hidden_states_for_a_ce_only_objective",
    "tests/test_dflash.py::TestDFlashVerifierNorm::test_forward_leaves_last_hidden_states_untouched_without_a_norm",
    "tests/test_dflash.py::TestDFlashVerifierNorm::test_forward_normalizes_last_hidden_states",
    "tests/test_dflash2.py::TestDFlash2Forward::test_all_masked_batch_has_zero_losses",
    "tests/test_dflash2.py::TestDFlash2Forward::test_gradients_reach_convolutions_and_selector",
    "tests/test_dflash.py::TestAnchorSampling::test_requires_adjacent_supervision",
    "tests/test_dflash.py::TestDFlashDraftModel::test_forward_shapes",
    "tests/test_dflash.py::TestDFlashDraftModel::test_forward_with_noise_embedding",
    "tests/test_dflash.py::TestDFlashL1Loss::test_l1_changes_loss_vs_ce_only",
    "tests/test_dflash.py::TestDFlashL1Loss::test_l1_forward_finite_and_grad",
    "tests/test_dflash.py::TestDFlashL1Loss::test_l1_requires_last_hidden_states",
    "tests/test_dflash.py::TestDFlashL1Loss::test_uses_target_hidden_states_tracks_the_l1_weight",
    "tests/test_dflash.py::TestDFlashModelForward::test_forward_produces_loss_and_acc",
    "tests/test_dflash.py::TestDFlashTrainerAggregation::test_aggregate_eval_metrics_uses_exact_scalar_reduction",
    "tests/test_dflash.py::TestDFlashVerifierNorm::test_init_does_not_request_the_norm_for_a_ce_only_objective",
    "tests/test_dflash.py::TestDFlashVerifierNorm::test_init_requests_the_norm_and_wires_it_for_forward",
    "tests/test_dflash.py::TestDFlashVsEagle3Architecture::test_dflash_block_parallel_vs_sequential",
    "tests/test_dflash.py::TestExtraLossComponentAggregation::test_components_in_eval_metrics",
    "tests/test_dspark.py::TestDSparkForward::test_all_masked_is_zero",
    "tests/test_dspark.py::TestDSparkForward::test_ce_only_without_target",
    "tests/test_dspark.py::TestDSparkForward::test_grad_flow_and_frozen_embedding",
    "tests/test_dspark.py::TestDSparkForward::test_internal_loss_identity",
    "tests/test_dspark.py::TestDSparkForward::test_next_token_convention_all_slots_supervised",
    "tests/test_dspark.py::TestDSparkForward::test_returns_loss_terms_with_detached_components",
    "tests/test_dspark.py::TestDSparkTargetHiddenStates::test_a_ce_only_model_runs_without_last_hidden_states",
    "tests/test_dspark.py::TestDSparkTargetHiddenStates::test_l1_alone_reads_the_target_distribution",
    "tests/test_loop_cleanup.py::TestTrainingLoopCleanup::test_run_training_loop_finally_runs_cleanup_on_exception",
    "tests/test_loop_cleanup.py::TestTrainingLoopCleanup::test_run_training_loop_finally_runs_cleanup_on_success",
    "tests/test_loop_cleanup.py::TestTrainingLoopCleanup::test_safe_cleanup_skips_mooncake_shutdown_when_actor_missing",
    "tests/test_loop_cleanup.py::TestTrainingLoopCleanup::test_safe_cleanup_stops_inference_and_shutdowns_mooncake_actor",
    "tests/test_loop_cleanup.py::test_generate_eval_cache_dispatches_and_finalizes",
    "tests/test_loop_cleanup.py::test_generate_eval_cache_interleaves_refill_and_drain_without_stalling",
    "tests/test_loop_cleanup.py::test_generate_eval_cache_times_out_when_eval_never_arrives",
    "tests/test_mooncake_force_delete.py::TestRemoveEagle3Tensors::test_success",
    "tests/test_mooncake_master.py::TestResolveMooncakeMasterBin::test_falls_back_to_default_path",
    "tests/test_sgl_engine_decode.py::test_generate_with_decode_drops_leading_stop_token_completions",
    "tests/test_sgl_engine_decode.py::test_generate_with_decode_passes_min_new_tokens",
    "tests/test_sgl_engine_decode.py::test_generate_with_decode_passes_stop_token_ids",
    "tests/test_sgl_engine_decode.py::test_generate_with_decode_preserves_batch_positions_when_skipping_prompts",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.nodeid in _EXPECTED_DIFFERENCES:
            reason = _REASONS[item.nodeid.split("::")[0]]
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False))
