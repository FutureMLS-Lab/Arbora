"""Arbora experts on DFlash2: the multiple-choice objective drafts each expert pass with the path selector's chain
and trains only each block's winning expert; the serving export names the expert model."""
import unittest

import torch

from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft import token_level_moe as tlm
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel

H, V, T, N_EXP = 64, 128, 2, 4
EXPERTS = dict(num_domains=1, token_moe=True, token_moe_shared=True, num_experts=N_EXP, num_specialists=N_EXP,
               specialist_full_width=True, specialist_intermediate_size=32, router_reads_shared=False,
               router_top_k=1, router_init_std=0.0015625, specialist_gate_mode="confidence", specialist_top_k=2,
               specialist_top_k_tau=0.9, specialist_dispatch="grouped")


def _make():
    torch.manual_seed(0)
    config = DFlash2Config(
        hidden_size=H, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=V, rms_norm_eps=1e-6, max_position_embeddings=512, rope_theta=10000.0, num_target_layers=T,
        target_hidden_size=H, target_num_hidden_layers=12, target_layer_ids=[2, 6], mask_token_id=V - 1,
        block_size=16, conv_group_size=16, selector_rank=16, selector_top_k=4, **EXPERTS)
    draft = DFlash2DraftModel(config).float()
    for name, parameter in draft.named_parameters():  # dflash_freeze_non_specialist under wta_experts
        parameter.requires_grad = ".specialists." in name
    return draft, DFlash2Model(draft_model=draft, block_size=16, num_anchors=6, loss_objective="wta_experts",
                               loss_decay_gamma=7.0)


def _inputs(seq_len=96):
    g = torch.Generator().manual_seed(1)
    return dict(input_ids=torch.randint(0, V, (1, seq_len), generator=g),
                hidden_states_list=[torch.randn(1, seq_len, H, generator=g) for _ in range(T)],
                loss_mask=torch.ones(1, seq_len), lm_head_weight=torch.randn(V, H, generator=g))


class TestArboraDFlash2Experts(unittest.TestCase):
    def test_train_step_trains_only_winners(self):
        draft, model = _make()
        model.train()
        calls, forward = [], draft.forward

        def wrapped(*args, **kwargs):
            forced = tlm.FORCE_EXPERT[0]
            calls.append(forced.clone() if torch.is_tensor(forced) else forced)
            return forward(*args, **kwargs)

        draft.forward = wrapped
        out = model(**_inputs())
        out.loss_terms[0].backward()
        self.assertEqual(calls[:N_EXP], list(range(N_EXP)))
        winner = calls[-1]
        self.assertTrue(torch.is_tensor(winner))
        self.assertIn("selector_loss", out.loss_components)
        trained = {i for i, e in enumerate(draft.layers[0].specialists)
                   if any(p.grad is not None and p.grad.abs().sum() > 0 for p in e.parameters())}
        self.assertEqual(trained, set(winner.tolist()))
        for name, parameter in draft.named_parameters():
            if ".specialists." not in name:
                self.assertIsNone(parameter.grad, name)

    def test_selector_chain_starts_at_the_anchor(self):
        draft, model = _make()
        tgt = torch.randint(0, V, (1, 3, 16))
        pred, ce = model._wta_pass_predictions(torch.randn(1, 3 * 16, H), torch.randn(V, H), tgt)
        self.assertTrue(torch.equal(pred[..., 0], tgt[..., 0]))
        self.assertEqual(ce.shape, tgt.shape)

    def test_serving_export_names_the_expert_model(self):
        draft, _ = _make()
        config = draft.config_for_serving()
        self.assertEqual(config["architectures"], ["DFlash2ExDDraftModel"])
        self.assertEqual(config["num_specialists"], N_EXP)
        self.assertEqual(config["specialist_intermediate_size"], 32)
        keys = draft.state_dict_for_serving()
        self.assertIn("layers.0.shared_expert.gate_proj.weight", keys)
        self.assertIn("layers.0.specialists.3.down_proj.weight", keys)
        self.assertIn("layers.0.token_router.bias", keys)
        self.assertIn("fc.weight", keys)


if __name__ == "__main__":
    unittest.main()
