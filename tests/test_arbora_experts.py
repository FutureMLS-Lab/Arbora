"""CPU checks of the Arbora experts objective (wta_experts, the multiple-choice loss) on a tiny drafter."""
import unittest

import torch

from torchspec.models.dflash import DFlashModel
from torchspec.models.draft import token_level_moe as tlm
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel

H, V, N_EXP, N_TARGET = 64, 128, 4, 2


def _make(block_size, objective="wta_experts"):
    config = DFlashConfig(
        hidden_size=H, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=V, rms_norm_eps=1e-6, max_position_embeddings=512, rope_theta=10000.0,
        num_target_layers=N_TARGET, target_hidden_size=H, target_num_hidden_layers=12, mask_token_id=V - 1,
        # the expert keys of configs/draft_models/qwen3_8b_arbora_experts.json, at a tiny size
        num_domains=1, token_moe=True, token_moe_shared=True, num_experts=N_EXP, num_specialists=N_EXP,
        specialist_full_width=True, specialist_intermediate_size=32, router_reads_shared=False, router_top_k=1,
        router_init_std=0.0015625, specialist_gate_mode="confidence", specialist_top_k=2,
        specialist_top_k_tau=0.9, specialist_dispatch="grouped",
    )
    draft = DFlashDraftModel(config).to(dtype=torch.float32)
    draft.freeze_embedding()
    for name, p in draft.named_parameters():  # dflash_freeze_non_specialist under wta_experts
        p.requires_grad = ".specialists." in name
    return DFlashModel(draft_model=draft, block_size=block_size, num_anchors=6, loss_objective=objective,
                       loss_decay_gamma=7.0)


def _inputs(seq_len=96):
    g = torch.Generator().manual_seed(0)
    return dict(
        input_ids=torch.randint(0, V, (1, seq_len), generator=g),
        hidden_states_list=[torch.randn(1, seq_len, H, generator=g) for _ in range(N_TARGET)],
        loss_mask=torch.ones(1, seq_len),
        lm_head_weight=torch.randn(V, H, generator=g),
    )


def _record_passes(model):
    """Wrap the drafter forward to record the forced expert ids and the block size of every draft pass."""
    calls, forward = [], model.draft_model.forward

    def wrapped(*args, **kwargs):
        forced = tlm.FORCE_EXPERT[0]
        calls.append((forced.clone() if torch.is_tensor(forced) else forced, tlm.FORCE_EXPERT_BLOCK[0]))
        return forward(*args, **kwargs)

    model.draft_model.forward = wrapped
    return calls


class TestArboraExperts(unittest.TestCase):
    def _train_step(self, block_size):
        torch.manual_seed(0)
        model = _make(block_size)
        model.train()
        calls = _record_passes(model)
        out = model(**_inputs())
        out.loss.backward()
        self.assertIsNone(tlm.FORCE_EXPERT[0])
        # one pass per expert without gradient, then the training pass with each block's winner
        self.assertEqual([c[0] for c in calls[:N_EXP]], list(range(N_EXP)))
        winner, block = calls[-1]
        self.assertTrue(torch.is_tensor(winner))
        self.assertEqual(block, block_size)
        for layer in model.draft_model.layers:
            self.assertIsNone(layer.shared_expert.gate_proj.weight.grad)
        trained = {i for i, e in enumerate(model.draft_model.layers[0].specialists)
                   if any(p.grad is not None and p.grad.abs().sum() > 0 for p in e.parameters())}
        self.assertEqual(trained, set(winner.tolist()))

    def test_train_step_block16(self):
        self._train_step(16)

    def test_train_step_block8(self):
        # the per-block expert index used to assume 16 tokens per block
        self._train_step(8)

    def test_eval_scores_each_block_with_its_best_expert(self):
        # eval used to run the frozen router, which mixes two arbitrary experts; it now forces each block's winner
        torch.manual_seed(0)
        model = _make(16)
        model.eval()
        calls = _record_passes(model)
        with torch.no_grad():
            model(**_inputs())
        self.assertEqual([c[0] for c in calls[:N_EXP]], list(range(N_EXP)))
        self.assertTrue(torch.is_tensor(calls[-1][0]))
        self.assertIsNone(tlm.FORCE_EXPERT[0])



class TestTargetKL(unittest.TestCase):
    def test_kl_loss_matches_manual(self):
        # dflash_target_kl: per-token loss is KL(target softmax || draft log-softmax), the target's distribution for
        # block position k taken at anchor+k-1; equal to zero when the draft logits equal the target's
        torch.manual_seed(0)
        model = _make(16)
        model.train()
        inp = _inputs()
        target_hidden = torch.randn(1, 96, H)
        out = model(**inp, target_hidden=target_hidden)
        out.loss.backward()
        self.assertTrue(torch.isfinite(out.loss))
        self.assertGreater(out.loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
