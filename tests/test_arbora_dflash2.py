"""DFlash2 in this version: a DFlash drafter loaded into DFlash2 drafts the same, and the path-scorer (tree)
selector objective trains only the selector."""
import unittest

import torch

from torchspec.models.dflash import DFlashModel
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel

H, V, T = 64, 128, 2
COMMON = dict(hidden_size=H, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, vocab_size=V, rms_norm_eps=1e-6, max_position_embeddings=512,
              rope_theta=10000.0, num_target_layers=T, target_hidden_size=H, target_num_hidden_layers=12,
              target_layer_ids=[2, 6], mask_token_id=V - 1)


def _inputs(seq_len=96):
    g = torch.Generator().manual_seed(1)
    return dict(input_ids=torch.randint(0, V, (1, seq_len), generator=g),
                hidden_states_list=[torch.randn(1, seq_len, H, generator=g) for _ in range(T)],
                loss_mask=torch.ones(1, seq_len), lm_head_weight=torch.randn(V, H, generator=g))


def _pair():
    torch.manual_seed(0)
    d1 = DFlashDraftModel(DFlashConfig(**COMMON)).float()
    d2 = DFlash2DraftModel(DFlash2Config(**COMMON, block_size=16, conv_group_size=16, selector_rank=16,
                                         selector_top_k=4)).float()
    missing, unexpected = d2.load_state_dict(d1.state_dict(), strict=False)
    assert not unexpected
    assert all(".attention_conv." in k or ".mlp_conv." in k or k.startswith("candidate_selector.") for k in missing)
    return d1, d2


class TestArboraDFlash2(unittest.TestCase):
    def test_dflash_weights_in_dflash2_draft_the_same(self):
        d1, d2 = _pair()
        outs = []
        for model in (DFlashModel(draft_model=d1, block_size=16, num_anchors=6),
                      DFlash2Model(draft_model=d2, block_size=16, num_anchors=6)):
            model.eval()
            model._sample_anchor_positions = DFlashModel._sample_anchor_positions.__get__(model)
            torch.manual_seed(2)
            with torch.no_grad():
                outs.append(model(**_inputs()))
        torch.testing.assert_close(outs[0].loss_per_position, outs[1].loss_per_position)

    def test_tree_objective_trains_only_the_selector(self):
        _, d2 = _pair()
        model = DFlash2Model(draft_model=d2, block_size=16, num_anchors=6, selector_objective="tree")
        model.train()
        for name, parameter in d2.named_parameters():
            parameter.requires_grad = "candidate_selector." in name
        out = model(**_inputs())
        self.assertIn("selector_tree_accepted", out.loss_components)
        out.loss_terms[0].backward()
        trained = {n.split(".")[0] for n, p in d2.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        self.assertEqual(trained, {"candidate_selector"})


if __name__ == "__main__":
    unittest.main()
