"""RepViT Guided keeps its geometry and NWD while adding a P2 classification skip."""

from types import SimpleNamespace
import unittest

import torch

from uavdet.assignment import TinyNWDAssigner
from uavdet.mcn import P2GuidedConcat
from uavdet.models import (
    CHECKPOINT_RECIPE, P2ClassSkipHead, REPVIT_GUIDED_CLS, REPVIT_P2_GUIDED, build_model,
)


class TestGuidedCls(unittest.TestCase):
    def test_identity_and_isolation(self):
        torch.manual_seed(7)
        ref = build_model(REPVIT_P2_GUIDED).eval()
        end = torch.get_rng_state()
        torch.manual_seed(7)
        model = build_model(REPVIT_GUIDED_CLS).eval()
        self.assertTrue(torch.equal(end, torch.get_rng_state()))
        self.assertIn(REPVIT_GUIDED_CLS, CHECKPOINT_RECIPE)
        self.assertEqual(model.yaml["uavdet_variant"], REPVIT_GUIDED_CLS)
        self.assertIsInstance(model.model[12], P2GuidedConcat)
        head = model.model[-1]
        self.assertIsInstance(head, P2ClassSkipHead)
        self.assertEqual(head.f, [13, 16, 19, 2])
        self.assertEqual(model.stride.tolist(), [4, 8, 16])
        state = model.state_dict()
        weight = state.pop("model.20.cls_skip.weight")
        self.assertEqual(weight.numel(), 1024)
        self.assertEqual(weight.count_nonzero().item(), 0)
        torch.testing.assert_close(state, ref.state_dict(), atol=0, rtol=0)
        with torch.no_grad():
            x = torch.randn(1, 3, 192, 320)
            before = ref(x)
            torch.testing.assert_close(model(x), before, atol=0, rtol=0)
            head.cls_skip.weight.normal_(std=.1)
            decoded, after = model(x)
            n = 4 * head.reg_max
            self.assertFalse(torch.equal(after[0][:, n:], before[1][0][:, n:]))
            torch.testing.assert_close(after[0][:, :n], before[1][0][:, :n], atol=0, rtol=0)
            torch.testing.assert_close(after[1:], before[1][1:], atol=0, rtol=0)
            torch.testing.assert_close(model.fuse(verbose=False)(x)[0], decoded, atol=2e-3, rtol=1e-4)

    def test_backward(self):
        model = build_model(REPVIT_GUIDED_CLS).train()
        model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5)
        batch = dict(img=torch.rand(2, 3, 128, 160), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.zeros(2, 1), bboxes=torch.tensor([[.4, .6, .2, .3], [.5, .5, .3, .2]]))
        loss, _ = model(batch)
        self.assertIs(type(model.criterion.assigner), TinyNWDAssigner)
        loss.sum().backward()
        grad = model.model[-1].cls_skip.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertFalse([k for k, p in model.named_parameters() if p.requires_grad and p.grad is None])
