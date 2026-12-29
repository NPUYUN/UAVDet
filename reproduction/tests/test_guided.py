"""Independent ablations against the single Patch and BoxDetail checkpoints."""

from types import SimpleNamespace
import unittest

import torch

from uavdet.assignment import TinyNWDAssigner
from uavdet.mcn import P2GuidedConcat
from uavdet.models import PatchRepViTDownsample
from uavdet.models import CHECKPOINT_RECIPE, REPVIT_P2_GUIDED, REPVIT_PATCH, build_model


class TestGuided(unittest.TestCase):
    def test_parent_initialization_and_gradients(self):
        name, base = REPVIT_P2_GUIDED, REPVIT_PATCH
        torch.manual_seed(0)
        ref = build_model(base).eval()
        rng = torch.get_rng_state()
        torch.manual_seed(0)
        model = build_model(name).eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIn(name, CHECKPOINT_RECIPE)
        self.assertEqual(model.yaml["uavdet_variant"], name)
        self.assertEqual([m.f for m in model.model], [m.f for m in ref.model])
        self.assertEqual(model.stride.tolist(), ref.stride.tolist())
        self.assertEqual(model.save, ref.save)
        self.assertIsInstance(model.model[1], PatchRepViTDownsample)
        self.assertNotIsInstance(model.model[3], PatchRepViTDownsample)
        self.assertIsInstance(model.model[12], P2GuidedConcat)
        key, assigner = "model.12.inject.weight", TinyNWDAssigner
        state = model.state_dict()
        weight = dict(model.named_parameters())[key]
        self.assertEqual(weight.numel(), 2048)
        self.assertEqual(state.pop(key).count_nonzero().item(), 0)
        torch.testing.assert_close(state, ref.state_dict(), atol=0, rtol=0)
        with torch.no_grad():
            x = torch.rand(1, 3, 384, 640)
            torch.testing.assert_close(model(x), ref(x), atol=0, rtol=0)
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        batch = dict(img=torch.rand(2, 3, 128, 160), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.zeros(2, 1), bboxes=torch.tensor([[.4, .6, .2, .3], [.5, .5, .3, .2]]))
        loss, _ = model.train()(batch)
        self.assertIs(type(model.criterion.assigner), assigner)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertFalse([k for k, p in model.named_parameters() if p.requires_grad and p.grad is None])
        self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertGreater(weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            weight.normal_(std=.02)
            before = model.eval()(batch["img"])[0]
            after = model.fuse(verbose=False)(batch["img"])[0]
            torch.testing.assert_close(after, before, atol=2e-3, rtol=1e-4)

    @torch.no_grad()
    def test_guided_zero_cell_mean(self):
        layer = P2GuidedConcat()
        layer.inject.weight.normal_(std=.1)
        for h, w in ((12, 16), (13, 17)):
            x = torch.randn(1, 32, h, w)
            correction = layer.correction(x)
            self.assertGreater(correction.abs().max().item(), 0)
            means = torch.nn.functional.avg_pool2d(correction, 2, 2, ceil_mode=True)
            torch.testing.assert_close(means, torch.zeros_like(means), rtol=0, atol=1e-6)
            self.assertEqual(layer.correction(torch.ones_like(x)).count_nonzero().item(), 0)
