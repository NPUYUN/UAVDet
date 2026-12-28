"""Regression tests for repvit-pan-mcn-v2-p2-haar-nwd-patch."""

from types import SimpleNamespace
import unittest

import torch

from uavdet.assignment import TinyNWDAssigner
from uavdet.models import CHECKPOINT_RECIPE, REPVIT_PATCH, REPVIT_PATCH_BASE, PatchRepViTDownsample, build_model


class TestPatch(unittest.TestCase):
    def test_parent_and_gradients(self):
        name, parent = REPVIT_PATCH, REPVIT_PATCH_BASE
        torch.manual_seed(0)
        ref = build_model(parent).eval()
        rng = torch.get_rng_state()
        torch.manual_seed(0)
        model = build_model(name).eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIn(name, CHECKPOINT_RECIPE)
        self.assertEqual(model.yaml["uavdet_variant"], name)
        self.assertEqual(sum(p.numel() for p in model.parameters()) -
                         sum(p.numel() for p in ref.parameters()), 2048)
        torch.testing.assert_close(model.stride, ref.stride)
        self.assertIsInstance(model.model[1], PatchRepViTDownsample)
        self.assertEqual(model.model[-1].f, [13, 16, 19])
        self.assertEqual(model.save, ref.save)
        new_weight = model.model[1].patch.weight
        assignment = TinyNWDAssigner
        with torch.no_grad():
            x = torch.rand(1, 3, 640, 640)
            torch.testing.assert_close(model(x)[0], ref(x)[0], atol=0, rtol=0)
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        batch = dict(img=torch.rand(2, 3, 112, 144), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.zeros(2, 1), bboxes=torch.tensor([[.45, .5, .4, .35], [.5, .5, .35, .4]]))
        loss, _ = model.train()(batch)
        self.assertIs(type(model.criterion.assigner), assignment)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(new_weight.grad).all())
        self.assertGreater(new_weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            new_weight.normal_(std=.03)
            before = model.eval()(batch["img"])[0]
            after = model.fuse(verbose=False)(batch["img"])[0]
            torch.testing.assert_close(after, before, rtol=1e-4, atol=2e-3)

    @torch.no_grad()
    def test_family_repvit_patch_positions(self):
        block = build_model(REPVIT_PATCH).eval().model[1]
        x = torch.randn(1, 16, 13, 17)
        original = block(x)
        for i in range(2):
            for j in range(2):
                block.patch.weight[2*i+j, 0, i, j] = 1
        padded = torch.nn.functional.pad(x, (0, 1, 0, 1))
        delta = block(x) - original
        torch.testing.assert_close(delta[:, :4], torch.nn.functional.pixel_unshuffle(padded[:, :1], 2))
