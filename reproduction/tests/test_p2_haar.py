"""Test the P3 to P2 upsampling change independently of prior P4 trials."""

import unittest

import torch
from torch.nn import functional as F

from uavdet.mcn import HaarDetailUpsample, P2_HAAR_BASES
from uavdet.models import CHECKPOINT_RECIPE, build_model


class TestHaarDetailUpsample(unittest.TestCase):
    def test_subpixels_and_mean(self):
        op = HaarDetailUpsample(2)
        x = torch.randn(2, 2, 7, 11)
        nearest = F.interpolate(x, scale_factor=2, mode="nearest")
        torch.testing.assert_close(op(x), nearest, atol=0, rtol=0)
        with torch.no_grad():
            op.detail.weight[0, 0, 1, 1] = 2
            op.detail.weight[4, 0, 1, 1] = 2
        y = op(x)
        diff = y - nearest
        expected = x - F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        for i in range(2):
            for j in range(2):
                torch.testing.assert_close(diff[:, 0, i::2, j::2], (-1)**j * expected[:, 0])
                torch.testing.assert_close(diff[:, 1, i::2, j::2], (-1)**i * expected[:, 1])
        with torch.no_grad():
            op.detail.weight.normal_()
        torch.testing.assert_close(F.avg_pool2d(op(x), 2), x)
        torch.testing.assert_close(op(torch.ones_like(x)), torch.ones_like(y))

    def test_v2_identity_gradients_and_fusion(self):
        for name, parent in P2_HAAR_BASES.items():
            with self.subTest(name=name):
                torch.manual_seed(0)
                baseline = build_model(parent).eval()
                rng = torch.get_rng_state()
                torch.manual_seed(0)
                model = build_model(name).eval()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertIn(name, CHECKPOINT_RECIPE)
                self.assertEqual([m.f for m in model.model], [m.f for m in baseline.model])
                self.assertEqual(model.save, baseline.save)
                torch.testing.assert_close(model.stride, baseline.stride)
                self.assertIsInstance(model.model[11], HaarDetailUpsample)
                state = model.state_dict()
                self.assertEqual(state.pop("model.11.detail.weight").numel(), 1728)
                torch.testing.assert_close(state, baseline.state_dict(), rtol=0, atol=0)
                with torch.no_grad():
                    x = torch.rand(1, 3, 640, 640)
                    torch.testing.assert_close(model(x)[0], baseline(x)[0], rtol=0, atol=0)
                x = torch.rand(2, 3, 112, 144)
                maps = model.train()(x)
                sum(t.square().mean() for t in maps).backward()
                weight = model.model[11].detail.weight
                self.assertTrue(torch.isfinite(weight.grad).all())
                self.assertGreater(weight.grad.abs().sum().item(), 0)
                with torch.no_grad():
                    weight.normal_(std=0.02)
                    before = model.eval()(x)[0]
                    torch.testing.assert_close(model.fuse(verbose=False)(x)[0], before, rtol=1e-4, atol=2e-3)
