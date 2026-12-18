"""Regression tests for the DUT models using MCN-inspired fusion."""

import unittest

import torch

from uavdet.mcn import C3SFCE, MCN_BASES, MPBFC2f, DynamicConcat, HaarContext, LowBandMLP
from uavdet.models import CHECKPOINT_RECIPE, VARIANTS, build_model


class TestMCN(unittest.TestCase):
    @torch.no_grad()
    def test_v2_preserves_haar_details(self):
        torch.manual_seed(0)
        ref = build_model("hhfnet-mcn").eval()
        torch.manual_seed(0)
        v2 = build_model("hhfnet-mcn-v2").eval()
        self.assertEqual(v2.model[-1].f, [19, 19, 20])
        self.assertEqual(v2.stride.tolist(), [4, 4, 16])
        self.assertEqual(sum(p.numel() for p in v2.parameters()), 1455903)
        expected = {k: v for k, v in ref.state_dict().items() if not k.startswith("model.7.1.frequency.1.high.")}
        torch.testing.assert_close(v2.state_dict(), expected, rtol=0, atol=0)
        block = v2.model[7][1].frequency[1]
        self.assertIsNone(block.high)
        x = torch.randn(2, 32, 24, 40)
        before = block.decompose(x)
        after = block.decompose(block(x))
        torch.testing.assert_close(after[:, :, 0], block.low(before[:, :, 0].contiguous()))
        torch.testing.assert_close(after[:, :, 1:], before[:, :, 1:])
        self.assertEqual(block(x[..., :-1, :-1]).shape, (2, 32, 23, 39))
        # Equivalent to switching off only V1's learned high-frequency residual.
        ref.model[7][1].frequency[1].high.conv.weight.zero_()
        sample = torch.randn(1, 3, 96, 160)
        torch.testing.assert_close(v2(sample)[0], ref(sample)[0])

    @torch.no_grad()
    def test_attention_only_control(self):
        torch.manual_seed(0)
        ref = build_model("hhfnet-mcn").eval()
        torch.manual_seed(0)
        control = build_model("hhfnet-mcn-no-attn").eval()
        low = control.model[7][1].frequency[1].low
        self.assertIsInstance(low, LowBandMLP)
        source = ref.state_dict()
        expected = {k: v for k, v in source.items() if not k.startswith("model.7.1.frequency.1.low.attn.")}
        self.assertLess(len(expected), len(source))
        torch.testing.assert_close(control.state_dict(), expected, rtol=0, atol=0)
        x = torch.randn(2, 32, 10, 16)
        torch.testing.assert_close(low(x), x + ref.model[7][1].frequency[1].low.mlp(x))

    def test_haar_bands_and_rectangular_crop(self):
        block = HaarContext().eval()
        x = torch.randn(2, 32, 20, 26)
        torch.testing.assert_close(block.reconstruct(block.decompose(x)), x)
        bands = block.decompose(torch.ones_like(x))
        torch.testing.assert_close(bands[:, :, 0], torch.full_like(x[:, :, ::2, ::2], 2))
        self.assertEqual(bands[:, :, 1:].count_nonzero().item(), 0)
        self.assertEqual(block(x).shape, x.shape)
        self.assertEqual(block(x[..., :-1, :-1]).shape, (2, 32, 19, 25))

    def test_dynamic_concat_identity_and_gradients(self):
        gate = DynamicConcat()
        inputs = [torch.randn(2, c, 8, 10) for c in (64, 32)]
        merged = gate(inputs)
        torch.testing.assert_close(merged, torch.cat(inputs, 1))
        merged.square().mean().backward()
        self.assertGreater(gate.gate.weight.grad.abs().sum().item(), 0)

    def test_seed_matched_graphs_and_backward(self):
        for variant, parent in MCN_BASES.items():
            with self.subTest(variant=variant):
                self.assertIn(variant, VARIANTS)
                self.assertIn(variant, CHECKPOINT_RECIPE)
                torch.manual_seed(0)
                ref = build_model(parent)
                torch.manual_seed(0)
                model = build_model(variant)
                self.assertEqual(model.save, ref.save)
                self.assertEqual([m.f for m in model.model], [m.f for m in ref.model])
                torch.testing.assert_close(model.stride, ref.stride)
                for i, layer in enumerate(ref.model):
                    new = model.model[i][0] if i in (7, 10) else model.model[i]
                    if i in (9, 12, 15, 18):
                        self.assertIsInstance(new, DynamicConcat)
                    else:
                        torch.testing.assert_close(new.state_dict(), layer.state_dict())
                self.assertIsInstance(model.model[7][1], C3SFCE)
                self.assertIsInstance(model.model[10][1], MPBFC2f)
                x = torch.rand(2, 3, 96, 128)
                maps = model.train()(x)
                sum(t.square().mean() for t in maps).backward()
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                with torch.no_grad():
                    predictions = model.eval()(x)[0]
                    model.fuse(verbose=False)
                    torch.testing.assert_close(model(x)[0], predictions, atol=0.002, rtol=1e-4)
