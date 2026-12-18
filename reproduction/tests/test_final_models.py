"""Run from reproduction with python -m unittest discover -s tests."""

from pathlib import Path
import unittest

import torch

from uavdet.final_blocks import Converse2D
from uavdet.final_weights import load_detector
from uavdet.models import build_model


ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("repvit-final", "RepViT-Drone.pt", 770143, 522, [20, 21, 22], [4, 8, 16]),
    ("hhfnet-final", "HHFNet.pt", 1420675, 530, [19, 19, 20], [4, 4, 16]),
]


class TestFinalModels(unittest.TestCase):
    def test_graphs(self):
        for variant, _, params, keys, routes, strides in CASES:
            with self.subTest(variant=variant):
                model = build_model(variant)
                self.assertEqual(sum(t.numel() for t in model.parameters()), params)
                self.assertEqual(len(model.state_dict()), keys)
                self.assertEqual(model.model[-1].f, routes)
                self.assertEqual(model.stride.tolist(), strides)
                maps = model(torch.rand(2, 3, 96, 128))
                self.assertEqual([tuple(t.shape[-2:]) for t in maps], [(96 // s, 128 // s) for s in strides])
                sum(t.square().mean() for t in maps).backward()
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)

    @torch.no_grad()
    def test_inverse_with_center_impulse(self):
        inverse = Converse2D(2)
        inverse.weight.zero_()
        inverse.weight[:, :, 2, 2] = 1
        x = torch.rand(2, 2, 11, 17)
        torch.testing.assert_close(inverse(x), torch.nn.functional.interpolate(x, scale_factor=2))

    @torch.no_grad()
    def test_original_checkpoints(self):
        for variant, filename, _, keys, routes, strides in CASES:
            with self.subTest(variant=variant):
                path = ROOT / filename
                if not path.is_file():
                    self.skipTest(f"Optional original checkpoint missing: {path}")
                detector = load_detector(path)
                model = detector.model
                self.assertEqual(model.yaml["uavdet_variant"], variant)
                self.assertEqual(len(model.state_dict()), keys)
                self.assertEqual(model.model[-1].f, routes)
                sample = torch.rand(1, 3, 96, 160)
                predictions = model(sample)[0]
                self.assertEqual(predictions.shape, (1, 5, sum((96 // s) * (160 // s) for s in strides)))
                self.assertTrue(torch.isfinite(predictions).all())
                model.fuse(verbose=False)
                torch.testing.assert_close(predictions, model(sample)[0], atol=0.002, rtol=1e-4)
