"""DUT assignment-only ablation on top of the P2 Haar model."""

from types import SimpleNamespace
import unittest

import torch
from ultralytics.utils.tal import TaskAlignedAssigner

from uavdet.assignment import TinyNWDAssigner
from uavdet.mcn import P2_HAAR_NWD_BASES
from uavdet.models import CHECKPOINT_RECIPE, build_model


class TestNWD(unittest.TestCase):
    def test_nwd_geometry(self):
        gt = torch.tensor([[0., 0., s, s] for s in (8, 16, 24, 32, 60)])
        pred = gt + torch.tensor([2., -1., 4., 3.])
        op = TinyNWDAssigner()
        ciou = TaskAlignedAssigner().iou_calculation(gt, pred)
        # Center displacement (3,1), half-size change (1,2).
        nwd = torch.exp(-torch.tensor(15.).sqrt() / 11)
        weight = torch.tensor([.25, .25, .125, 0., 0.])
        mixed = op.iou_calculation(gt, pred)
        torch.testing.assert_close(mixed, ciou + weight * (nwd - ciou))
        torch.testing.assert_close(mixed[3:], ciou[3:], atol=0, rtol=0)
        torch.testing.assert_close(op.iou_calculation(gt, gt), torch.ones(5))
        self.assertEqual(op.iou_calculation(gt[:0], pred[:0]).shape, (0,))

    def test_target_scores_and_mask(self):
        stock = TaskAlignedAssigner(topk=2, num_classes=1, alpha=0.5, beta=6.)
        new = TinyNWDAssigner(topk=2, num_classes=1, alpha=0.5, beta=6.)
        points = torch.tensor([[2., 2.], [6., 6.], [18., 18.]])
        gt = torch.tensor([[[0., 0., 8., 8.]]])
        pred = torch.tensor([[[1., 1., 9., 9.], [0., 1., 7., 9.], [0., 0., 8., 8.]]])
        inputs = (torch.full((1, 3, 1), 0.5), pred, points, torch.zeros(1, 1, 1), gt, torch.ones(1, 1, 1))
        original = stock(*inputs)
        result = new(*inputs)
        self.assertGreater(result[2].max().item(), original[2].max().item())
        self.assertEqual(result[3].tolist(), [[True, True, False]])
        self.assertTrue(torch.isfinite(result[2]).all())
        self.assertEqual(result[2][0, 2].item(), 0.)

    def test_haar_identity_and_training(self):
        for name, parent in P2_HAAR_NWD_BASES.items():
            with self.subTest(model=name):
                self.assertIn(name, CHECKPOINT_RECIPE)
                torch.manual_seed(0)
                baseline = build_model(parent).eval()
                torch.manual_seed(0)
                model = build_model(name).eval()
                torch.testing.assert_close(model.state_dict(), baseline.state_dict(), rtol=0, atol=0)
                self.assertEqual(model.yaml["uavdet_variant"], name)
                x = torch.rand(2, 3, 96, 128)
                with torch.no_grad():
                    torch.testing.assert_close(model(x)[0], baseline(x)[0], atol=0, rtol=0)
                baseline.args = model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
                stock = baseline.init_criterion()
                self.assertIs(type(stock.assigner), TaskAlignedAssigner)
                batch = dict(img=x, batch_idx=torch.tensor([0.]), cls=torch.zeros(1, 1),
                             bboxes=torch.tensor([[.5, .5, 12 / 128, 8 / 96]]))
                model.train()
                loss, _ = model(batch)
                self.assertIsInstance(model.criterion.assigner, TinyNWDAssigner)
                self.assertIs(type(model.criterion.bbox_loss), type(stock.bbox_loss))
                for attr in ("topk", "alpha", "beta", "eps", "num_classes"):
                    self.assertEqual(getattr(model.criterion.assigner, attr), getattr(stock.assigner, attr))
                self.assertTrue(torch.isfinite(loss).all())
                loss.sum().backward()
                self.assertTrue(torch.isfinite(model.model[11].detail.weight.grad).all())
                batch.update(batch_idx=torch.empty(0), cls=torch.empty(0, 1), bboxes=torch.empty(0, 4))
                self.assertTrue(torch.isfinite(model(batch)[0]).all())
