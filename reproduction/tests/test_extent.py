"""Verify HHFNet BoxDetail Size."""

from types import SimpleNamespace
import unittest

import torch
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import TaskAlignedAssigner

from uavdet.final_blocks import HHFBoxDetailHead
from uavdet.models import CHECKPOINT_RECIPE, HHFNET_BOX_DETAIL, HHFNET_P2_SIZE, build_model
from uavdet.p2_size import P2SizeBboxLoss, P2SizeLoss


EXTENT_BASES = {HHFNET_P2_SIZE: HHFNET_BOX_DETAIL}


class TestExtent(unittest.TestCase):
    def test_parents_and_gradients(self):
        for name, parent in EXTENT_BASES.items():
            with self.subTest(name=name):
                torch.manual_seed(0)
                ref = build_model(parent).eval()
                end = torch.get_rng_state()
                torch.manual_seed(0)
                model = build_model(name).eval()
                self.assertTrue(torch.equal(end, torch.get_rng_state()))
                self.assertIn(name, CHECKPOINT_RECIPE)
                self.assertEqual(model.yaml["uavdet_variant"], name)
                self.assertEqual(model.stride.tolist(), ref.stride.tolist())
                self.assertEqual(model.save, ref.save)
                self.assertEqual([m.f for m in model.model], [m.f for m in ref.model])
                state = model.state_dict()
                head = model.model[-1]
                self.assertIs(type(head), HHFBoxDetailHead)
                torch.testing.assert_close(state, ref.state_dict(), atol=0, rtol=0)
                with torch.no_grad():
                    img = torch.rand(2, 3, 128, 160)
                    torch.testing.assert_close(model(img), ref(img), atol=0, rtol=0)
                model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5)
                batch = dict(img=img, batch_idx=torch.tensor([0., 1.]), cls=torch.zeros(2, 1),
                             bboxes=torch.tensor([[.4, .6, .06, .07], [.5, .5, .3, .2]]))
                loss, _ = model.train()(batch)
                loss.sum().backward()
                self.assertTrue(torch.isfinite(loss).all())
                self.assertFalse([k for k, p in model.named_parameters() if p.requires_grad and p.grad is None])
                self.assertIs(type(model.criterion), P2SizeLoss)
                self.assertIs(type(model.criterion.assigner), TaskAlignedAssigner)
                self.assertEqual(model.criterion.bbox_loss.p2_cells, 2 * 32 * 40)
                batch.update(batch_idx=torch.empty(0), cls=torch.empty(0, 1), bboxes=torch.empty(0, 4))
                self.assertTrue(torch.isfinite(model(batch)[0]).all())

    def test_extent_supervision(self):
        op = P2SizeBboxLoss(16)
        op.p2_cells = 4
        old = BboxLoss(16)
        target = torch.tensor([[[0., 0., 2., 2.], [0., 0., 3., 3.], [0., 0., 2., 2.],
                                [0., 0., 2., 2.], [0., 0., 2., 2.]]])
        pred = (target + torch.tensor([0., 0., 1., 0.])).requires_grad_()
        args = (torch.randn(1, 5, 64), pred, torch.ones(5, 2), target, torch.ones(1, 5, 1), 4.,
                torch.tensor([[True, True, True, False, True]]))
        a, b = old(*args)
        c, d = op(*args)
        torch.testing.assert_close(b, d, atol=0, rtol=0)
        self.assertAlmostEqual((c - a).item(), .2 * .15 / 2 * 2 / 4, places=6)
        g = torch.autograd.grad(c - a, pred)[0]
        self.assertTrue((g[0, [0, 2], 2] > 0).all())
        self.assertTrue((g[0, [0, 2], 0] < 0).all())
        torch.testing.assert_close(g[0, [1, 3, 4]], torch.zeros(3, 4), atol=1e-7, rtol=0)
        with torch.no_grad():
            pred.copy_(target + 1)
            torch.testing.assert_close(old(*args), op(*args), atol=0, rtol=0)
