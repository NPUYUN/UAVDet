"""Regression tests for HHFBoxDetail."""

from types import SimpleNamespace
import unittest

import torch
from ultralytics.utils.tal import TaskAlignedAssigner

from uavdet.final_blocks import HHFBoxDetailHead
from uavdet.models import CHECKPOINT_RECIPE, HHFNET_BOX_BASE, HHFNET_BOX_DETAIL, build_model


class TestHHFBoxDetail(unittest.TestCase):
    def test_parent_equivalence_and_backward(self):
        name, base = HHFNET_BOX_DETAIL, HHFNET_BOX_BASE
        torch.manual_seed(0)
        ref = build_model(base).eval()
        rng = torch.get_rng_state()
        torch.manual_seed(0)
        model = build_model(name).eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIn(name, CHECKPOINT_RECIPE)
        self.assertEqual(model.yaml["uavdet_variant"], name)
        self.assertEqual(model.stride.tolist(), ref.stride.tolist())
        self.assertEqual(model.save, ref.save)
        self.assertIsInstance(model.model[-1], HHFBoxDetailHead)
        self.assertEqual(model.model[-1].f, [19, 19, 20, 13])
        self.assertEqual(model.model[-1].nl, 3)
        key, extra, assigner = "model.21.box_detail.weight", 1024, TaskAlignedAssigner
        state = model.state_dict()
        new_weight = dict(model.named_parameters())[key]
        self.assertEqual(new_weight.numel(), extra)
        self.assertEqual(torch.count_nonzero(state.pop(key)).item(), 0)
        torch.testing.assert_close(state, ref.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            x = torch.randn(1, 3, 384, 640)
            torch.testing.assert_close(model(x), ref(x), rtol=0, atol=0)
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        batch = dict(img=torch.rand(2, 3, 128, 160), batch_idx=torch.tensor([0., 1.]),
                     cls=torch.zeros(2, 1), bboxes=torch.tensor([[.45, .5, .2, .3], [.5, .5, .3, .2]]))
        loss, _ = model.train()(batch)
        self.assertIs(type(model.criterion.assigner), assigner)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(new_weight.grad).all())
        self.assertGreater(new_weight.grad.abs().sum().item(), 0)
        self.assertFalse([k for k, p in model.named_parameters() if p.requires_grad and p.grad is None])
        with torch.no_grad():
            new_weight.normal_(std=.02)
            before = model.eval()(batch["img"])[0]
            after = model.fuse(verbose=False)(batch["img"])[0]
            torch.testing.assert_close(after, before, rtol=1e-4, atol=2e-3)

    @torch.no_grad()
    def test_only_second_p2_box_logits_change(self):
        model = build_model(HHFNET_BOX_DETAIL).eval()
        head = model.model[-1]
        x = torch.randn(1, 3, 128, 160)
        before = model(x)[1]
        head.box_detail.weight.normal_(std=.15)
        after = model(x)[1]
        self.assertEqual(len(after), 3)
        for i in (0, 2):
            torch.testing.assert_close(before[i], after[i], rtol=0, atol=0)
        n = head.reg_max * 4
        torch.testing.assert_close(before[1][:, n:], after[1][:, n:], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[1][:, :n], after[1][:, :n]))
