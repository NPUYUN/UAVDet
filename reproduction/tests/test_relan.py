"""P4 R-ELAN stack and A2C2f replacement, backward pass and dual-GPU DUT schedule."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from ultralytics.nn.modules.block import A2C2f, ABlock

from server import run_thesis_ablation as runner
from uavdet.mcn import (
    A2_P4_BASES, A2_P4_LL_BASES, P2_HAAR_BASES, P2_HAAR_NWD_BASES,
    P4_REPLACEMENTS, RELAN_BASES, LowBandMLP, P4A2C2f,
)
from uavdet.models import (
    CHECKPOINT_RECIPE, REPVIT_GUIDED_CLS, REPVIT_P2_GUIDED, REPVIT_PATCH, REPVIT_PATCH_BASE,
    build_model,
)


class TestRELAN(unittest.TestCase):
    @torch.no_grad()
    def test_p4_replacement_preserves_shared_weights_and_routes(self):
        for name, base in A2_P4_BASES.items():
            with self.subTest(model=name):
                torch.manual_seed(0)
                ref = build_model(base).eval()
                torch.manual_seed(0)
                model = build_model(name).eval()
                self.assertIn(name, CHECKPOINT_RECIPE)
                self.assertEqual([m.f for m in model.model], [m.f for m in ref.model])
                self.assertEqual(model.save, ref.save)
                torch.testing.assert_close(model.stride, ref.stride)
                block = model.model[6]
                self.assertIs(type(block), P4A2C2f)
                self.assertIsNone(block.gamma)
                self.assertEqual(sum(isinstance(m, A2C2f) for m in model.modules()), 1)
                self.assertEqual(sum(isinstance(m, ABlock) for m in model.modules()), 2)
                haar = model.model[7][1].frequency[1]
                self.assertIsInstance(haar.low, LowBandMLP)
                self.assertIsNone(haar.high)
                # Every retained tensor, including the Haar MLP, must match V2 at initialization.
                old = {k: v for k, v in ref.state_dict().items()
                       if not k.startswith(("model.6.", "model.7.1.frequency.1.low.attn."))}
                shared = {k: v for k, v in model.state_dict().items() if not k.startswith("model.6.")}
                torch.testing.assert_close(shared, old, atol=0, rtol=0)
                shapes = []
                handle = block.register_forward_hook(lambda m, inputs, output: shapes.append(tuple(output.shape)))
                prediction = model(torch.rand(1, 3, 640, 640))[0]
                handle.remove()
                self.assertEqual(shapes, [(1, 128, 40, 40)])
                self.assertEqual(prediction.shape, (1, 5, 33600 if name.startswith("repvit") else 52800))
                self.assertTrue(torch.isfinite(prediction).all())
                x = torch.rand(1, 3, 112, 144)
                before = model(x)[0]
                torch.testing.assert_close(model.fuse(verbose=False)(x)[0], before, rtol=1e-4, atol=2e-3)

    @torch.no_grad()
    def test_ll_restoration_matches_both_controls(self):
        def seeded(variant):
            torch.manual_seed(0)
            return build_model(variant).eval()

        for name, base in A2_P4_LL_BASES.items():
            with self.subTest(model=name):
                original = seeded(base)
                control = seeded(name.removesuffix("-ll"))
                model = seeded(name)
                self.assertIn(name, CHECKPOINT_RECIPE)
                self.assertEqual([m.f for m in model.model], [m.f for m in original.model])
                self.assertEqual(model.save, control.save)
                torch.testing.assert_close(model.stride, original.stride)
                self.assertIs(type(model.model[6]), P4A2C2f)
                self.assertIsNone(model.model[6].gamma)
                haar = model.model[7][1].frequency[1]
                self.assertIsInstance(haar.low, ABlock)
                self.assertIsNone(haar.high)
                self.assertEqual(sum(p.numel() for p in haar.low.attn.parameters()), 5984)
                # Match V2 outside P4, including the LL attention parameters.
                for i, layer in enumerate(model.model):
                    target = control if i == 6 else original
                    torch.testing.assert_close(layer.state_dict(), target.model[i].state_dict(), rtol=0, atol=0)
                x = torch.randn(1, 3, 640, 640)
                scores = model(x)[0]
                self.assertTrue(torch.isfinite(scores).all())
                self.assertEqual(scores.shape, (1, 5, 33600 if name.startswith("repvit") else 52800))
                # Removing just LL attention must recover the previous model exactly.
                haar.low = LowBandMLP(haar.low)
                torch.testing.assert_close(model.state_dict(), control.state_dict(), atol=0, rtol=0)
                x = torch.rand(1, 3, 112, 144)
                torch.testing.assert_close(model(x)[0], control(x)[0], atol=0, rtol=0)

    def test_replacement_gradients(self):
        for name in P4_REPLACEMENTS:
            with self.subTest(model=name):
                model = build_model(name).train()
                maps = model(torch.rand(2, 3, 96, 128))
                sum(t.square().mean() for t in maps).backward()
                for key, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, key)
                        self.assertTrue(torch.isfinite(p.grad).all(), key)
                for attn in model.model[6].m[0]:
                    self.assertGreater(attn.attn.qkv.conv.weight.grad.abs().sum().item(), 0)
                if name in A2_P4_LL_BASES:
                    qkv = model.model[7][1].frequency[1].low.attn.qkv
                    self.assertGreater(qkv.conv.weight.grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_only_p4_changes(self):
        for name, base in RELAN_BASES.items():
            with self.subTest(model=name):
                torch.manual_seed(0)
                reference = build_model(base).eval()
                torch.manual_seed(0)
                model = build_model(name).eval()
                self.assertIn(name, CHECKPOINT_RECIPE)
                self.assertEqual(model.save, reference.save)
                self.assertEqual([m.f for m in model.model], [m.f for m in reference.model])
                self.assertIsNone(model.model[7][1].frequency[1].high)
                block = model.model[6][1]
                self.assertIsInstance(block, A2C2f)
                self.assertEqual(sum(isinstance(m, ABlock) for m in block.modules()), 2)
                self.assertEqual(sum(p.numel() for p in block.parameters()), 98944)
                torch.testing.assert_close(block.gamma, torch.full((128,), 0.01))
                x = torch.randn(1, 3, 640, 640)
                self.assertTrue(torch.isfinite(model(x)[0]).all())
                block.gamma.zero_()
                x = torch.randn(1, 3, 112, 144)  # odd 7 x 9 tokens at P4
                torch.testing.assert_close(model(x)[0], reference(x)[0], atol=0, rtol=0)
                torch.testing.assert_close(model.fuse(verbose=False)(x)[0], reference(x)[0],
                                           rtol=1e-4, atol=1e-4)

    def test_gradients(self):
        for name in RELAN_BASES:
            with self.subTest(model=name):
                model = build_model(name).train()
                features = model(torch.randn(2, 3, 96, 128))
                sum(t.square().mean() for t in features).backward()
                block = model.model[6][1]
                for weight in [block.gamma, block.m[0][0].attn.qkv.conv.weight]:
                    self.assertIsNotNone(weight.grad)
                    self.assertTrue(torch.isfinite(weight.grad).all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_transient_idle_gpu(self):
        samples = [["0", "1", "3"], ["1", "3"], ["0", "1", "3"]]
        with patch.object(runner, "idle_gpus", side_effect=samples), patch.object(runner.time, "sleep") as wait:
            with runner.GPUQueue(idle_checks=3).device(count=2) as pair:
                self.assertEqual(pair, "1,3")
                self.assertEqual(wait.call_count, 2)

    def test_dut_schedule(self):
        self.assertEqual(runner.RELAN_DUT_JOBS, [("dut", k) for k in RELAN_BASES])
        self.assertEqual(runner.A2_P4_DUT_JOBS, [("dut", k) for k in A2_P4_BASES])
        self.assertEqual(runner.A2_P4_LL_DUT_JOBS, [("dut", k) for k in A2_P4_LL_BASES])
        for suite, models in [("mcn-v2-relan-dut", RELAN_BASES), ("mcn-v2-a2-p4-dut", A2_P4_BASES),
                              ("mcn-v2-a2-p4-ll-dut", A2_P4_LL_BASES)]:
            with self.subTest(suite=suite):
                self._check_schedule(suite, models)

    def test_p2_haar_schedule(self):
        self.assertEqual(runner.P2_HAAR_DUT_JOBS, [("dut", k) for k in P2_HAAR_BASES])
        self._check_schedule("mcn-v2-p2-haar-dut", P2_HAAR_BASES, test_cards=1)

    def test_nwd_schedule(self):
        self.assertEqual(runner.P2_HAAR_NWD_DUT_JOBS, [("dut", k) for k in P2_HAAR_NWD_BASES])
        self._check_schedule("mcn-v2-p2-haar-nwd-dut", P2_HAAR_NWD_BASES, test_cards=1)

    def test_repvit_patch_schedule(self):
        self.assertEqual(runner.REPVIT_PATCH_JOBS, [("dut", REPVIT_PATCH)])
        self._check_schedule("repvit-patch-dut", {REPVIT_PATCH: REPVIT_PATCH_BASE}, test_cards=1)

    def test_repvit_p2_guided_schedule(self):
        self.assertEqual(runner.REPVIT_P2_GUIDED_JOBS, [("dut", REPVIT_P2_GUIDED)])
        self._check_schedule("repvit-guided-dut", {REPVIT_P2_GUIDED: REPVIT_PATCH}, test_cards=2)

    def test_score_schedule(self):
        controls = {REPVIT_GUIDED_CLS: REPVIT_P2_GUIDED}
        self.assertEqual(runner.SCORE_CONTROLS, controls)
        self.assertEqual(runner.SCORE_DUT_JOBS, [("dut", k) for k in controls])
        self.assertTrue(runner.SINGLE_TEST_JOBS.isdisjoint(runner.SCORE_DUT_JOBS))
        self._check_schedule("repvit-guided-cls-dut", controls, test_cards=2)

    def _check_schedule(self, suite, models, test_cards=2):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".yolo-config").mkdir()
            (root / ".yolo-config/Arial.ttf").touch()
            (root / "references").mkdir()
            baseline = dict(split="test", imgsz=640, batch=1, **dict.fromkeys(runner.MAP_KEYS, 0.8))
            for base in [*RELAN_BASES.values(), *RELAN_BASES, *A2_P4_BASES, *P2_HAAR_BASES, *models.values()]:
                (root / "references" / (base + ".json")).write_text(json.dumps(baseline))

            def simulate(cmd, **kwargs):
                def arg(k):
                    return cmd[cmd.index(k) + 1]

                self.assertEqual(arg("--dataset"), "dut")
                ids = arg("--device").split(",")
                self.assertEqual(len(set(ids)), 2 if "train" in cmd else test_cards)
                self.assertEqual(arg("--device"), kwargs["env"]["CUDA_VISIBLE_DEVICES"])
                out = root / "runs" / arg("--name")
                out.mkdir(parents=True)
                if "train" in cmd:
                    self.assertIn("--nproc-per-node=2", cmd)
                    self.assertEqual((arg("--epochs"), arg("--batch")), ("100", "32"))
                    (out / "weights").mkdir()
                    (out / "weights/best.pt").touch()
                    (out / "results.csv").write_text("epoch\n" + "1\n" * 100)
                else:
                    self.assertNotIn("torch.distributed.run", cmd)
                    self.assertEqual((arg("--split"), arg("--batch")), ("test", "1"))
                    data = dict(baseline, weights=arg("--weights"), images=2200, device=arg("--device"))
                    if test_cards == 2:
                        data["images_per_gpu"] = dict.fromkeys(ids, 1100)
                    (out / "metrics.json").write_text(json.dumps(data))

            cards = ["0", "1", "2", "3"]
            with patch.multiple(runner, ROOT=root, LOGS=root / "server-logs", RUNS=root / "runs"), \
                    patch.object(sys, "argv", ["runner", "--suite", suite]), \
                    patch.object(runner, "smi", return_value=[[g] for g in cards]), \
                    patch.object(runner, "idle_gpus", return_value=cards), \
                    patch.object(runner.time, "sleep"), \
                    patch.object(runner.subprocess, "run", side_effect=simulate):
                self.assertEqual(runner.main(), 0)
            for name, parent in models.items():
                with (root / f"server-logs/dut-{name}-test-map.csv").open(encoding="utf-8-sig") as stream:
                    expected = [parent, parent + "-relan", name] if name in P4_REPLACEMENTS else [parent, name]
                    if name in A2_P4_LL_BASES:
                        expected.insert(-1, name.removesuffix("-ll"))
                        with (root / f"server-logs/dut-{name}-ll-effect.csv").open(encoding="utf-8-sig") as pair:
                            self.assertEqual([r["model"] for r in csv.DictReader(pair)], expected[-2:])
                    self.assertEqual([r["model"] for r in csv.DictReader(stream)], expected)
