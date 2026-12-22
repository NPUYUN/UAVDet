"""Check the supplied 13/16/19 graph, MCN V2 and its two-GPU DUT schedule."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from ultralytics.nn.modules import C3k2, Concat, Conv, SPPF
from ultralytics.nn.modules.block import ABlock, C3k

from server import run_thesis_ablation as runner
from uavdet.models import CHECKPOINT_RECIPE, RepViTBlock, Yolo11Head, build_model


class TestRepViTPan(unittest.TestCase):
    @torch.no_grad()
    def test_supplied_graph(self):
        torch.manual_seed(0)
        original = build_model("repvit-thesis-p2-p4")
        torch.manual_seed(0)
        net = build_model("repvit-pan")
        torch.testing.assert_close(net.state_dict(), original.state_dict(), atol=0, rtol=0)
        self.assertIn("repvit-pan", CHECKPOINT_RECIPE)
        self.assertNotIn("repvit-thesis-p2-p4", CHECKPOINT_RECIPE)
        layers = net.model
        self.assertEqual(len(layers), 21)
        self.assertIsInstance(layers[0], Conv)
        for i in range(1, 7):
            self.assertIsInstance(layers[i], RepViTBlock)
            self.assertEqual(layers[i].identity, i % 2 == 0)
        self.assertIsInstance(layers[7], SPPF)
        for i in (8, 11):
            self.assertIsInstance(layers[i], nn.Upsample)
            self.assertEqual((layers[i].mode, layers[i].scale_factor), ("nearest", 2))
        for i, tap in ((9, 4), (12, 2), (15, 10), (18, 7)):
            self.assertIsInstance(layers[i], Concat)
            self.assertEqual(layers[i].f, [-1, tap])
        for i in (10, 13, 16, 19):
            self.assertIsInstance(layers[i], C3k2)
            self.assertEqual(len(layers[i].m), 1)
            self.assertEqual(isinstance(layers[i].m[0], C3k), i == 19)
        for i in (14, 17):
            self.assertIsInstance(layers[i], Conv)
            self.assertEqual(layers[i].conv.kernel_size, (3, 3))
            self.assertEqual(layers[i].conv.stride, (2, 2))
        self.assertIsInstance(layers[20], Yolo11Head)
        self.assertEqual(layers[20].f, [13, 16, 19])
        self.assertEqual(net.stride.tolist(), [4, 8, 16])
        self.assertEqual(sum(p.numel() for p in net.parameters()), 711883)
        # The historical DUT report counted parameters after the validation-time fusion.
        net.eval().fuse(verbose=False)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 706931)

    @torch.no_grad()
    def test_pan_detail_and_routes(self):
        net = build_model("repvit-pan-mcn-v2").eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 747111)
        haar = net.model[7][1].frequency[1]
        self.assertIsInstance(haar.low, ABlock)
        self.assertIsNone(haar.high)
        self.assertEqual(net.model[-1].f, [13, 16, 19])
        shapes = {}
        def record(layer, inputs, output):
            shapes[layer.i] = tuple(output.shape[1:])
        for i in (2, 4, 7, 10, 13, 16, 19):
            net.model[i].register_forward_hook(record)
        pred = net(torch.zeros(1, 3, 640, 640))[0]
        self.assertEqual(shapes, {2: (32, 160, 160), 4: (64, 80, 80), 7: (128, 40, 40),
                                  10: (64, 80, 80), 13: (32, 160, 160), 16: (64, 80, 80),
                                  19: (128, 40, 40)})
        self.assertEqual(pred.shape, (1, 5, 33600))
        self.assertTrue(torch.isfinite(pred).all())

    def test_sequential_two_gpu_schedule(self):
        # Simulate four idle cards. The two jobs must still run one after the other.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".yolo-config").mkdir()
            (root / ".yolo-config/Arial.ttf").touch()
            calls = []

            def simulate(cmd, **kwargs):
                def arg(key):
                    return cmd[cmd.index(key) + 1]
                self.assertEqual(arg("--dataset"), "dut")
                name = arg("--name")
                calls.append(name)
                dest = root / "runs" / name
                dest.mkdir(parents=True)
                if "train" in cmd:
                    self.assertIn("torch.distributed.run", cmd)
                    self.assertIn("--nproc-per-node=2", cmd)
                    self.assertEqual(name, "dut-" + arg("--model"))
                    self.assertEqual(arg("--device"), "0,1")
                    self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0,1")
                    self.assertEqual([arg(k) for k in ("--epochs", "--batch", "--seed")], ["100", "32", "0"])
                    (dest / "weights").mkdir()
                    (dest / "weights/best.pt").touch()
                    (dest / "results.csv").write_text("epoch\n" + "".join(f"{n}\n" for n in range(1, 101)))
                else:
                    self.assertIn("eval", cmd)
                    self.assertEqual((arg("--split"), arg("--batch")), ("test", "1"))
                    expected = root / "runs" / name.removesuffix("-test") / "weights/best.pt"
                    self.assertEqual(Path(arg("--weights")), expected)
                    data = dict(weights=str(expected), split="test")
                    data.update(dict.fromkeys(runner.MAP_KEYS, 0.1))
                    (dest / "metrics.json").write_text(json.dumps(data))

            cards = ["0", "1", "2", "3"]
            with patch.multiple(runner, ROOT=root, LOGS=root / "server-logs", RUNS=root / "runs"), \
                    patch.object(sys, "argv", ["runner", "--suite", "repvit-pan-dut"]), \
                    patch.object(runner, "smi", return_value=[[g] for g in cards]), \
                    patch.object(runner, "idle_gpus", return_value=cards), \
                    patch.object(runner.subprocess, "run", side_effect=simulate):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(calls, ["dut-repvit-pan-mcn-v2", "dut-repvit-pan-mcn-v2-test",
                                     "dut-repvit-pan", "dut-repvit-pan-test"])
            with (root / "server-logs/dut-repvit-pan-test-map.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([r["model"] for r in csv.DictReader(f)], ["repvit-pan", "repvit-pan-mcn-v2"])
