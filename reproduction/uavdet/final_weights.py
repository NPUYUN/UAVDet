"""Read training archives from a custom Ultralytics fork using restricted deserialization."""

from pathlib import Path
from zipfile import ZipFile, is_zipfile

import torch
from torch import nn
from ultralytics import YOLO

from .models import build_model


# Use inert containers for the original classes. Never import modules named by a pickle.
_ARCHIVE_TYPES = {
    "timm.layers.activations": "Sigmoid",
    "timm.layers.squeeze_excite": "SEModule",
    "ultralytics.nn.tasks": "DetectionModel",
    "ultralytics.nn.modules.block": "DFL SPPF",
    "ultralytics.nn.modules.conv": "Conv Concat DWConv",
    "ultralytics.nn.modules.head": "Detect",
    "ultralytics.nn.modules.blocks.repvit": "Conv2d_BN RepVGGDW RepViTBlock Residual",
    "ultralytics.nn.modules.blocks.new": "Bottleneck C3k C3k2 C2f_yolo Conv",
    "ultralytics.nn.modules.blocks.ConverseBlock": "Converse2D ResidualConverse2D SEBlock",
    "ultralytics.nn.modules.blocks.RCSAB": "RCSAB ChannelAttention DynamicSpatialAttention",
    "ultralytics.nn.modules.blocks.RFA": "LayerNorm LocalGlobalFusion ReceptiveFieldAggregator",
}
_SAFE = [
    set, nn.GELU, nn.ReLU, nn.SiLU, nn.Sigmoid, nn.BatchNorm2d, nn.ModuleList, nn.Sequential,
    nn.Conv2d, nn.Identity, nn.Linear, nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.Upsample,
    *(type(name, (nn.Module,), {"__module__": module})
      for module, names in _ARCHIVE_TYPES.items() for name in names.split()),
]


def is_original(path):
    """Identify the original custom namespace, independently of file name."""
    if not is_zipfile(path):
        return False
    with ZipFile(path) as archive:
        return any(b"ultralytics.nn.modules.blocks." in archive.read(name)
                   for name in archive.namelist() if name.endswith("/data.pkl"))


def _local_key(key, state):
    # Only the existing local RepViTBlock uses different submodule names.
    if ".token_mixer." in key:
        prefix = key.split(".token_mixer.")[0]
        if f"{prefix}.token_mixer.0.conv.c.weight" in state:
            key = key.replace(".token_mixer.0.bn.", ".token_mixer.0.norm.")
        return (key.replace(".0.conv.c.", ".0.conv3.0.").replace(".0.conv.bn.", ".0.conv3.1.")
                .replace(".c.", ".conv.").replace(".fc1.", ".gate.0.").replace(".fc2.", ".gate.2."))
    if ".channel_mixer.m." in key:
        return (key.replace(".channel_mixer.m.0.", ".channel_mixer.0.")
                .replace(".channel_mixer.m.2.", ".channel_mixer.1.").replace(".c.", ".conv."))
    return key


def read_original(path):
    """Rebuild locally and require a one-to-one mapping for parameters and buffers."""
    with torch.serialization.safe_globals(_SAFE):
        archive = torch.load(path, map_location="cpu", weights_only=True)
    raw = archive["model"]
    variants = {("RepViTBlock", "ResidualConverse2D"): "repvit-final",
                ("C2f_yolo", "Upsample"): "hhfnet-final"}
    variant = variants.get((type(raw.model[2]).__name__, type(raw.model[8]).__name__))
    if variant is None:
        raise ValueError("Unknown original UAVDet graph")
    model = build_model(variant, nc=raw.yaml["nc"])
    if not torch.equal(model.stride, raw.stride) or len(model.model) != len(raw.model):
        raise ValueError("Checkpoint length or strides differ from the reconstructed graph")
    for local, original in zip(model.model, raw.model):
        kind = "Detect" if local is model.model[-1] else type(local).__name__
        if (kind, local.f) != (type(original).__name__, original.f):
            raise ValueError(f"Checkpoint layer {local.i} differs from the reconstructed graph")
        if getattr(local, "flag", None) != getattr(original, "flag", None):
            raise ValueError(f"Checkpoint attention flag mismatch at layer {local.i}")
    state = raw.state_dict()
    mapped = {}
    for key, tensor in state.items():
        name = _local_key(key, state)
        if name in mapped:
            raise ValueError(f"Duplicate mapped key {name}")
        mapped[name] = tensor
    different = mapped.keys() ^ model.state_dict().keys()
    if different:
        raise ValueError(f"Unexpected/missing tensors: {different}")
    model.load_state_dict(mapped, strict=True)
    model.names = dict(raw.names)
    model.pt_path = str(Path(path).resolve())
    model.args = {"task": "detect", "imgsz": archive["train_args"]["imgsz"], "model": model.pt_path}
    return model.eval()


class _OriginalYOLO(YOLO):
    """Keep the normal Ultralytics validation and prediction entry points."""

    def _load(self, weights, task=None):
        self.model = read_original(weights)
        self.task = "detect"
        self.ckpt = {"model": self.model}
        self.ckpt_path = self.model_name = self.model.pt_path
        self.overrides = self.model.args.copy()


def load_detector(path):
    """Other local/trusted checkpoints keep the project's existing YOLO loader."""
    return (_OriginalYOLO if is_original(path) else YOLO)(str(path))
