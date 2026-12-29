"""PyTorch reconstructions of RepViT-Drone and HHFNet from the thesis excerpt.

Older variants reconstruct the architecture from the thesis excerpt. The
new P2–P4 RepViT variant loads the supplied backbone layer table.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from ultralytics.nn.modules import C3k2, SPPF, Concat, Conv, Detect, DWConv, RepConv
from ultralytics.nn.tasks import BaseModel, DetectionModel
from ultralytics.utils import yaml_load
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.torch_utils import initialize_weights

from .assignment import TinyNWDAssigner
from .final_blocks import RCSAB, ResidualConverse2D, add_hhfnet_layers
from .mcn import (
    A2_P4_BASES, MCN_BASES, MCN_DIRECT_DETAILS, P2_HAAR_BASES, P2_HAAR_NWD_BASES, P4_REPLACEMENTS, RELAN_BASES,
    C3SFCE, DynamicConcat, HaarDetailUpsample, MPBFC2f, P2GuidedConcat, P4A2C2f, P4RELAN,
)

FINAL_VARIANTS = ("repvit-final", "hhfnet-final")
V2_VARIANTS = {**RELAN_BASES, **P4_REPLACEMENTS, **P2_HAAR_BASES}
REPVIT_PATCH = "repvit-pan-mcn-v2-p2-haar-nwd-patch"
REPVIT_PATCH_BASE = "repvit-pan-mcn-v2-p2-haar-nwd"
REPVIT_P2_GUIDED = REPVIT_PATCH + "-guided"
REPVIT_GUIDED_CLS = REPVIT_P2_GUIDED + "-cls"
CHECKPOINT_RECIPE = FINAL_VARIANTS + ("repvit-pan",) + tuple(MCN_BASES) + tuple(V2_VARIANTS) + tuple(P2_HAAR_NWD_BASES) + (REPVIT_PATCH, REPVIT_P2_GUIDED, REPVIT_GUIDED_CLS)

THESIS_REP_STAGES = (
    "repvit-thesis-backbone",
    "repvit-thesis-downsample",
    "repvit-thesis-ric",
    "repvit-thesis",
)
COMPACT_REP_VARIANTS = (
    "repvit-compact-conv",
    "repvit-compact-conv-gate",
    "repvit-compact-separable",
    "repvit-compact-separable-gate",
)
REP_VIT_DROPPED_SCALES = {
    "repvit-no-p3": 0,
    "repvit-no-p4": 1,
    "repvit-no-p5": 2,
}
REP_VIT_P4_BACKBONE = "repvit-p4-backbone"
REP_VIT_P2_HEAD = "repvit-p2-p4"
REP_VIT_THESIS_P2_HEAD = "repvit-thesis-p2-p4"
REP_VIT_P4_VARIANTS = (REP_VIT_P4_BACKBONE, REP_VIT_P2_HEAD, REP_VIT_THESIS_P2_HEAD)
REP_VIT_VARIANTS = THESIS_REP_STAGES + COMPACT_REP_VARIANTS + (
    "repvit-backbone-yolo11neck",
    "repvit-backbone",
    "repvit-downsample",
    "repvit-ric",
    "repvit",
) + tuple(REP_VIT_DROPPED_SCALES) + REP_VIT_P4_VARIANTS
HHFNET_VARIANTS = ("hhfnet-core", "hhfnet-csf", "hhfnet-prfa", "hhfnet")
HHFNET_CONTROLS = ("hhfnet-backbone-only", "hhfnet-neck-only", "hhfnet-prfa-csf-p3", "hhfnet-prfa-csf-p4")
HHFNET_FEEDBACK_VARIANTS = (
    "hhfnet-neck-prfa",
    "hhfnet-neck-prfa-detail",
    "hhfnet-neck-prfa-detail-csf",
    "hhfnet-neck-prfa-detail-cross-csf",
)
# P5 operator, P3 lateral detail. All four use the same light neck as hhfnet-neck-only.
HHFNET_BASE_STRUCTURES = {
    "hhfnet-base-p3-detail": ("stock", True),
    "hhfnet-base-p5-bypass": ("bypass", False),
    "hhfnet-base-p5-local": ("local", False),
    "hhfnet-base-p5-local-p3-detail": ("local", True),
}
HHFNET_BACKBONE_CHANGES = ("p2-wide", "p4-skip")
HHFNET_FUSION_CHANGES = ("p4-topdown", "p4-bottomup")
HHFNET_LAYER_VARIANTS = {
    "hhfnet-" + "-".join(part for part in (backbone, fusion) if part): (backbone, fusion)
    for backbone in ("", *HHFNET_BACKBONE_CHANGES)
    for fusion in ("", *HHFNET_FUSION_CHANGES)
    if backbone or fusion
}
HHFNET_LAYER_VARIANTS.update({
    "hhfnet-p4-channel-skip": ("p4-channel-skip", ""),
    "hhfnet-p4-balance": ("", "p4-balance"),
    "hhfnet-p4-channel-skip-p4-balance": ("p4-channel-skip", "p4-balance"),
    "hhfnet-p3-repdown": ("p3-repdown", ""),
    "hhfnet-p3-bilinear": ("", "p3-bilinear"),
    "hhfnet-p3-repdown-bilinear": ("p3-repdown", "p3-bilinear"),
})
BACKBONE_CONTROLS = ("compact-c3k2", "yolo11n-repvit-p4", "yolo11n-repvit-p5")
# Which backbone taps receive parameter-free channel padding instead of the learned adapter.
HHFNET_PAD_TAPS = {
    "hhfnet-proj-learn-learn": (),
    "hhfnet-proj-pad-learn": ("P3",),
    "hhfnet-proj-learn-pad": ("P5",),
    "hhfnet-proj-pad-pad": ("P3", "P5"),
}
VARIANTS = (REP_VIT_VARIANTS + HHFNET_VARIANTS + BACKBONE_CONTROLS + HHFNET_CONTROLS
            + tuple(HHFNET_PAD_TAPS) + HHFNET_FEEDBACK_VARIANTS + tuple(HHFNET_BASE_STRUCTURES)
            + tuple(HHFNET_LAYER_VARIANTS) + CHECKPOINT_RECIPE)


class ScaledShortcut(nn.Module):
    """Weight the backbone shortcut globally or independently for each channel."""

    def __init__(self, block, channels=None):
        super().__init__()
        self.block = block
        self.alpha = nn.Parameter(torch.zeros(() if channels is None else (1, channels, 1, 1)))

    def forward(self, x):
        return self.block(x) + self.alpha.to(dtype=x.dtype) * x


class P4InputBalance(nn.Module):
    """Weight the two concatenated bottom-up P4 inputs using one score per image."""

    def __init__(self, fine_channels, lateral_channels):
        super().__init__()
        self.widths = (fine_channels, lateral_channels)
        self.weight = nn.Parameter(torch.zeros(1, sum(self.widths), 1, 1))

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1)
        shift = 0.5 * F.conv2d(pooled, self.weight).tanh().to(dtype=x.dtype)
        fine, lateral = x.split(self.widths, dim=1)
        return torch.cat((fine * (1 + shift), lateral * (1 - shift)), dim=1)


class ChannelGate(nn.Module):
    """Squeeze-excitation based on global-average pooled channels."""

    def __init__(self, channels, reduction=4, *, hidden=None, activation=None):
        super().__init__()
        hidden = max(4, channels // reduction) if hidden is None else hidden
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU() if activation is None else activation,
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(self.pool(x))


class RepDepthwise(nn.Module):
    """Three parallel spatial paths merged into one convolution for inference."""

    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.conv1 = nn.Conv2d(channels, channels, 1, groups=channels)
        self.norm = nn.BatchNorm2d(channels)
        self.reparam = None

    def forward(self, x):
        if self.reparam is not None:
            return self.reparam(x)
        return self.norm(self.conv3(x) + self.conv1(x) + x)

    @torch.no_grad()
    def fuse(self):
        if self.reparam is not None:
            return
        branch = fuse_conv_bn_eval(self.conv3[0], self.conv3[1])
        branch.weight.add_(F.pad(self.conv1.weight, (1, 1, 1, 1)))
        branch.weight[:, 0, 1, 1].add_(1)
        branch.bias.add_(self.conv1.bias)
        self.reparam = fuse_conv_bn_eval(branch, self.norm)
        del self.conv3, self.conv1, self.norm


class Residual(nn.Sequential):
    """Add the input without introducing another level in checkpoint keys."""

    def forward(self, x):
        return x + super().forward(x)


class RepViTBlock(nn.Module):
    """One supplied RepViT block. The graph handles repeats; both use_hs modes use GELU."""

    def __init__(self, inp, oup, hidden_dim, kernel_size=3, stride=1, use_se=False, use_hs=False):
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("Stride must be 1 or 2")
        self.identity = stride == 1 and inp == oup
        if hidden_dim != 2 * inp:
            raise ValueError("hidden_dim must equal 2 * inp")
        if stride == 1 and not self.identity:
            raise ValueError("Stride 1 requires equal input and output channels for the residual")

        if stride == 2:
            self.token_mixer = nn.Sequential(
                Conv(inp, inp, kernel_size, stride, p=(kernel_size - 1) // 2, g=inp, act=False),
                self._make_se(inp) if use_se else nn.Identity(),
                Conv(inp, oup, 1, act=False),
            )
            # After projection the residual is in the output channel space.
            hidden_dim = 2 * oup
        else:
            self.token_mixer = nn.Sequential(
                RepDepthwise(inp),
                self._make_se(inp) if use_se else nn.Identity(),
            )
        self.channel_mixer = Residual(
            Conv(oup, hidden_dim, 1, act=nn.GELU()),
            Conv(hidden_dim, oup, 1, act=False),
        )
        nn.init.zeros_(self.channel_mixer[-1].bn.weight)

    @staticmethod
    def _make_se(inp):
        # Local equivalent of the supplied layer table's quarter-width ReLU SE.
        gate_width = max(8, int(inp / 4 + 4) // 8 * 8)
        return ChannelGate(inp, hidden=gate_width, activation=nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.token_mixer(x)
        if type(self.channel_mixer) is nn.Sequential:
            # Older whole-model .pt files stored only the residual branch.
            return x + self.channel_mixer(x)
        return self.channel_mixer(x)


class PatchRepViTDownsample(nn.Module):
    """Mix all four spatial positions across channels in parallel with the P1 to P2 token mixer."""

    def __init__(self, block):
        super().__init__()
        if not isinstance(block, RepViTBlock) or block.identity:
            raise ValueError("Expected a stride-two RepViTBlock")
        self.token_mixer = block.token_mixer
        self.channel_mixer = block.channel_mixer
        cin = self.token_mixer[0].conv.in_channels
        cout = self.token_mixer[-1].conv.out_channels
        self.patch = nn.Conv2d(cin, cout, 2, stride=2, bias=False)
        nn.init.zeros_(self.patch.weight)

    def forward(self, x):
        # Match the stride-two 3x3 path's ceil division on odd spatial sizes.
        h, w = x.shape[-2:]
        padded = F.pad(x, (0, w % 2, 0, h % 2)) if w % 2 or h % 2 else x
        return self.channel_mixer(self.token_mixer(x) + self.patch(padded))


class _LegacyRepViTBlock(RepViTBlock):
    """Keep the original SiLU gate for variants built before the supplied layer table."""

    def __init__(self, channels):
        super().__init__(channels, channels, 2 * channels, use_se=True)

    @staticmethod
    def _make_se(inp):
        return ChannelGate(inp)


class ChannelAttentionDownsample(nn.Module):
    """Recalibrate incoming channels, then subsample with separable convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gate = ChannelGate(in_channels)
        self.spatial = DWConv(in_channels, in_channels, 3, 2)
        self.project = Conv(in_channels, out_channels, 1)

    def forward(self, x):
        return self.project(self.spatial(self.gate(x)))


class RIC(nn.Module):
    """Trainable inverse-convolution correction to a nearest-neighbor shortcut."""

    def __init__(self, channels):
        super().__init__()
        self.inverse = nn.ConvTranspose2d(
            channels, channels, 4, stride=2, padding=1, groups=channels, bias=False
        )
        self.gate = ChannelGate(channels)

    def forward(self, x):
        shortcut = F.interpolate(x, scale_factor=2, mode="nearest")
        return shortcut + self.gate(self.inverse(x))


class AFCA(nn.Module):
    """Calibrate channels and compute an input-dependent spatial attention mask."""

    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelGate(channels)
        self.spatial = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, x):
        channels = self.channel(x)
        pooled = torch.cat(
            (channels.mean(dim=1, keepdim=True), channels.amax(dim=1, keepdim=True)),
            dim=1,
        )
        return channels * self.spatial(pooled).sigmoid()


class LightweightBlock(nn.Module):
    """Inverted residual block for the lightweight HHFNet feature paths."""

    def __init__(self, channels):
        super().__init__()
        hidden = channels * 2
        self.expand = Conv(channels, hidden, 1)
        self.spatial = DWConv(hidden, hidden, 3)
        self.project = Conv(hidden, channels, 1, act=False)

    def forward(self, x):
        return x + self.project(self.spatial(self.expand(x)))


class CSF(nn.Module):
    """Exchange feature information between fine and local coarse grids."""

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.fine = Conv(channels, hidden, 1)
        self.down = DWConv(hidden, hidden, 3, 2)
        self.context = LightweightBlock(hidden)
        self.merge = Conv(hidden * 2, channels, 1, act=False)

    def forward(self, x):
        fine = self.fine(x)
        coarse = self.context(self.down(fine))
        feedback = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        return x + self.merge(torch.cat((fine, feedback), dim=1))


class PRFA(nn.Module):
    """Progressively aggregate coarse features with expanded receptive fields."""

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.reduce = Conv(channels, hidden, 1)
        self.fields = nn.ModuleList(
            DWConv(hidden, hidden, 3, d=dilation) for dilation in (1, 2, 3)
        )
        self.merge = Conv(hidden * 4, channels, 1, act=False)

    def forward(self, x):
        current = self.reduce(x)
        levels = [current]
        for field in self.fields:
            current = current + field(current)
            levels.append(current)
        return x + self.merge(torch.cat(levels, dim=1))


class DetailConcat(nn.Module):
    """Adjust the local detail of the P3 lateral branch before top-down fusion."""

    def __init__(self, lateral_channels):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, lateral_channels, 1, 1))

    def forward(self, inputs):
        top_down, lateral = inputs
        local_mean = F.avg_pool2d(lateral, 3, stride=1, padding=1, count_include_pad=False)
        gain = self.gain.tanh().to(dtype=lateral.dtype)
        detail = lateral + gain * (lateral - local_mean)
        return torch.cat((top_down, detail), dim=1)


class CrossScaleFeedbackFusion(nn.Module):
    """Fuse P3, then use P3 to gate feedback from the native P4 map."""

    def __init__(self, fusion, fine_channels, coarse_channels):
        super().__init__()
        self.fusion = fusion
        hidden = fine_channels // 2
        self.fine_gate = Conv(fine_channels, hidden, 1, act=False)
        self.context = Conv(coarse_channels, hidden, 1)
        self.project = Conv(hidden, fine_channels, 1, act=False)
        nn.init.zeros_(self.project.bn.weight)

    def forward(self, inputs):
        merged, coarse = inputs
        fine = self.fusion(merged)
        context = F.interpolate(self.context(coarse), size=fine.shape[-2:], mode="nearest")
        gate = (self.fine_gate(fine) + context).sigmoid()
        return fine + self.project(context * gate)


class Yolo11Head(Detect):
    """Keep the YOLO11 head independent of other Ultralytics models loaded."""

    legacy = False


class P2ClassSkipHead(Yolo11Head):
    """Expose shallow P2 evidence only to the fine-scale classification tower."""

    def __init__(self, nc, ch):
        super().__init__(nc, ch)
        with torch.random.fork_rng(devices=[]):
            self.cls_skip = nn.Conv2d(ch[0], ch[0], 1, bias=False)
            nn.init.zeros_(self.cls_skip.weight)

    def forward(self, inputs):
        # Layer 2 is an auxiliary input, not an extra prediction scale.
        features, lateral = inputs[:self.nl], inputs[self.nl]
        outputs = []
        for i, feature in enumerate(features):
            cls_input = feature + self.cls_skip(lateral) if i == 0 else feature
            outputs.append(torch.cat((self.cv2[i](feature), self.cv3[i](cls_input)), dim=1))
        if self.training:
            return outputs
        decoded = self._inference(outputs)
        return decoded if self.export else (decoded, outputs)


def _feature_stage(block, channels, depth):
    return nn.Sequential(*(block(channels) for _ in range(depth)))


def _separable_down(cin, cout):
    return nn.Sequential(DWConv(cin, cin, 3, 2), Conv(cin, cout, 1))


def _light_merge(cin, cout, block=LightweightBlock):
    return nn.Sequential(Conv(cin, cout, 1), block(cout))


class ZeroPadChannels(nn.Module):
    def __init__(self, extra_channels):
        super().__init__()
        self.extra_channels = extra_channels

    def forward(self, x):
        n, _, h, w = x.shape
        return torch.cat((x, x.new_zeros((n, self.extra_channels, h, w))), dim=1)


def _thesis_repvit_backbone(channels):
    config = yaml_load(Path(__file__).with_name("repvit-thesis-p2-p4-backbone.yaml"))
    layers, widths = [], []
    for source, repeats, operator, args in config["backbone"]:
        if (source, repeats) != (-1, 1):
            raise ValueError("The thesis backbone expects a sequential layer table")
        nominal_width, *settings = args
        out_channels = make_divisible(nominal_width * config["width_multiple"], 8)
        if operator == "Conv":
            layer = Conv(channels, out_channels, *settings)
        elif operator == "SPPF":
            layer = SPPF(channels, out_channels, *settings)
        elif operator == "RepViTBlock":
            layer = RepViTBlock(channels, out_channels, *settings)
        else:
            raise ValueError(f"Unsupported thesis backbone operator {operator}")
        layers.append(layer)
        widths.append(out_channels)
        channels = out_channels
    taps = config["feature_layers"]
    return layers, taps, [widths[index] for index in taps]


def _detector_graph(variant, channels, nc, *, cls_skip=False):
    """Build the channels and routes shared by the reconstructed PAN models."""
    final_rep = variant == "repvit-final"
    if final_rep or variant == "repvit-pan":
        # The supplied 13/16/19 PAN is the earlier P2-P4 graph. Keep its
        # original training recipe accessible under repvit-thesis-p2-p4.
        variant = REP_VIT_THESIS_P2_HEAD
    use_repvit = variant in REP_VIT_VARIANTS
    supplied_backbone = variant == REP_VIT_THESIS_P2_HEAD
    detect_p2 = variant in (REP_VIT_P2_HEAD, REP_VIT_THESIS_P2_HEAD)
    stop_at_p4 = variant in REP_VIT_P4_VARIANTS
    thesis_rep = variant in THESIS_REP_STAGES
    compact = variant in COMPACT_REP_VARIANTS
    hhf_backbone = variant == "hhfnet-backbone-only"
    stock_interfaces = thesis_rep or hhf_backbone or variant in HHFNET_PAD_TAPS
    use_yolo11_neck = supplied_backbone or compact or thesis_rep or hhf_backbone or variant == "repvit-backbone-yolo11neck"
    use_channel_downsample = variant in (
        *THESIS_REP_STAGES[1:], "repvit-downsample", "repvit-ric", "repvit",
        "repvit-compact-separable-gate", *REP_VIT_P4_VARIANTS, *REP_VIT_DROPPED_SCALES,
    )
    use_ric = variant in (*THESIS_REP_STAGES[2:], "repvit-ric", "repvit", REP_VIT_P4_BACKBONE, *REP_VIT_DROPPED_SCALES)
    use_csf = variant in ("hhfnet-csf", "hhfnet")
    use_prfa = variant in ("hhfnet-prfa", "hhfnet", "hhfnet-prfa-csf-p3", "hhfnet-prfa-csf-p4")
    block = _LegacyRepViTBlock if use_repvit else LightweightBlock
    if compact:
        stem, p2, p3, p4, p5 = 16, 24, 64, 64, 88
    elif use_repvit:
        stem, p2, p3, p4, p5 = 16, 24, 48, 80, 128
    else:
        stem, p2, p3, p4, p5 = 24, 40, 80, 128, 192
    if supplied_backbone:
        backbone, taps, (p2, p3, p4) = _thesis_repvit_backbone(channels)
    # Preserve the stock YOLO11n PAN and Detect parameter shapes when comparing backbones.
    skip3, skip4, skip5 = (128, 128, 256) if stock_interfaces else (p3, p4, p5)
    out3 = 64 if stock_interfaces else p3
    layers = []
    saved = set()

    def add(layer, source=-1):
        layer.i = len(layers)
        layer.f = source
        layer.type = type(layer).__name__
        layer.np = sum(param.numel() for param in layer.parameters())
        references = [source] if isinstance(source, int) else source
        saved.update(reference for reference in references if reference != -1)
        layers.append(layer)
        return layer.i

    if variant == "hhfnet-final":
        add_hhfnet_layers(add, channels, nc)
        return nn.Sequential(*layers), sorted(saved)

    def down(cin, cout):
        if use_channel_downsample:
            return ChannelAttentionDownsample(cin, cout)
        if variant == "repvit-compact-conv-gate":
            return nn.Sequential(ChannelGate(cin), Conv(cin, cout, 3, 2))
        if thesis_rep or variant == "repvit-compact-conv":
            return Conv(cin, cout, 3, 2)
        return _separable_down(cin, cout)

    def up(ch):
        return RIC(ch) if use_ric else nn.Upsample(scale_factor=2, mode="nearest")

    def merge(cin, cout, *, deepest=False):
        if use_yolo11_neck:
            # YOLO11n uses one repeat at each fusion and C3k only at the deepest output.
            return C3k2(cin, cout, n=1, c3k=deepest)
        return _light_merge(cin, cout, block)

    def neck_down(ch):
        if final_rep:
            return RepViTBlock(ch, ch, 2 * ch, stride=2, use_se=True)
        if supplied_backbone or hhf_backbone or variant == "repvit-backbone-yolo11neck":
            return Conv(ch, ch, 3, 2)
        return down(ch, ch)

    # Backbone. The stride-two stem is followed by stages P2 to P4 and optionally P5.
    if supplied_backbone:
        for layer in backbone:
            add(layer)
        backbone_p2, backbone_p3, backbone_p4 = taps
    else:
        add(Conv(channels, stem, 3, 2))
        add(down(stem, p2))
        backbone_p2 = add(_feature_stage(block, p2, 1))
        add(down(p2, p3))
        backbone_p3 = add(_feature_stage(block, p3, 2))
        add(down(p3, p4))
        backbone_p4 = add(_feature_stage(block, p4, 2))
    if not stop_at_p4:
        add(down(p4, p5))
        add(_feature_stage(block, p5, 2))
        backbone_p5 = add(SPPF(p5, p5, 5))
        if use_prfa:
            backbone_p5 = add(PRFA(p5))
    if stock_interfaces:
        def adapter(tap, cin, cout):
            # Draw the same initial weights in all four controls so the neck and head
            # start identically for a given seed, even when the adapter is discarded.
            projection = Conv(cin, cout, 1)
            if tap in HHFNET_PAD_TAPS.get(variant, ()):
                return ZeroPadChannels(cout - cin)
            return projection

        backbone_p3 = add(adapter("P3", p3, skip3), backbone_p3)
        if p4 != skip4:
            backbone_p4 = add(Conv(p4, skip4, 1), backbone_p4)
        backbone_p5 = add(adapter("P5", p5, skip5), backbone_p5)

    # Top down. CSF acts on the merged mid- and low-level feature maps.
    neck_p4 = backbone_p4
    if not stop_at_p4:
        add(up(skip5))
        add(Concat(), [-1, backbone_p4])
        neck_p4 = add(merge(skip5 + skip4, skip4))
        if use_csf or variant == "hhfnet-prfa-csf-p4":
            neck_p4 = add(CSF(p4))
    add(ResidualConverse2D(skip4) if final_rep else up(skip4))
    add(Concat(), [-1, backbone_p3])
    head_p3 = add(merge(skip4 + skip3, out3))
    if use_csf or variant == "hhfnet-prfa-csf-p3":
        head_p3 = add(CSF(p3))
    if detect_p2:
        neck_p3 = head_p3
        add(up(out3))
        add(Concat(), [-1, backbone_p2])
        head_p2 = add(merge(out3 + p2, p2))
        add(neck_down(p2))
        add(Concat(), [-1, neck_p3])
        head_p3 = add(merge(p2 + out3, out3))

    # Bottom up. Fuse with the P4 route and with P5 when present.
    add(neck_down(out3))
    add(Concat(), [-1, neck_p4])
    head_p4 = add(merge(out3 + skip4, skip4, deepest=supplied_backbone))
    outputs = [head_p3, head_p4]
    detect_channels = [out3, skip4]
    if detect_p2:
        outputs.insert(0, head_p2)
        detect_channels.insert(0, p2)
    if not stop_at_p4:
        add(neck_down(skip4))
        add(Concat(), [-1, backbone_p5])
        outputs.append(add(merge(skip4 + skip5, skip5, deepest=True)))
        detect_channels.append(skip5)
    dropped = REP_VIT_DROPPED_SCALES.get(variant)
    kept = [index for index in range(len(outputs)) if index != dropped]
    if final_rep:
        outputs = [add(RCSAB(ch, i != 1), outputs[i]) for i, ch in enumerate(detect_channels)]
    if variant in ("repvit", "repvit-thesis", REP_VIT_P4_BACKBONE, *REP_VIT_DROPPED_SCALES):
        attention = [AFCA(ch) for ch in detect_channels]
        outputs = [add(attention[index], outputs[index]) for index in kept]
    head_type = P2ClassSkipHead if cls_skip else Yolo11Head
    head = head_type(nc, ch=detect_channels)
    head.stride = torch.tensor([4.0, 8.0, 16.0] if detect_p2 else [8.0, 16.0, 32.0])[kept]
    if dropped is not None:
        # Build the original head first to preserve tower widths and initialization.
        head.cv2 = nn.ModuleList(head.cv2[index] for index in kept)
        head.cv3 = nn.ModuleList(head.cv3[index] for index in kept)
        head.nl = len(kept)
    add(head, outputs + [backbone_p2] if cls_skip else outputs)
    return nn.Sequential(*layers), sorted(saved)


class ReproductionDetectionModel(DetectionModel):
    """Ultralytics model with an explicit Python graph for the thesis variants."""

    def __init__(self, variant, *, nc=1, ch=3, verbose=False):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown model variant {variant!r}. Choose from {VARIANTS}.")
        if nc < 1 or ch < 1:
            raise ValueError("Class and input channel counts must be positive.")
        use_light_neck = variant in ("hhfnet-neck-only", *HHFNET_FEEDBACK_VARIANTS, *HHFNET_BASE_STRUCTURES,
                                     *HHFNET_LAYER_VARIANTS)
        if use_light_neck or variant in BACKBONE_CONTROLS[1:]:
            super().__init__("yolo11n.yaml", ch=ch, nc=nc, verbose=False)
            if use_light_neck:
                backbone, fusion = HHFNET_LAYER_VARIANTS.get(variant, ("", ""))
                stock_fusion = {"p4-topdown": 13, "p4-bottomup": 19}.get(fusion)
                for index, cin, cout in ((13, 384, 128), (16, 256, 64), (19, 192, 128), (22, 384, 256)):
                    # Draw each candidate so every shared layer starts identically across groups.
                    light_fusion = _light_merge(cin, cout)
                    if index != stock_fusion:
                        self._replace_stage(index, light_fusion)
                for index, width in ((17, 64), (20, 128)):
                    self._replace_stage(index, _separable_down(width, width))
                if backbone == "p2-wide":
                    with torch.random.fork_rng(devices=[]):
                        self._replace_stage(2, C3k2(32, 64, n=1, c3k=False, e=0.375))
                elif backbone == "p4-skip":
                    self._replace_stage(6, ScaledShortcut(self.model[6]))
                elif backbone == "p4-channel-skip":
                    self._replace_stage(6, ScaledShortcut(self.model[6], channels=128))
                elif backbone == "p3-repdown":
                    stock = self.model[3]
                    with torch.random.fork_rng(devices=[]):
                        down = RepConv(stock.conv.in_channels, stock.conv.out_channels, s=2, act=stock.act)
                    down.conv1.conv, down.conv1.bn = stock.conv, stock.bn
                    nn.init.zeros_(down.conv2.bn.weight)
                    self._replace_stage(3, down)
                if fusion == "p4-balance":
                    self._replace_stage(19, nn.Sequential(P4InputBalance(64, 128), self.model[19]))
                elif fusion == "p3-bilinear":
                    self._replace_stage(14, nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
                if variant in HHFNET_FEEDBACK_VARIANTS:
                    self._configure_hhf_feedback(variant)
                elif variant in HHFNET_BASE_STRUCTURES:
                    self._configure_hhf_base(*HHFNET_BASE_STRUCTURES[variant])
            else:
                index, width = (6, 128) if variant == "yolo11n-repvit-p4" else (8, 256)
                self._replace_stage(index, _feature_stage(_LegacyRepViTBlock, width, 2))
            self.yaml["uavdet_variant"] = variant
            if verbose:
                self.info()
            return
        BaseModel.__init__(self)
        self.yaml = {"uavdet_variant": variant, "nc": nc, "ch": ch}
        self.task = "detect"
        cls_skip = variant == REPVIT_GUIDED_CLS
        guided = cls_skip or variant == REPVIT_P2_GUIDED
        use_patch = guided or variant == REPVIT_PATCH
        if use_patch:
            variant = REPVIT_PATCH_BASE
        variant = P2_HAAR_NWD_BASES.get(variant, variant)
        base = V2_VARIANTS.get(variant, variant)
        graph = "repvit-compact-conv" if variant == "compact-c3k2" else MCN_BASES.get(base, base)
        self.model, self.save = _detector_graph(graph, ch, nc, cls_skip=cls_skip)
        if base in MCN_BASES:
            # Keep the seed-matched base graph, including its original Detect routes.
            # These four fusions have the same indices but different input widths.
            for i in (9, 12, 15, 18):
                if not isinstance(self.model[i], Concat):
                    raise ValueError(f"Expected a pyramid concatenation at layer {i}")
                self._replace_stage(i, P2GuidedConcat() if guided and i == 12 else DynamicConcat())
            # Only the original -a2-p4 control disables LL attention. The -ll
            # variant retains the complete V2 neck, including the same MLP.
            context = C3SFCE(
                128, use_attention=base != "hhfnet-mcn-no-attn" and variant not in A2_P4_BASES,
                refine_details=base not in MCN_DIRECT_DETAILS,
            )
            self._replace_stage(7, nn.Sequential(self.model[7], context))
            self._replace_stage(10, nn.Sequential(self.model[10], MPBFC2f(64)))
        if variant in P2_HAAR_BASES:
            if not isinstance(self.model[11], nn.Upsample) or self.model[11].mode != "nearest":
                raise ValueError("Expected P3 to P2 nearest upsampling at layer 11")
            with torch.random.fork_rng(devices=[]):
                self._replace_stage(11, HaarDetailUpsample(64))
            if use_patch:
                with torch.random.fork_rng(devices=[]):
                    self._replace_stage(1, PatchRepViTDownsample(self.model[1]))
        elif variant in P4_REPLACEMENTS:
            # Replace the stride-one RepViTBlock / RFA. Preserve HHFNet's layer 18 tap.
            with torch.random.fork_rng(devices=[]):
                self._replace_stage(6, P4A2C2f())
        elif variant in RELAN_BASES:
            # Insert after building V2 so all shared weights keep their original seed.
            with torch.random.fork_rng(devices=[]):
                self._replace_stage(6, nn.Sequential(self.model[6], P4RELAN()))
        if variant == "compact-c3k2":
            for index, width in ((2, 24), (4, 64), (6, 64), (8, 88)):
                deep = index >= 6
                self._replace_stage(index, C3k2(width, width, n=1, c3k=deep, e=0.5 if deep else 0.25))
        self.names = {i: str(i) for i in range(nc)}
        self.inplace = True
        self.end2end = False
        head = self.model[-1]
        head.inplace = self.inplace
        # Head-only ablations still require P5 input alignment.
        self.stride = torch.tensor([32.0]) if variant == "repvit-no-p5" else head.stride
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()

    def init_criterion(self):
        criterion = super().init_criterion()
        variant = self.yaml.get("uavdet_variant")
        if variant in (REPVIT_PATCH, REPVIT_P2_GUIDED, REPVIT_GUIDED_CLS) or variant in P2_HAAR_NWD_BASES:
            old = criterion.assigner
            criterion.assigner = TinyNWDAssigner(
                topk=old.topk, num_classes=old.num_classes, alpha=old.alpha, beta=old.beta, eps=old.eps
            )
        return criterion

    def _configure_hhf_base(self, p5_operator, use_detail):
        if p5_operator == "bypass":
            self._replace_stage(10, nn.Identity())
        elif p5_operator == "local":
            stage = self.model[10]
            # Keep the split, residual paths, FFN and projections of stock C2PSA.
            # The replacement weights get their own draw without advancing the training RNG.
            with torch.random.fork_rng(devices=[]):
                for block in stage.m:
                    block.attn = DWConv(stage.c, stage.c, 3, act=False)
            self._replace_stage(10, stage)
        if use_detail:
            self._replace_stage(15, DetailConcat(lateral_channels=128))

    def _configure_hhf_feedback(self, variant):
        # P5 after C2PSA feeds both the top-down path and the final P5 fusion.
        context = PRFA(256)
        nn.init.zeros_(context.merge.bn.weight)
        self._replace_stage(10, nn.Sequential(self.model[10], context))
        if variant != "hhfnet-neck-prfa":
            self._replace_stage(15, DetailConcat(lateral_channels=128))
        if variant == "hhfnet-neck-prfa-detail-csf":
            self._replace_stage(16, nn.Sequential(self.model[16], CSF(64)))
        elif variant == "hhfnet-neck-prfa-detail-cross-csf":
            self._replace_stage(16, CrossScaleFeedbackFusion(self.model[16], 64, 128))
            # Layer 13 is the saved top-down P4 fusion also used by the bottom-up path.
            self.model[16].f = [-1, 13]

    def _replace_stage(self, index, stage):
        previous = self.model[index]
        stage.i, stage.f = previous.i, previous.f
        stage.type = type(stage).__name__
        stage.np = sum(p.numel() for p in stage.parameters())
        initialize_weights(stage)
        self.model[index] = stage

    def fuse(self, verbose=True):
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, RepDepthwise):
                module.fuse()
        return super().fuse(verbose=verbose)


def build_model(variant, *, nc=1, ch=3, verbose=False):
    """Build a detector that accepts Ultralytics detection batches and weights."""
    return ReproductionDetectionModel(variant, nc=nc, ch=ch, verbose=verbose)
