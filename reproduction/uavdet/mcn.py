"""MCN-YOLO-inspired adapters, not the authors' implementation.

The public abstract (10.20165/j.cnki.ISSN1673-629X.2026.0191) describes
multi-scale branches, Haar features and adaptive pyramid fusion. The branch
widths, residual scales and placement of YOLO12 attention here are our design.
"""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv
from ultralytics.nn.modules.block import A2C2f, ABlock


MCN_BASES = {
    "repvit-mcn": "repvit-final",
    "repvit-pan-mcn-v2": "repvit-pan",
    "hhfnet-mcn": "hhfnet-final",
    "hhfnet-mcn-v2": "hhfnet-final",
    "hhfnet-mcn-no-attn": "hhfnet-final",
}
MCN_DIRECT_DETAILS = frozenset({"hhfnet-mcn-v2", "repvit-pan-mcn-v2"})
RELAN_BASES = {
    "repvit-pan-mcn-v2-relan": "repvit-pan-mcn-v2",
    "hhfnet-mcn-v2-relan": "hhfnet-mcn-v2",
}
A2_P4_BASES = {f"{name}-a2-p4": name for name in RELAN_BASES.values()}
A2_P4_LL_BASES = {f"{variant}-ll": base for variant, base in A2_P4_BASES.items()}
P4_REPLACEMENTS = {**A2_P4_BASES, **A2_P4_LL_BASES}
P2_HAAR_BASES = {f"{name}-p2-haar": name for name in RELAN_BASES.values()}
P2_HAAR_NWD_BASES = {'repvit-pan-mcn-v2-p2-haar-nwd': 'repvit-pan-mcn-v2-p2-haar'}


class HaarDetailUpsample(nn.Module):
    """Upsample P3 by two, preserving the mean of each corresponding P2 cell group."""

    def __init__(self, channels=64):
        super().__init__()
        # Three detail coefficients per channel. Zero starts exactly at V2 nearest.
        self.detail = nn.Conv2d(channels, 3 * channels, 3, padding=1, groups=channels, bias=False)
        nn.init.zeros_(self.detail.weight)

    def forward(self, x):
        # Ignore flat features, including on image boundaries.
        contrast = x - F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        lh, hl, hh = self.detail(contrast).unflatten(1, (x.shape[1], 3)).unbind(2)
        # Inverse Haar with LL = 2*x. PixelShuffle expects TL, TR, BL, BR.
        residual = torch.stack((lh + hl + hh, -lh + hl - hh,
                                lh - hl - hh, -lh - hl + hh), dim=2)
        return F.pixel_shuffle((x.unsqueeze(2) + 0.5 * residual).flatten(1, 2), 2)


class P4A2C2f(A2C2f):
    """A stride-16 feature extractor with two area-attention blocks."""

    def __init__(self, *, residual=False):
        super().__init__(128, 128, n=1, a2=True, area=4, residual=residual, mlp_ratio=2.0, e=0.5)

    def forward(self, x):
        h, w = x.shape[-2:]
        # Stride-16 rectangular inputs may not divide evenly into four areas.
        if (h * w) % 4:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        return super().forward(x)[..., :h, :w]


class P4RELAN(P4A2C2f):
    """Keep the previous stacked variant and its serialized checkpoints loadable."""

    def __init__(self):
        super().__init__(residual=True)


class MPBFC2f(nn.Module):
    """Refine P3 with parallel local, wider-context and image-level branches."""

    def __init__(self, channels=64):
        super().__init__()
        c = channels // 4
        self.split = Conv(channels, 2 * c, 1)
        self.local = Conv(c, c, 3, g=c)
        self.wide = Conv(c, c, 5, g=c, d=2)
        self.global_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())
        self.project = Conv(4 * c, channels, 1, act=False)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        skip, stem = self.split(x).chunk(2, 1)
        merged = torch.cat((skip, stem * self.global_gate(stem), self.local(stem), self.wide(stem)), 1)
        return x + self.scale * self.project(merged)


class LowBandMLP(nn.Module):
    """Control for ABlock: remove just the attention update, retaining the residual MLP."""

    def __init__(self, block):
        super().__init__()
        self.mlp = block.mlp

    def forward(self, x):
        return x + self.mlp(x)


class HaarContext(nn.Module):
    """Learn context on LL and optionally refine the three detail bands at half size."""

    def __init__(self, channels=32, *, use_attention=True, refine_details=True):
        super().__init__()
        self.channels = channels
        filters = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                                [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32)
        self.register_buffer("haar", filters.reshape(4, 1, 2, 2).repeat(channels, 1, 1, 1) / 2)
        # Draw both branches in every variant to keep downstream initializations seed-matched.
        block = ABlock(channels, num_heads=channels // 32, mlp_ratio=2.0, area=4)
        high = Conv(3 * channels, 3 * channels, 3, g=3 * channels, act=False)
        self.low = block if use_attention else LowBandMLP(block)
        self.high = high if refine_details else None

    def decompose(self, x):
        bands = F.conv2d(x, self.haar, stride=2, groups=self.channels)
        return bands.unflatten(1, (self.channels, 4))

    def reconstruct(self, bands):
        return F.conv_transpose2d(bands.flatten(1, 2), self.haar, stride=2, groups=self.channels)

    def forward(self, x):
        h, w = x.shape[-2:]
        # YOLO12's four areas need a multiple of four tokens even on rectangular inputs.
        if h % 4 or w % 4:
            x = F.pad(x, (0, -w % 4, 0, -h % 4))
        bands = self.decompose(x)
        low = self.low(bands[:, :, 0].contiguous())
        # V2 passes LH, HL and HH unchanged to the inverse transform. Replacing
        # self.high with Identity would double them through the residual path.
        high = bands[:, :, 1:]
        if self.high is not None:
            detail = high.flatten(1, 2)
            high = (detail + self.high(detail)).unflatten(1, (self.channels, 3))
        fused = torch.cat((low.unsqueeze(2), high), 2)
        return self.reconstruct(fused)[..., :h, :w]


class C3SFCE(nn.Module):
    """P4 split-transform-merge with a spatial and a wavelet path."""

    def __init__(self, channels=128, *, use_attention=True, refine_details=True):
        super().__init__()
        c = channels // 4
        self.spatial = nn.Sequential(Conv(channels, c, 1), Conv(c, c, 3, g=c), Conv(c, c, 3, d=2, g=c))
        self.frequency = nn.Sequential(
            Conv(channels, c, 1), HaarContext(c, use_attention=use_attention, refine_details=refine_details)
        )
        self.merge = Conv(2 * c, channels, 1, act=False)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x):
        return x + self.scale * self.merge(torch.cat((self.spatial(x), self.frequency(x)), 1))


class DynamicConcat(nn.Module):
    """Two spatially varying weights, initialized to exactly the old concatenation."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Conv2d(2, 1, 3, padding=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, inputs):
        a, b = inputs
        pooled = torch.cat((a.mean(1, keepdim=True), b.mean(1, keepdim=True)), dim=1)
        delta = 0.5 * self.gate(pooled).tanh()
        return torch.cat((a * (1 + delta), b * (1 - delta)), dim=1)


class P2GuidedConcat(DynamicConcat):
    """Correct the four Haar subpixels using the aligned backbone P2 residual."""

    def __init__(self, lateral_channels=32, top_channels=64):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.inject = nn.Conv2d(lateral_channels, top_channels, 1, bias=False)
            nn.init.zeros_(self.inject.weight)

    def correction(self, lateral):
        # Subtract each 2x2 mean. The bias-free projection preserves zero cell means.
        pooled = F.avg_pool2d(lateral, 2, stride=2, ceil_mode=True)
        mean = F.interpolate(pooled, scale_factor=2, mode="nearest")
        return self.inject(lateral - mean[..., :lateral.shape[-2], :lateral.shape[-1]])

    def forward(self, inputs):
        top, lateral = inputs
        return super().forward((top + self.correction(lateral), lateral))
