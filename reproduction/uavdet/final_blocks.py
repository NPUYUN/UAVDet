"""Blocks reconstructed from the two supplied training checkpoints.

Child names and tensor dimensions follow the archives. The archives contain
no Python forward methods. See README for the remaining operator assumptions.
"""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Concat, Conv, Detect, SPPF
from ultralytics.nn.modules.block import Bottleneck, C3k


class Converse2D(nn.Module):
    """Depthwise inverse filtering with a nearest-neighbour prior (ConverseNet).

    Solve for the correction to the prior in frequency space. Grouping the
    aliased frequencies avoids subtracting two large terms divided by eps.
    https://github.com/cszn/ConverseNet/blob/main/models/util_converse.py
    """

    def __init__(self, channels, kernel_size=5, scale=2, padding_mode="replicate"):
        super().__init__()
        self.scale, self.kernel_size = scale, kernel_size
        self.padding, self.padding_mode, self.eps = kernel_size - 1, padding_mode, 1e-5
        kernel = torch.randn(1, channels, kernel_size**2).softmax(-1)
        self.weight = nn.Parameter(kernel.reshape(1, channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        s, pad, k = self.scale, self.padding, self.kernel_size
        with torch.autocast(device_type=x.device.type, enabled=False):
            low = F.pad(x.float(), (pad,) * 4, mode=self.padding_mode)
            h, w = low.shape[-2:]
            prior = F.interpolate(low, scale_factor=s, mode="nearest")
            psf = F.pad(self.weight.float(), (0, s * w - k, 0, s * h - k))
            otf = torch.fft.fft2(psf.roll((-(k // 2),) * 2, (-2, -1)))
            reg = torch.sigmoid(self.bias.float() - 9) + self.eps

            def alias(t):
                return t.reshape(*t.shape[:2], s, h, s, w).mean((2, 4))

            residual = torch.fft.fft2(low) - alias(otf * torch.fft.fft2(prior))
            correction = residual / (alias(otf.abs().square()) + reg)
            out = prior + torch.fft.ifft2(otf.conj() * correction.repeat(1, 1, s, s)).real
            margin = pad * s
            if margin:
                out = out[..., margin:-margin, margin:-margin]
            return out.to(x.dtype)


class SEBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 8, bias=False), nn.ReLU(),
            nn.Linear(channels // 8, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x).flatten(1))[:, :, None, None]


class ResidualConverse2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_out = Conv(2 * channels, channels, 1)
        self.conv2d = Converse2D(channels)
        self.se = SEBlock(2 * channels)

    def forward(self, x):
        shortcut = self.upsample(x)
        return self.conv_out(self.se(torch.cat((shortcut, self.conv2d(x)), 1)))


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // 16, 1), nn.ReLU(),
            nn.Conv2d(channels // 16, channels, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        pooled = self.fc(x.mean((2, 3), keepdim=True)) + self.fc(x.amax((2, 3), keepdim=True))
        return x * self.sigmoid(pooled)


class DynamicSpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.kernel_size = 3
        self.kernel_generator = nn.Sequential(
            nn.Conv2d(channels, channels, 1), nn.ReLU(), nn.Conv2d(channels, 9, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        kernel = self.kernel_generator(x)
        patches = F.unfold(x.mean(1, keepdim=True), self.kernel_size, padding=1).view_as(kernel)
        return x * self.sigmoid((patches * kernel).sum(1, keepdim=True))


class RCSAB(nn.Module):
    def __init__(self, channels, flag):
        super().__init__()
        self.flag = flag
        if flag:
            self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))
            self.beta = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.m = nn.Sequential(OrderedDict(
                channel_attention=ChannelAttention(channels),
                dynamic_spatial_attention=DynamicSpatialAttention(channels),
            ))

    def forward(self, x):
        return self.beta * x + self.alpha * self.m(x) if self.flag else x


class C2f_yolo(nn.Module):
    """HHFNet split, local C3k and cross-resolution feedback."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c = c = cout // 2
        self.cv1 = Conv(cin, 2 * c, 1)
        self.cv2 = Conv(2 * c, cout, 1)
        self.m1 = C3k(c, c, n=2)
        self.downsample = Conv(c, c, 3, 2)
        self.m2 = nn.Sequential(Bottleneck(c, c))
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.m3 = nn.Sequential(OrderedDict(bottleneck=Bottleneck(2 * c, c, shortcut=False)))

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, 1)
        local = self.m1(b)
        coarse = self.upsample(self.m2(self.downsample(local)))
        coarse = coarse[..., :local.shape[2], :local.shape[3]]
        return self.cv2(torch.cat((a, self.m3(torch.cat((local, coarse), 1))), 1))


class LocalGlobalFusion(nn.Module):
    def __init__(self, channels, width, kernel):
        super().__init__()
        self.amp = nn.Sequential(
            nn.Conv2d(channels, channels, 1), nn.GELU(),
            nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels),
        )
        self.gate = nn.Sequential(nn.Conv2d(channels, channels, 1))
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.proj1 = nn.Identity() if channels == width else nn.Conv2d(channels, width, 1)
        self.proj2 = nn.Conv2d(channels, channels + width, 1)
        self.mix = nn.Sequential(nn.Conv2d(channels + width, channels + width, 1))

    def forward(self, x, detail):
        amplitude = self.amp(x)
        context = amplitude * self.gate(x)
        local = self.local(detail) + self.proj1(amplitude)
        return self.mix(torch.cat((local, context), 1)) + self.proj2(context)


class ReceptiveFieldAggregator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.alpha = nn.Parameter(torch.ones(dim))
        width = dim // 4
        self.lgf1 = LocalGlobalFusion(width, width, 7)
        self.lgf2 = LocalGlobalFusion(2 * width, width, 9)
        self.lgf3 = LocalGlobalFusion(3 * width, width, 11)

    def forward(self, x):
        a, b, c, d = self.norm(x.movedim(1, -1)).movedim(-1, 1).chunk(4, 1)
        out = self.lgf3(self.lgf2(self.lgf1(a, b), c), d)
        return x + self.alpha[:, None, None] * out


class HHFHead(Detect):
    # Ultralytics changes Detect.legacy on the class when parsing other YAMLs.
    legacy = True


class HHFBoxDetailHead(HHFHead):
    """Route the pre-feedback P2 detail to only the second box regressor."""

    def __init__(self, nc, ch):
        super().__init__(nc, ch)
        with torch.random.fork_rng(devices=[]):
            self.box_detail = nn.Conv2d(ch[1], ch[1], 1, bias=False)
            nn.init.zeros_(self.box_detail.weight)

    def forward(self, inputs):
        # Layer 13 is an auxiliary input, not an extra prediction scale.
        features, shallow = inputs[:self.nl], inputs[self.nl]
        local = shallow - F.avg_pool2d(shallow, 3, stride=1, padding=1, count_include_pad=False)
        detail = self.box_detail(local)
        outputs = []
        for i, feature in enumerate(features):
            boxes = self.cv2[i](feature + detail if i == 1 else feature)
            outputs.append(torch.cat((boxes, self.cv3[i](feature)), 1))
        if self.training:
            return outputs
        decoded = self._inference(outputs)
        return decoded if self.export else (decoded, outputs)


def add_hhfnet_layers(add, channels, nc, *, box_detail=False):
    add(Conv(channels, 16, 3, 2))
    add(Conv(16, 32, 3, 2))
    add(C2f_yolo(32, 64))
    add(Conv(64, 64, 3, 2))
    add(C2f_yolo(64, 128))
    add(Conv(128, 128, 3, 2))
    add(ReceptiveFieldAggregator(128))
    add(SPPF(128, 128, 5))
    add(nn.Upsample(scale_factor=2, mode="nearest"))
    add(Concat(), [-1, 4])
    add(Conv(256, 64, 3))
    add(nn.Upsample(scale_factor=2, mode="nearest"))
    add(Concat(), [-1, 2])
    add(Conv(128, 32, 3))
    add(Conv(32, 32, 3, 2))
    add(Concat(), [-1, 10])
    add(Conv(96, 64, 3))
    add(Conv(64, 64, 3, 2))
    add(Concat(), [-1, 6])
    add(C2f_yolo(32, 32), 13)
    add(C2f_yolo(192, 128), 18)
    head_type = HHFBoxDetailHead if box_detail else HHFHead
    head = head_type(nc, ch=(32, 32, 128))
    head.stride = torch.tensor([4., 4., 16.])
    add(head, [19, 19, 20, 13] if box_detail else [19, 19, 20])
