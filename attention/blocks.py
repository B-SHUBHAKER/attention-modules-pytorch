"""Attention blocks that re-weight CNN feature maps.

SE: squeeze-and-excitation (Hu, Shen and Sun, CVPR 2018).
CBAM: convolutional block attention module (Woo et al., ECCV 2018).
ECA: efficient channel attention (Wang et al., CVPR 2020).
"""
import math

import torch
from torch import nn


class SE(nn.Module):
    """Global average pool -> FC (C -> C/r) -> ReLU -> FC (C/r -> C) -> sigmoid -> scale."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True),
                                nn.Linear(hidden, channels), nn.Sigmoid())

    def gate(self, x):
        return self.fc(x.mean((2, 3)))

    def forward(self, x):
        return x * self.gate(x)[:, :, None, None]


class ChannelAttention(nn.Module):
    """CBAM channel branch: a shared MLP on both average- and max-pooled descriptors."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, x):
        a = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        return torch.sigmoid(a)


class SpatialAttention(nn.Module):
    """CBAM spatial branch: k x k convolution over [mean over channels, max over channels]."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    """Channel attention, then spatial attention, applied in sequence."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


def eca_kernel_size(channels, gamma=2, b=1):
    """k = |log2(C)/gamma + b/gamma|, rounded to the nearest odd number (ECA-Net eq. 12)."""
    t = int(abs(math.log2(channels) / gamma + b / gamma))
    return t if t % 2 else t + 1


class ECA(nn.Module):
    """Global average pool -> 1-D convolution across channels (no reduction) -> sigmoid -> scale."""

    def __init__(self, channels):
        super().__init__()
        k = eca_kernel_size(channels)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = self.conv(x.mean((2, 3))[:, None, :])
        return x * torch.sigmoid(y)[:, 0, :, None, None]
