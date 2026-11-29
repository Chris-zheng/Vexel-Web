"""A small U-Net written here (no third-party weights, so no licence to inherit): one grey
channel in, the three maps of ``vexel.runtime.instances.CHANNELS`` out (logits). Four
halvings: inputs must be a multiple of 16 (the desktop pads tiles)."""

from __future__ import annotations

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )  # fmt: skip


class UNet(nn.Module):
    def __init__(self, width: int = 16, levels: int = 4, out_channels: int = 3) -> None:
        super().__init__()
        chans = [width * 2**i for i in range(levels + 1)]
        self.down = nn.ModuleList([_block(1, chans[0])] + [_block(chans[i], chans[i + 1]) for i in range(levels)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False) for _ in range(levels)])
        self.merge = nn.ModuleList([_block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(levels))])
        self.head = nn.Conv2d(chans[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, merge in zip(self.up, self.merge):
            x = merge(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def build(arch: str, out_channels: int = 3) -> UNet:
    from vexel.train.job import ARCHS

    return UNet(width=int(ARCHS[arch]["width"]), out_channels=out_channels)


def parameters_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
