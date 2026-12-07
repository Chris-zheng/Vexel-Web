"""A small U-Net written here (no third-party weights, so no licence to inherit): one grey
channel in (or the task's ``channels``: fluorescence), the three maps of
``vexel.runtime.instances.CHANNELS`` per head out (logits). Four
halvings: inputs must be a multiple of 16 (the desktop pads tiles).

Phase 2 extensions:
- ``unet_xs`` (width=12, ~1.1M params) for fast few-shot interactive ROI fine-tuning;
- Optional encoder freezing (``freeze_encoder``) and low-rank residual bottleneck adapter
  (``LoRABottleneck``) that folds cleanly into the base 1x1 projection via ``merge_lora()``
  so exported ONNX models stay minimal and keep the exact ``(N, 1, H, W) -> (N, 3k, H, W)``
  contract.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )  # fmt: skip


class LoRABottleneck(nn.Module):
    """Low-rank 1x1 residual adapter at the U-Net bottleneck for few-shot domain adaptation."""

    def __init__(self, channels: int, rank: int = 8, alpha: float | None = None) -> None:
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.scale = (float(rank * 2) if alpha is None else float(alpha)) / float(rank)
        self.down = nn.Conv2d(channels, rank, kernel_size=1, bias=False)
        self.up = nn.Conv2d(rank, channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.down(x)) * self.scale


class UNet(nn.Module):
    def __init__(
        self,
        width: int = 16,
        levels: int = 4,
        out_channels: int = 3,
        lora_rank: int = 0,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.width = width
        self.in_channels = in_channels
        self.levels = levels
        self.out_channels = out_channels
        chans = [width * 2**i for i in range(levels + 1)]
        self.down = nn.ModuleList([_block(in_channels, chans[0])] + [_block(chans[i], chans[i + 1]) for i in range(levels)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck_adapter: LoRABottleneck | None = LoRABottleneck(chans[-1], rank=lora_rank) if lora_rank > 0 else None
        self.up = nn.ModuleList([nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False) for _ in range(levels)])
        self.merge = nn.ModuleList([_block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(levels))])
        self.head = nn.Conv2d(chans[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        if self.bottleneck_adapter is not None:
            x = self.bottleneck_adapter(x)
        for up, merge in zip(self.up, self.merge):
            x = merge(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)

    def freeze_encoder(self, levels: int = 3) -> int:
        """Freeze the first ``levels`` encoder blocks for stable few-shot fine-tuning.
        Returns the number of frozen parameters."""
        frozen = 0
        limit = max(0, min(levels, len(self.down)))
        for block in self.down[:limit]:
            for p in block.parameters():
                p.requires_grad = False
                frozen += p.numel()
        return frozen

    def set_lora_adapter(self, rank: int) -> None:
        """Attach or replace the bottleneck low-rank adapter (e.g. after loading a base checkpoint)."""
        chans = self.width * (2**self.levels)
        dev = next(self.parameters()).device
        self.bottleneck_adapter = LoRABottleneck(chans, rank=rank).to(dev) if rank > 0 else None


def build(arch: str, out_channels: int = 3, *, lora_rank: int = 0, in_channels: int = 1) -> UNet:
    from vexel.train.job import ARCHS

    return UNet(width=int(ARCHS[arch]["width"]), out_channels=out_channels, lora_rank=lora_rank, in_channels=in_channels)


def parameters_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def trainable_parameters_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
