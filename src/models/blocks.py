"""Encoder and decoder blocks used by MNAD.

The 32x32x512 latent map follows the MNAD specification. Intermediate channel
widths are the concrete design documented in the project brief.
"""

from __future__ import annotations

import torch
from torch import nn


def conv_bn_relu(in_channels: int, out_channels: int) -> list[nn.Module]:
    """Return one convolution, batch normalization and in-place ReLU."""
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]


class Encoder(nn.Module):
    """Four-stage encoder returning the latent map and high-resolution skips."""

    def __init__(self, in_channels: int, feature_dim: int = 512) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            *conv_bn_relu(in_channels, 64), *conv_bn_relu(64, 64)
        )
        self.block2 = nn.Sequential(*conv_bn_relu(64, 128), *conv_bn_relu(128, 128))
        self.block3 = nn.Sequential(*conv_bn_relu(128, 256), *conv_bn_relu(256, 256))
        self.block4 = nn.Sequential(
            *conv_bn_relu(256, feature_dim),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        skip1 = self.block1(x)
        skip2 = self.block2(self.pool(skip1))
        skip3 = self.block3(self.pool(skip2))
        latent = self.block4(self.pool(skip3))
        return latent, (skip1, skip2, skip3)


class Decoder(nn.Module):
    """Three-stage decoder, optionally using prediction U-Net skip connections."""

    def __init__(
        self, in_channels: int, out_channels: int = 3, use_skip: bool = False
    ) -> None:
        super().__init__()
        self.use_skip = use_skip
        skip_channels = (256, 128, 64) if use_skip else (0, 0, 0)
        self.deep = nn.Sequential(
            *conv_bn_relu(in_channels, 512), *conv_bn_relu(512, 512)
        )
        self.up1 = nn.ConvTranspose2d(
            512, 256, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.stage2 = nn.Sequential(
            *conv_bn_relu(256 + skip_channels[0], 256), *conv_bn_relu(256, 256)
        )
        self.up2 = nn.ConvTranspose2d(
            256, 128, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.stage3 = nn.Sequential(
            *conv_bn_relu(128 + skip_channels[1], 128), *conv_bn_relu(128, 128)
        )
        self.up3 = nn.ConvTranspose2d(
            128, 64, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.head = nn.Sequential(
            *conv_bn_relu(64 + skip_channels[2], 64),
            *conv_bn_relu(64, 64),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(
        self,
        x: torch.Tensor,
        skips: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.use_skip and skips is None:
            raise ValueError("Skip features are required by the prediction decoder.")
        x = self.up1(self.deep(x))
        if self.use_skip:
            x = torch.cat((x, skips[2]), dim=1)
        x = self.up2(self.stage2(x))
        if self.use_skip:
            x = torch.cat((x, skips[1]), dim=1)
        x = self.up3(self.stage3(x))
        if self.use_skip:
            x = torch.cat((x, skips[0]), dim=1)
        return self.head(x)
