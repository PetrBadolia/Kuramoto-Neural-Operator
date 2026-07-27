from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: int = 32,
        pad_mode: str = "replicate",
    ):
        super().__init__()
        c = int(channels)
        self.pad_mode = str(pad_mode)
        self.encoder1 = self._block(in_channels, c, "enc1")
        self.pool1 = nn.MaxPool2d(2, 2)
        self.encoder2 = self._block(c, 2 * c, "enc2")
        self.pool2 = nn.MaxPool2d(2, 2)
        self.encoder3 = self._block(2 * c, 4 * c, "enc3")
        self.pool3 = nn.MaxPool2d(2, 2)
        self.encoder4 = self._block(4 * c, 8 * c, "enc4")
        self.pool4 = nn.MaxPool2d(2, 2)
        self.bottleneck = self._block(8 * c, 16 * c, "bottleneck")
        self.upconv4 = nn.ConvTranspose2d(16 * c, 8 * c, 2, 2)
        self.decoder4 = self._block(16 * c, 8 * c, "dec4")
        self.upconv3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2)
        self.decoder3 = self._block(8 * c, 4 * c, "dec3")
        self.upconv2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2)
        self.decoder2 = self._block(4 * c, 2 * c, "dec2")
        self.upconv1 = nn.ConvTranspose2d(2 * c, c, 2, 2)
        self.decoder1 = self._block(2 * c, c, "dec1")
        self.conv = nn.Conv2d(c, out_channels, 1)

    @staticmethod
    def _block(in_channels: int, out_channels: int, name: str) -> nn.Sequential:
        return nn.Sequential(
            OrderedDict(
                [
                    (f"{name}conv1", nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)),
                    (f"{name}norm1", nn.BatchNorm2d(out_channels)),
                    (f"{name}tanh1", nn.Tanh()),
                    (f"{name}conv2", nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)),
                    (f"{name}norm2", nn.BatchNorm2d(out_channels)),
                    (f"{name}tanh2", nn.Tanh()),
                ]
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        pad_h = (-h) % 16
        pad_w = (-w) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=self.pad_mode)

        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))
        z = self.bottleneck(self.pool4(e4))
        z = self.decoder4(torch.cat((self.upconv4(z), e4), dim=1))
        z = self.decoder3(torch.cat((self.upconv3(z), e3), dim=1))
        z = self.decoder2(torch.cat((self.upconv2(z), e2), dim=1))
        z = self.decoder1(torch.cat((self.upconv1(z), e1), dim=1))
        return self.conv(z)[..., :h, :w]
