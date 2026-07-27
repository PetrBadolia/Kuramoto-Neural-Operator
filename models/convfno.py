from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .fno import _build_neuralop_fno

Tensor = torch.Tensor


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class _LocalUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 32,
        base_channels: int = 16,
    ):
        super().__init__()
        c = int(base_channels)
        self.enc0 = _DoubleConv(in_channels, c)
        self.enc1 = _DoubleConv(c, 2 * c)
        self.enc2 = _DoubleConv(2 * c, 4 * c)
        self.bottleneck = _DoubleConv(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2, 2)
        self.up2 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2)
        self.dec2 = _DoubleConv(8 * c, 4 * c)
        self.up1 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2)
        self.dec1 = _DoubleConv(4 * c, 2 * c)
        self.up0 = nn.ConvTranspose2d(2 * c, c, 2, 2)
        self.dec0 = _DoubleConv(2 * c, c)
        self.out = nn.Conv2d(c, out_channels, 1)

    @staticmethod
    def _match(x: Tensor, reference: Tensor) -> Tensor:
        if x.shape[-2:] == reference.shape[-2:]:
            return x
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: Tensor) -> Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        z = self.bottleneck(self.pool(e2))
        z = self.dec2(torch.cat((self._match(self.up2(z), e2), e2), dim=1))
        z = self.dec1(torch.cat((self._match(self.up1(z), e1), e1), dim=1))
        z = self.dec0(torch.cat((self._match(self.up0(z), e0), e0), dim=1))
        return self.out(z)


class ConvFNO(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        modes: int = 32,
        width: int = 64,
        n_layers: int = 4,
        lifting_channels: int = 128,
        projection_channels: int = 128,
        size: int = 64,
        include_grid: bool = True,
        lsf_channels: int = 32,
        unet_base_channels: int = 16,
        resizing_scheme: int = 2,
        interpolation_mode: str = "bicubic",
        norm: str | None = "group_norm",
        use_mlp: bool = True,
        skip: str | None = "linear",
        factorization: str | None = "Tucker",
        factorization_rank: int | float = 1,
        factorized_implementation: str = "factorized",
        padding: int | float = 0,
        **fno_kwargs: Any,
    ):
        super().__init__()
        if resizing_scheme not in (0, 1, 2):
            raise ValueError("resizing_scheme must be 0, 1, or 2")
        if lifting_channels % width or projection_channels % width:
            raise ValueError("lifting_channels and projection_channels must be multiples of width")

        self.in_channels = int(in_channels)
        self.size = int(size)
        self.include_grid = bool(include_grid)
        self.resizing_scheme = int(resizing_scheme)
        self.interpolation_mode = str(interpolation_mode)

        augmented_channels = self.in_channels + (2 if self.include_grid else 0)
        self.local = _LocalUNet(
            in_channels=augmented_channels,
            out_channels=int(lsf_channels),
            base_channels=int(unet_base_channels),
        )
        parameters = dict(fno_kwargs)
        parameters.update(
            norm=norm,
            use_channel_mlp=bool(use_mlp),
            fno_skip=skip,
            channel_mlp_skip=skip,
            factorization=factorization,
            rank=factorization_rank,
            implementation=factorized_implementation,
        )
        self.fno = _build_neuralop_fno(
            in_channels=augmented_channels + int(lsf_channels),
            out_channels=int(out_channels),
            modes=int(modes),
            width=int(width),
            n_layers=int(n_layers),
            padding=padding,
            size=self.size,
            include_grid=False,
            lifting_channel_ratio=int(lifting_channels) // int(width),
            projection_channel_ratio=int(projection_channels) // int(width),
            **parameters,
        )

    def _coordinates(self, x: Tensor) -> Tensor:
        if not self.include_grid:
            return x
        h, w = x.shape[-2:]
        y = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype)
        x_coord = torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(y, x_coord, indexing="ij")
        grid = torch.stack((xx, yy), dim=0).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        return torch.cat((x, grid), dim=1)

    def _resize(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        kwargs: dict[str, Any] = {"size": size, "mode": self.interpolation_mode}
        if self.interpolation_mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            kwargs["align_corners"] = False
        if self.interpolation_mode in {"bilinear", "bicubic"}:
            kwargs["antialias"] = True
        return F.interpolate(x, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        original_size = tuple(x.shape[-2:])
        train_size = (self.size, self.size)

        if self.resizing_scheme == 1:
            local_x = self._resize(x, train_size) if original_size != train_size else x
            augmented = self._coordinates(local_x)
            out = self.fno(torch.cat((augmented, self.local(augmented)), dim=1))
            return self._resize(out, original_size) if out.shape[-2:] != original_size else out

        if self.resizing_scheme == 2:
            local_x = self._resize(x, train_size) if original_size != train_size else x
            local = self.local(self._coordinates(local_x))
            if local.shape[-2:] != original_size:
                local = self._resize(local, original_size)
            return self.fno(torch.cat((self._coordinates(x), local), dim=1))

        augmented = self._coordinates(x)
        return self.fno(torch.cat((augmented, self.local(augmented)), dim=1))
