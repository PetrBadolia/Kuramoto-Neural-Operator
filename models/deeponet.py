from __future__ import annotations

import os
from typing import Optional

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn.functional as F
from deepxde.nn.pytorch.deeponet import DeepONetCartesianProd
from torch import nn

torch.set_default_device("cpu")

Tensor = torch.Tensor


def _layer_sizes(input_dim: int, hidden_dim: int, output_dim: int, depth: int) -> list[int]:
    if depth < 1:
        raise ValueError("depth must be positive")
    return [int(input_dim), *([int(hidden_dim)] * (int(depth) - 1)), int(output_dim)]


class DeepONet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        size: int = 64,
        basis: int = 128,
        branch_width: int = 64,
        branch_depth: int = 4,
        trunk_width: int = 128,
        trunk_depth: int = 4,
        activation: str = "tanh",
        kernel_initializer: str = "Glorot normal",
        sensor_interpolation: str = "bilinear",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.size = int(size)
        self.sensor_interpolation = str(sensor_interpolation)

        branch = _layer_sizes(
            self.in_channels * self.size * self.size,
            int(branch_width),
            int(basis),
            int(branch_depth),
        )
        trunk = _layer_sizes(2, int(trunk_width), int(basis), int(trunk_depth))
        self.operator = DeepONetCartesianProd(
            layer_sizes_branch=branch,
            layer_sizes_trunk=trunk,
            activation=activation,
            kernel_initializer=kernel_initializer,
            num_outputs=self.out_channels,
            multi_output_strategy=None if self.out_channels == 1 else "independent",
        )
        self.register_buffer("_cached_coords", torch.empty(0), persistent=False)
        self._cached_hw: Optional[tuple[int, int]] = None

    def _coords(self, h: int, w: int, x: Tensor) -> Tensor:
        if (
            self._cached_hw == (h, w)
            and self._cached_coords.device == x.device
            and self._cached_coords.dtype == x.dtype
        ):
            return self._cached_coords
        y = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype)
        x_coord = torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(y, x_coord, indexing="ij")
        self._cached_coords = torch.stack((xx, yy), dim=-1).reshape(h * w, 2)
        self._cached_hw = (h, w)
        return self._cached_coords

    def _branch_values(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (self.size, self.size):
            kwargs = {
                "size": (self.size, self.size),
                "mode": self.sensor_interpolation,
            }
            if self.sensor_interpolation in {"linear", "bilinear", "bicubic", "trilinear"}:
                kwargs.update(align_corners=False, antialias=True)
            x = F.interpolate(x, **kwargs)
        return x.flatten(start_dim=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, h, w = x.shape
        if channels != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {channels}")
        y = self.operator((self._branch_values(x), self._coords(h, w, x)))
        if self.out_channels == 1:
            return y.reshape(batch, 1, h, w)
        return y.permute(0, 2, 1).contiguous().reshape(batch, self.out_channels, h, w)
