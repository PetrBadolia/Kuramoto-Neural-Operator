from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .fno_deq import _EquilibriumFNOBlock

Tensor = torch.Tensor


class FNOWT(nn.Module):
    """Weight-tied FNO with a fixed, fully differentiable unroll depth."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        modes: int = 12,
        width: int = 32,
        block_depth: int = 3,
        unrolls: int = 4,
        padding: int = 8,
        size: int = 64,
        include_grid: bool = True,
        equilibrium_damping: float = 1.0,
    ):
        super().__init__()
        if int(block_depth) < 1:
            raise ValueError("block_depth must be >= 1")
        if int(unrolls) < 1:
            raise ValueError("unrolls must be >= 1")
        if not 0.0 < float(equilibrium_damping) <= 1.0:
            raise ValueError("equilibrium_damping must be in (0, 1]")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.size = int(size)
        self.unrolls = int(unrolls)
        self.padding = max(0, int(padding))
        self.include_grid = bool(include_grid)

        lifted_channels = self.in_channels + (2 if self.include_grid else 0)
        self.lifting = nn.Sequential(
            nn.Conv2d(lifted_channels, 2 * self.width, 1),
            nn.GELU(),
            nn.Conv2d(2 * self.width, self.width, 1),
        )
        self.equilibrium = _EquilibriumFNOBlock(
            self.width,
            int(modes),
            int(block_depth),
            float(equilibrium_damping),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(self.width, 2 * self.width, 1),
            nn.GELU(),
            nn.Conv2d(2 * self.width, self.out_channels, 1),
        )
        self.last_forward_info: Dict[str, object] = {}
        self.last_backward_info: Dict[str, object] = {
            "iterations": self.unrolls,
            "method": "full_unroll",
        }

    @staticmethod
    def _grid(x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        gy = torch.linspace(0.0, 1.0, height, device=x.device, dtype=x.dtype)
        gx = torch.linspace(0.0, 1.0, width, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        return torch.stack((xx, yy), dim=0).unsqueeze(0).expand(x.shape[0], -1, -1, -1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"FNOWT expects NCHW input, got shape={tuple(x.shape)}")
        original_height, original_width = x.shape[-2:]
        if self.include_grid:
            x = torch.cat((x, self._grid(x)), dim=1)
        source = self.lifting(x)
        if self.padding:
            source = F.pad(source, (0, self.padding, 0, self.padding))

        z = source
        for _ in range(self.unrolls):
            z = self.equilibrium(z, source)
        self.last_forward_info = {
            "iterations": self.unrolls,
            "method": "weight_tied_unroll",
        }

        out = self.projection(z)
        if self.padding:
            out = out[..., :original_height, :original_width]
        return out



