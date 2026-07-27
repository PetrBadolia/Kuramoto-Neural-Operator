from __future__ import annotations

from typing import Any, Optional

import torch
from neuralop.models import FNO as NeuralOperatorFNO
from torch import nn

Tensor = torch.Tensor


def _domain_padding_value(padding: float | int | None, size: int) -> Optional[float]:
    if padding is None:
        return None
    value = float(padding)
    if value <= 0:
        return None
    if value >= 1.0:
        value /= float(size)
    return value


def _build_neuralop_fno(
    *,
    in_channels: int,
    out_channels: int,
    modes: int = 16,
    width: int = 64,
    n_layers: int = 4,
    padding: int | float = 8,
    size: int = 64,
    include_grid: bool = True,
    lifting_channel_ratio: int = 2,
    projection_channel_ratio: int = 2,
    **kwargs: Any,
) -> nn.Module:
    parameters: dict[str, Any] = {
        "n_modes": (int(modes), int(modes)),
        "in_channels": int(in_channels),
        "out_channels": int(out_channels),
        "hidden_channels": int(width),
        "n_layers": int(n_layers),
        "lifting_channel_ratio": int(lifting_channel_ratio),
        "projection_channel_ratio": int(projection_channel_ratio),
        "positional_embedding": "grid" if include_grid else None,
    }
    domain_padding = _domain_padding_value(padding, size)
    if domain_padding is not None:
        parameters["domain_padding"] = domain_padding
    parameters.update(kwargs)
    return NeuralOperatorFNO(**parameters)


class FNO(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        modes: int = 16,
        width: int = 64,
        n_layers: int = 4,
        padding: int | float = 8,
        size: int = 64,
        include_grid: bool = True,
        lifting_channel_ratio: int = 2,
        projection_channel_ratio: int = 2,
        **kwargs: Any,
    ):
        super().__init__()
        self.fno = _build_neuralop_fno(
            in_channels=in_channels,
            out_channels=out_channels,
            modes=modes,
            width=width,
            n_layers=n_layers,
            padding=padding,
            size=size,
            include_grid=include_grid,
            lifting_channel_ratio=lifting_channel_ratio,
            projection_channel_ratio=projection_channel_ratio,
            **kwargs,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.fno(x)
