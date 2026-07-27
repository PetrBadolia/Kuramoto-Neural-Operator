from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

Tensor = torch.Tensor


def riesz_transform_2d(x: Tensor, dim: tuple[int, int] = (-2, -1), norm: str = "ortho") -> Tensor:
    return torch.fft.rfftn(x, dim=dim, norm=norm)


def inverse_riesz_transform_2d(x_ft: Tensor, s: tuple[int, int], dim: tuple[int, int] = (-2, -1), norm: str = "ortho") -> Tensor:
    return torch.fft.irfftn(x_ft, s=s, dim=dim, norm=norm)


class _Riesz2d(nn.Module):
    """Riesz spectral convolution from the RNO supplementary code, NCHW form."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        learnable_scale: bool = True,
        scale_init: str = "equal",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)

        scale = 1.0 / max(1, self.in_channels * self.out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(self.in_channels, self.out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(self.in_channels, self.out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

        if learnable_scale:
            if scale_init == "equal":
                init_value = 1.0 / 3.0
            elif scale_init == "ones":
                init_value = 1.0
            elif scale_init == "random":
                init_value = torch.rand(1).item()
            else:
                init_value = 1.0
            self.scale_x = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
            self.scale_r1 = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
            self.scale_r2 = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
        else:
            self.register_buffer("scale_x", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("scale_r1", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("scale_r2", torch.tensor(1.0, dtype=torch.float32))

        self.register_buffer("_local1", torch.empty(0), persistent=False)
        self.register_buffer("_local2", torch.empty(0), persistent=False)
        self._cached_size: Optional[tuple[int, int]] = None

    def _init_freq_grids(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> None:
        if self._cached_size == (h, w) and self._local1.device == device:
            return
        u = torch.fft.fftfreq(h, d=1.0 / h, device=device)
        v = torch.fft.rfftfreq(w, d=1.0 / w, device=device)
        U, V = torch.meshgrid(u, v, indexing="ij")
        mesh = torch.sqrt(U ** 2 + V ** 2)
        zero = torch.zeros_like(U)
        r1 = 1j * torch.where(mesh != 0, U / mesh, zero)
        r2 = 1j * torch.where(mesh != 0, V / mesh, zero)
        self._local1 = r1
        self._local2 = r2
        self._cached_size = (h, w)

    def forward(self, x: Tensor, output_size: Optional[tuple[int, int]] = None) -> Tensor:
        if output_size is None:
            output_size = (x.size(-2), x.size(-1))
        h, w = int(x.size(-2)), int(x.size(-1))
        out_h, out_w = int(output_size[0]), int(output_size[1])
        if out_h != h or out_w != w:
            raise ValueError("This Riesz2d implementation currently keeps the same spatial resolution inside the block")

        self._init_freq_grids(h, w, x.device, x.dtype)
        x_freq = riesz_transform_2d(x, dim=(-2, -1), norm="ortho")
        dir1 = torch.einsum("bixy,xy->bixy", x_freq, self._local1)
        dir2 = torch.einsum("bixy,xy->bixy", x_freq, self._local2)
        enhanced = self.scale_x * x_freq + self.scale_r1 * dir1 + self.scale_r2 * dir2

        freq_width = w // 2 + 1
        output_freq = torch.zeros(x.shape[0], self.out_channels, h, freq_width, device=x.device, dtype=torch.cfloat)
        m1 = min(self.modes1, h)
        m2 = min(self.modes2, freq_width)
        output_freq[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", enhanced[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        output_freq[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", enhanced[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return inverse_riesz_transform_2d(output_freq, s=(h, w), dim=(-2, -1), norm="ortho")


class _RNOBlock2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int = 20, width: int = 128):
        super().__init__()
        self.grid_dim = 2
        width = int(width)
        self.width_list = [width * 2 // 4, width * 3 // 4, width, width, width * 5 // 4]
        self.fc0 = nn.Linear(int(in_channels) + self.grid_dim, self.width_list[0])
        self.conv0 = _Riesz2d(self.width_list[0], self.width_list[1], modes, modes, learnable_scale=True, scale_init="equal")
        self.conv1 = _Riesz2d(self.width_list[1], self.width_list[2], max(1, modes * 3 // 4), max(1, modes * 3 // 4), learnable_scale=True, scale_init="equal")
        self.conv2 = _Riesz2d(self.width_list[2], self.width_list[3], max(1, modes * 2 // 4), max(1, modes * 2 // 4), learnable_scale=True, scale_init="equal")
        self.conv3 = _Riesz2d(self.width_list[3], self.width_list[4], max(1, modes * 2 // 4), max(1, modes * 2 // 4), learnable_scale=True, scale_init="equal")
        self.w0 = nn.Conv1d(self.width_list[0], self.width_list[1], 1)
        self.w1 = nn.Conv1d(self.width_list[1], self.width_list[2], 1)
        self.w2 = nn.Conv1d(self.width_list[2], self.width_list[3], 1)
        self.w3 = nn.Conv1d(self.width_list[3], self.width_list[4], 1)
        self.fc1 = nn.Linear(self.width_list[4], self.width_list[4] * 2)
        self.fc2 = nn.Linear(self.width_list[4] * 2, self.width_list[4] * 2)
        self.fc3 = nn.Linear(self.width_list[4] * 2, int(out_channels))

    def _grid(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, h, 1, 1).expand(b, h, w, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype).view(1, 1, w, 1).expand(b, h, w, 1)
        return torch.cat([xx, yy], dim=-1)

    def forward(self, x_nhwc: Tensor) -> Tensor:
        b, h, w, _ = x_nhwc.shape
        x = torch.cat((x_nhwc, self._grid(b, h, w, x_nhwc.device, x_nhwc.dtype)), dim=-1)
        x = self.fc0(x).permute(0, 3, 1, 2).contiguous()

        x1 = self.conv0(x)
        x2 = self.w0(x.reshape(b, self.width_list[0], h * w)).reshape(b, self.width_list[1], h, w)
        x = F.selu(x1 + x2)

        x1 = self.conv1(x)
        x2 = self.w1(x.reshape(b, self.width_list[1], h * w)).reshape(b, self.width_list[2], h, w)
        x = F.selu(x1 + x2)

        x1 = self.conv2(x)
        x2 = self.w2(x.reshape(b, self.width_list[2], h * w)).reshape(b, self.width_list[3], h, w)
        x = F.selu(x1 + x2)

        x1 = self.conv3(x)
        x2 = self.w3(x.reshape(b, self.width_list[3], h * w)).reshape(b, self.width_list[4], h, w)
        x = x1 + x2

        x = x.permute(0, 2, 3, 1).contiguous()
        x = F.selu(self.fc1(x))
        x = F.selu(self.fc2(x))
        return self.fc3(x)


class RNO(nn.Module):
    """Riesz Neural Operator baseline, adapted from the supplementary code to NCHW."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, size: int = 64, modes: int = 20, width: int = 128):
        super().__init__()
        self.size = int(size)
        self.core = _RNOBlock2d(in_channels=in_channels, out_channels=out_channels, modes=int(modes), width=int(width))

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x.permute(0, 2, 3, 1).contiguous())
        return y.permute(0, 3, 1, 2).contiguous()

