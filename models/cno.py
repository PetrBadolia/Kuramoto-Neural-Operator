from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


def _bicubic(x: Tensor, size: int) -> Tensor:
    target = (int(size), int(size))
    if tuple(x.shape[-2:]) == target:
        return x
    return F.interpolate(x, size=target, mode="bicubic", antialias=True)


def _spectral_resize(x: Tensor, size: Sequence[int]) -> Tensor:
    out_h, out_w = int(size[0]), int(size[1])
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    if (in_h, in_w) == (out_h, out_w):
        return x

    x_ft = torch.fft.rfft2(x)
    out_ft = x_ft.new_zeros((*x.shape[:-2], out_h, out_w // 2 + 1))
    modes_h = min(in_h // 2, out_h // 2)
    modes_w = min(in_w // 2 + 1, out_w // 2 + 1)
    out_ft[..., :modes_h, :modes_w] = x_ft[..., :modes_h, :modes_w]
    if modes_h:
        out_ft[..., -modes_h:, :modes_w] = x_ft[..., -modes_h:, :modes_w]
    out = torch.fft.irfft2(out_ft, s=(out_h, out_w))
    return out * (float(out_h * out_w) / float(in_h * in_w))


class _CNOActivation(nn.Module):
    def __init__(self, channels: int, in_size: int, out_size: int):
        super().__init__()
        self.in_size = int(in_size)
        self.out_size = int(out_size)
        self.activation = nn.LeakyReLU()
        self.bias = nn.Parameter(torch.zeros(int(channels)))

    def forward(self, x: Tensor) -> Tensor:
        x = _bicubic(x, 2 * self.in_size)
        x = self.activation(x)
        x = _bicubic(x, self.in_size)
        x = _bicubic(x, self.out_size)
        return x + self.bias.view(1, -1, 1, 1).to(dtype=x.dtype)


class _CNOBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        in_size: int,
        out_size: int,
        *,
        conv_kernel: int = 3,
        batch_norm: bool = True,
    ):
        super().__init__()
        pad = (int(conv_kernel) - 1) // 2
        self.convolution = nn.Conv2d(
            int(in_channels), int(out_channels), int(conv_kernel), padding=pad
        )
        self.batch_norm = nn.BatchNorm2d(int(out_channels)) if batch_norm else nn.Identity()
        self.activation = _CNOActivation(int(out_channels), int(in_size), int(out_size))

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.batch_norm(self.convolution(x)))


class _LiftProjectBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        in_size: int,
        out_size: int,
        *,
        latent_dim: int = 64,
        conv_kernel: int = 3,
        batch_norm: bool = False,
    ):
        super().__init__()
        self.inter_CNOBlock = _CNOBlock(
            in_channels,
            latent_dim,
            in_size,
            out_size,
            conv_kernel=conv_kernel,
            batch_norm=batch_norm,
        )
        pad = (int(conv_kernel) - 1) // 2
        self.convolution = nn.Conv2d(
            int(latent_dim), int(out_channels), int(conv_kernel), padding=pad
        )
        self.batch_norm = nn.BatchNorm2d(int(out_channels)) if batch_norm else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.batch_norm(self.convolution(self.inter_CNOBlock(x)))


class _CNOResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        size: int,
        *,
        conv_kernel: int = 3,
        batch_norm: bool = True,
    ):
        super().__init__()
        channels = int(channels)
        pad = (int(conv_kernel) - 1) // 2
        self.convolution1 = nn.Conv2d(channels, channels, int(conv_kernel), padding=pad)
        self.convolution2 = nn.Conv2d(channels, channels, int(conv_kernel), padding=pad)
        self.batch_norm1 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.batch_norm2 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.activation = _CNOActivation(channels, int(size), int(size))

    def forward(self, x: Tensor) -> Tensor:
        out = self.convolution1(x)
        out = self.batch_norm1(out)
        out = self.activation(out)
        out = self.convolution2(out)
        out = self.batch_norm2(out)
        return x + out


class _CNO2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        in_size: int,
        N_layers: int,
        N_res: int = 1,
        N_res_neck: int = 6,
        channel_multiplier: int = 32,
        conv_kernel: int = 3,
        batch_norm: bool = True,
        out_dim: int = 1,
        out_size: int = 1,
        latent_lift_proj_dim: int = 64,
        add_inv: bool = True,
    ):
        super().__init__()
        self.N_layers = int(N_layers)
        self.N_res = int(N_res)
        self.N_res_neck = int(N_res_neck)
        self.in_size = int(in_size)
        self.out_size = self.in_size if int(out_size) == 1 else int(out_size)
        self.add_inv = bool(add_inv)
        if self.N_layers < 1:
            raise ValueError("N_layers must be at least one")
        if self.in_size % (2**self.N_layers):
            raise ValueError("in_size must be divisible by 2**N_layers")
        if self.out_size % (2**self.N_layers):
            raise ValueError("out_size must be divisible by 2**N_layers")

        self.lift_dim = int(channel_multiplier) // 2
        self.encoder_features = [self.lift_dim] + [
            (2**i) * int(channel_multiplier) for i in range(self.N_layers)
        ]
        self.decoder_features_in = list(reversed(self.encoder_features[1:]))
        self.decoder_features_out = list(reversed(self.encoder_features[:-1]))
        for i in range(1, self.N_layers):
            self.decoder_features_in[i] *= 2
        self.inv_features = list(self.decoder_features_in)
        self.inv_features.append(self.encoder_features[0] + self.decoder_features_out[-1])

        self.encoder_sizes = [self.in_size // (2**i) for i in range(self.N_layers + 1)]
        self.decoder_sizes = [
            self.out_size // (2 ** (self.N_layers - i)) for i in range(self.N_layers + 1)
        ]

        block_kwargs = {
            "conv_kernel": int(conv_kernel),
            "batch_norm": bool(batch_norm),
        }
        self.lift = _LiftProjectBlock(
            int(in_dim),
            self.encoder_features[0],
            self.in_size,
            self.encoder_sizes[0],
            latent_dim=int(latent_lift_proj_dim),
            conv_kernel=int(conv_kernel),
            batch_norm=False,
        )
        self.project = _LiftProjectBlock(
            self.encoder_features[0] + self.decoder_features_out[-1],
            int(out_dim),
            self.decoder_sizes[-1],
            self.out_size,
            latent_dim=int(latent_lift_proj_dim),
            conv_kernel=int(conv_kernel),
            batch_norm=False,
        )
        self.encoder = nn.ModuleList(
            _CNOBlock(
                self.encoder_features[i],
                self.encoder_features[i + 1],
                self.encoder_sizes[i],
                self.encoder_sizes[i + 1],
                **block_kwargs,
            )
            for i in range(self.N_layers)
        )
        self.ED_expansion = nn.ModuleList(
            _CNOBlock(
                self.encoder_features[i],
                self.encoder_features[i],
                self.encoder_sizes[i],
                self.decoder_sizes[self.N_layers - i],
                **block_kwargs,
            )
            for i in range(self.N_layers + 1)
        )
        self.decoder = nn.ModuleList(
            _CNOBlock(
                self.decoder_features_in[i],
                self.decoder_features_out[i],
                self.decoder_sizes[i],
                self.decoder_sizes[i + 1],
                **block_kwargs,
            )
            for i in range(self.N_layers)
        )
        self.decoder_inv = nn.ModuleList(
            _CNOBlock(
                self.inv_features[i],
                self.inv_features[i],
                self.decoder_sizes[i],
                self.decoder_sizes[i],
                **block_kwargs,
            )
            for i in range(self.N_layers + 1)
        )

        residuals = []
        for level in range(self.N_layers):
            residuals.extend(
                _CNOResidualBlock(
                    self.encoder_features[level],
                    self.encoder_sizes[level],
                    **block_kwargs,
                )
                for _ in range(self.N_res)
            )
        residuals.extend(
            _CNOResidualBlock(
                self.encoder_features[self.N_layers],
                self.encoder_sizes[self.N_layers],
                **block_kwargs,
            )
            for _ in range(self.N_res_neck)
        )
        self.res_nets = nn.Sequential(*residuals)

    def forward(self, x: Tensor) -> Tensor:
        x = self.lift(x)
        skip = []
        for i in range(self.N_layers):
            y = x
            for j in range(self.N_res):
                y = self.res_nets[i * self.N_res + j](y)
            skip.append(y)
            x = self.encoder[i](x)

        for j in range(self.N_res_neck):
            x = self.res_nets[-j - 1](x)

        for i in range(self.N_layers):
            if i == 0:
                x = self.ED_expansion[self.N_layers](x)
            else:
                x = torch.cat((x, self.ED_expansion[self.N_layers - i](skip[-i])), dim=1)
            if self.add_inv:
                x = self.decoder_inv[i](x)
            x = self.decoder[i](x)

        x = torch.cat((x, self.ED_expansion[0](skip[0])), dim=1)
        return self.project(x)


class CNO(_CNO2d):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        size: int = 64,
        n_layers: int = 3,
        n_res_blocks: int = 4,
        n_res_blocks_neck: int = 6,
        channel_multiplier: int = 32,
        use_batch_norm: bool = True,
        conv_kernel: int = 3,
        latent_lift_proj_dim: int = 64,
        add_inv: bool = True,
    ):
        training_size = int(size)
        super().__init__(
            in_dim=int(in_channels),
            in_size=training_size,
            N_layers=int(n_layers),
            N_res=int(n_res_blocks),
            N_res_neck=int(n_res_blocks_neck),
            channel_multiplier=int(channel_multiplier),
            conv_kernel=int(conv_kernel),
            batch_norm=bool(use_batch_norm),
            out_dim=int(out_channels),
            out_size=training_size,
            latent_lift_proj_dim=int(latent_lift_proj_dim),
            add_inv=bool(add_inv),
        )
        self.training_size = training_size

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"CNO expects NCHW input, got shape={tuple(x.shape)}")
        original_size = tuple(int(v) for v in x.shape[-2:])
        if original_size != (self.training_size, self.training_size):
            x = _spectral_resize(x, (self.training_size, self.training_size))
        out = super().forward(x)
        if original_size != (self.training_size, self.training_size):
            out = _spectral_resize(out, original_size)
        return out


