from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.layers.embeddings import GridEmbeddingND
from neuralop.models.base_model import BaseModel

Tensor = torch.Tensor
Shape = Tuple[int, ...]


def _shape(values: Sequence[int]) -> Shape:
    return tuple(int(value) for value in values)


def _modes(values: Union[int, Sequence[int]]) -> Shape:
    if isinstance(values, int):
        return (int(values), int(values))
    return _shape(values)


def _same_shape(x: Tensor, size: Shape) -> bool:
    return tuple(x.shape[-len(size) :]) == size


def _logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


def spectral_resample(x: Tensor, size: Shape, ndim: int) -> Tensor:
    size = _shape(size)
    if _same_shape(x, size):
        return x

    dims = tuple(range(x.ndim - ndim, x.ndim))
    old_size = tuple(int(x.shape[dim]) for dim in dims)
    spectrum = torch.fft.fftshift(
        torch.fft.fftn(x, dim=dims, norm="forward"), dim=dims
    )

    out_shape = list(spectrum.shape)
    for dim, target in zip(dims, size):
        out_shape[dim] = target
    resized = spectrum.new_zeros(out_shape)

    source_slices = [slice(None)] * spectrum.ndim
    target_slices = [slice(None)] * resized.ndim
    for dim, old, new in zip(dims, old_size, size):
        width = min(old, new)
        source_slices[dim] = slice((old - width) // 2, (old - width) // 2 + width)
        target_slices[dim] = slice((new - width) // 2, (new - width) // 2 + width)
    resized[tuple(target_slices)] = spectrum[tuple(source_slices)]

    resized = torch.fft.ifftshift(resized, dim=dims)
    y = torch.fft.ifftn(resized, s=size, dim=dims, norm="forward")
    return (y.real if not torch.is_complex(x) else y).to(x.dtype)


def spectral_lowpass(x: Tensor, modes: Shape, ndim: int) -> Tensor:
    dims = tuple(range(x.ndim - ndim, x.ndim))
    spatial = tuple(int(x.shape[dim]) for dim in dims)
    spectrum = torch.fft.fftshift(
        torch.fft.fftn(x, dim=dims, norm="forward"), dim=dims
    )
    filtered = torch.zeros_like(spectrum)

    slices = [slice(None)] * spectrum.ndim
    for dim, size, n_mode in zip(dims, spatial, modes):
        width = min(size, max(1, 2 * int(n_mode)))
        slices[dim] = slice((size - width) // 2, (size - width) // 2 + width)
    filtered[tuple(slices)] = spectrum[tuple(slices)]

    filtered = torch.fft.ifftshift(filtered, dim=dims)
    y = torch.fft.ifftn(filtered, s=spatial, dim=dims, norm="forward")
    return (y.real if not torch.is_complex(x) else y).to(x.dtype)


def osc_reshape(x: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    batch, _, *spatial = x.shape
    return x.reshape(batch, n_osc, osc_dim, *spatial)


def osc_flatten(x: Tensor) -> Tensor:
    batch, n_osc, osc_dim, *spatial = x.shape
    return x.reshape(batch, n_osc * osc_dim, *spatial)


def osc_normalize(x: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    q = osc_reshape(x, n_osc, osc_dim)
    return osc_flatten(q / q.norm(dim=2, keepdim=True).clamp_min(1e-8))


def tangent_project(v: Tensor, q: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    v = osc_reshape(v, n_osc, osc_dim)
    q = osc_reshape(q, n_osc, osc_dim)
    return osc_flatten(v - (v * q).sum(dim=2, keepdim=True) * q)


def random_oscillators(ref: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    q = torch.randn(
        ref.shape[0],
        n_osc * osc_dim,
        *ref.shape[2:],
        device=ref.device,
        dtype=ref.dtype,
    )
    return osc_normalize(q, n_osc, osc_dim)


class ConvND(nn.Module):
    _CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}

    def __init__(self, in_channels: int, out_channels: int, ndim: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.conv = self._CONV[ndim](
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            padding_mode="circular" if padding else "zeros",
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class PointwiseConvND(nn.Module):
    _CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}

    def __init__(self, in_channels: int, out_channels: int, ndim: int):
        super().__init__()
        self.conv = self._CONV[ndim](in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class LocalMessage(nn.Module):
    def __init__(self, field_channels: int, latent_channels: int, ndim: int):
        super().__init__()
        base_channels = field_channels + latent_channels
        self.features = nn.Sequential(
            ConvND(base_channels, 32, ndim, 5),
            nn.GELU(),
            ConvND(32, 32, ndim, 3),
            nn.GELU(),
        )
        self.readout = ChannelMLP(
            base_channels + 32,
            latent_channels,
            base_channels + 32,
            n_layers=2,
            n_dim=ndim,
        )

    def forward(self, q: Tensor, h: Tensor) -> Tensor:
        x = torch.cat((q, h), dim=1)
        return self.readout(torch.cat((x, self.features(x)), dim=1))


class StimulusEncoder(nn.Module):
    def __init__(
        self,
        field_channels: int,
        latent_channels: int,
        ndim: int,
        ratio: float,
    ):
        super().__init__()
        hidden = max(field_channels, latent_channels, round(ratio * field_channels))
        self.net = nn.Sequential(
            ConvND(field_channels, hidden, ndim, 3),
            nn.GELU(),
            ConvND(hidden, hidden, ndim, 3),
            nn.GELU(),
            ConvND(hidden, latent_channels, ndim, 3),
        )

    def forward(self, h: Tensor) -> Tensor:
        return self.net(h)


class StimulusReadout(nn.Module):
    def __init__(self, latent_channels: int, osc_dim: int, ndim: int):
        super().__init__()
        self.latent_channels = latent_channels
        self.osc_dim = osc_dim
        self.inverse = PointwiseConvND(
            latent_channels, latent_channels * osc_dim, ndim
        )
        self.bias = nn.Parameter(
            torch.zeros(1, latent_channels, *([1] * ndim))
        )
        self.post = nn.Sequential(
            ConvND(latent_channels, latent_channels, ndim, 3),
            nn.GELU(),
            PointwiseConvND(latent_channels, latent_channels, ndim),
        )

    def forward(self, q: Tensor) -> Tensor:
        x = self.inverse(q)
        batch, _, *spatial = x.shape
        x = x.reshape(
            batch, self.latent_channels, self.osc_dim, *spatial
        ).norm(dim=2)
        return self.post(x + self.bias)


class OscillatorDynamics(nn.Module):
    def __init__(
        self,
        field_channels: int,
        n_osc: int,
        osc_dim: int,
        ndim: int,
        micro_steps: int,
        gamma_init: float,
    ):
        super().__init__()
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        self.micro_steps = micro_steps
        self.local = LocalMessage(field_channels, n_osc * osc_dim, ndim)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, q: Tensor, h: Tensor, stimulus: Tensor) -> Tensor:
        for _ in range(self.micro_steps):
            rhs = self.local(q, h) + stimulus
            update = tangent_project(rhs, q, self.n_osc, self.osc_dim)
            q = osc_normalize(
                q + self.gamma.to(q.device, q.dtype) * update,
                self.n_osc,
                self.osc_dim,
            )
        return q


class KuramotoBlock(nn.Module):
    def __init__(
        self,
        field_channels: int,
        n_osc: int,
        osc_dim: int,
        ndim: int,
        n_stages: int,
        micro_steps: int,
        gamma_init: float,
        canonical_size: Shape,
        latent_ratio: float,
        stimulus_ema_init: float,
    ):
        super().__init__()
        self.ndim = ndim
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        self.canonical_size = canonical_size
        self.stimulus_ema_logit = nn.Parameter(
            torch.tensor(_logit(stimulus_ema_init))
        )
        self.dynamics = nn.ModuleList(
            OscillatorDynamics(
                field_channels,
                n_osc,
                osc_dim,
                ndim,
                micro_steps,
                gamma_init,
            )
            for _ in range(n_stages)
        )
        self.readouts = nn.ModuleList(
            StimulusReadout(n_osc * osc_dim, osc_dim, ndim)
            for _ in range(n_stages)
        )
        self.decoder = ChannelMLP(
            n_osc * osc_dim,
            field_channels,
            max(field_channels, round(latent_ratio * n_osc * osc_dim)),
            n_layers=2,
            n_dim=ndim,
        )

    def forward(
        self,
        h: Tensor,
        q: Tensor,
        stimulus: Tensor,
        output_shape: Optional[Shape],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if not self.dynamics:
            return h, q, stimulus

        h_canonical = spectral_resample(h, self.canonical_size, self.ndim)
        if not _same_shape(q, self.canonical_size):
            q = osc_normalize(
                spectral_resample(q, self.canonical_size, self.ndim),
                self.n_osc,
                self.osc_dim,
            )
        if not _same_shape(stimulus, self.canonical_size):
            stimulus = spectral_resample(
                stimulus, self.canonical_size, self.ndim
            )

        alpha = torch.sigmoid(self.stimulus_ema_logit).to(
            stimulus.device, stimulus.dtype
        )
        for dynamics, readout in zip(self.dynamics, self.readouts):
            q = dynamics(q, h_canonical, stimulus)
            stimulus = alpha * stimulus + (1.0 - alpha) * readout(q)

        target = output_shape or tuple(h.shape[-self.ndim :])
        delta = spectral_resample(self.decoder(q), target, self.ndim)
        base = h if _same_shape(h, target) else spectral_resample(h, target, self.ndim)
        return base + delta, q, stimulus


class KNO(BaseModel):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        modes: Union[int, Sequence[int]] = 16,
        width: int = 64,
        n_layers: int = 4,
        n_osc: int = 48,
        osc_dim: int = 4,
        layer_steps: Sequence[int] = (2, 2, 2, 2),
        micro_steps: int = 4,
        gamma_init: float = 0.05,
        canonical_size: Sequence[int] = (32, 32),
        bounds: Optional[Sequence[Tuple[float, float]]] = None,
        lift_ratio: float = 2.0,
        projection_ratio: float = 2.0,
        stimulus_ratio: float = 1.5,
        latent_ratio: float = 1.5,
        stimulus_ema_init: float = 0.5,
    ):
        super().__init__()
        self.modes = _modes(modes)
        self.ndim = len(self.modes)
        self.n_layers = int(n_layers)
        self.n_osc = int(n_osc)
        self.osc_dim = int(osc_dim)
        self.latent_channels = self.n_osc * self.osc_dim
        self.canonical_size = _shape(canonical_size)
        self.layer_steps = _shape(layer_steps)

        if len(self.layer_steps) != self.n_layers:
            raise ValueError("layer_steps must contain one value per KNO block")
        if len(self.canonical_size) != self.ndim:
            raise ValueError("canonical_size and modes must have the same rank")
        if not 0.0 < stimulus_ema_init < 1.0:
            raise ValueError("stimulus_ema_init must lie strictly between 0 and 1")

        grid_bounds = bounds or ((0.0, 1.0),) * self.ndim
        self.grid = GridEmbeddingND(
            in_channels=in_channels,
            dim=self.ndim,
            grid_boundaries=[list(bound) for bound in grid_bounds],
        )
        self.lift = ChannelMLP(
            in_channels + self.ndim,
            width,
            max(1, round(lift_ratio * width)),
            n_layers=2,
            n_dim=self.ndim,
        )
        self.project = ChannelMLP(
            width,
            out_channels,
            max(1, round(projection_ratio * width)),
            n_layers=2,
            n_dim=self.ndim,
        )
        self.stimulus_encoder = StimulusEncoder(
            width, self.latent_channels, self.ndim, stimulus_ratio
        )
        self.blocks = nn.ModuleList(
            KuramotoBlock(
                field_channels=width,
                n_osc=self.n_osc,
                osc_dim=self.osc_dim,
                ndim=self.ndim,
                n_stages=self.layer_steps[index],
                micro_steps=micro_steps,
                gamma_init=gamma_init,
                canonical_size=self.canonical_size,
                latent_ratio=latent_ratio,
                stimulus_ema_init=stimulus_ema_init,
            )
            for index in range(self.n_layers)
        )

    def forward(
        self, x: Tensor, output_shape: Optional[Sequence[int]] = None
    ) -> Tensor:
        target = None if output_shape is None else _shape(output_shape)
        h = self.lift(self.grid(x))
        seed = spectral_resample(
            spectral_lowpass(h, self.modes, self.ndim),
            self.canonical_size,
            self.ndim,
        )
        q = random_oscillators(seed, self.n_osc, self.osc_dim)
        stimulus = self.stimulus_encoder(seed)

        for index, block in enumerate(self.blocks):
            h, q, stimulus = block(
                h,
                q,
                stimulus,
                target if index == self.n_layers - 1 else None,
            )
        return self.project(h)
