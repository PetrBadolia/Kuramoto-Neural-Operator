from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
from torch import nn

Tensor = torch.Tensor
IntOrSequence = Union[int, Sequence[int]]


def _expand_int(value: IntOrSequence, length: int, *, name: str) -> Tuple[int, ...]:
    if isinstance(value, int):
        values = (int(value),) * int(length)
    else:
        values = tuple(int(item) for item in value)
        if len(values) != int(length):
            raise ValueError(f"{name} must contain {length} values, got {len(values)}")
    return values


def _oscillator_view(x: Tensor, oscillator_dim: int) -> Tensor:
    if x.ndim != 4:
        raise ValueError(f"AKOrN expects NCHW tensors, got shape={tuple(x.shape)}")
    batch, channels, height, width = x.shape
    if channels % oscillator_dim != 0:
        raise ValueError(
            f"channels={channels} must be divisible by oscillator_dim={oscillator_dim}"
        )
    return x.reshape(batch, channels // oscillator_dim, oscillator_dim, height, width)


def _flatten_oscillators(x: Tensor) -> Tensor:
    return x.flatten(1, 2)


def _normalize_oscillators(x: Tensor, oscillator_dim: int, eps: float = 1.0e-8) -> Tensor:
    grouped = _oscillator_view(x, oscillator_dim)
    grouped = grouped / torch.linalg.vector_norm(grouped, dim=2, keepdim=True).clamp_min(eps)
    return _flatten_oscillators(grouped)


class _Omega(nn.Module):
    def __init__(
        self,
        oscillator_dim: int,
        channels: int,
        init_omega: float = 1.0,
        global_omega: bool = True,
        learn_omega: bool = True,
    ):
        super().__init__()
        if oscillator_dim % 2 != 0:
            raise ValueError("AKOrN omega requires an even oscillator_dim")
        if channels % 2 != 0:
            raise ValueError("AKOrN omega requires an even channel count")

        self.global_omega = bool(global_omega)
        scale = float(init_omega) / (2.0**0.5)
        shape = (2,) if self.global_omega else (int(channels) // 2, 2)
        self.omega_parameter = nn.Parameter(
            torch.full(shape, scale),
            requires_grad=bool(learn_omega),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        pairs = x.reshape(batch, channels // 2, 2, height, width)
        if self.global_omega:
            omega = torch.linalg.vector_norm(self.omega_parameter).expand(channels // 2)
        else:
            omega = torch.linalg.vector_norm(self.omega_parameter, dim=1)
        omega = omega.to(dtype=x.dtype).reshape(1, channels // 2, 1, 1)
        rotated = torch.stack(
            (omega * pairs[:, :, 1], -omega * pairs[:, :, 0]),
            dim=2,
        )
        return rotated.reshape_as(x)


class _KLayer(nn.Module):
    """Convolutionally connected Kuramoto layer from AKOrN."""

    def __init__(
        self,
        oscillator_dim: int,
        channels: int,
        kernel_size: int,
        *,
        condition_norm: str = "group",
        use_omega: bool = True,
        init_omega: float = 1.0,
        global_omega: bool = True,
        learn_omega: bool = True,
        apply_projection: bool = True,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        oscillator_dim = int(oscillator_dim)
        channels = int(channels)
        kernel_size = int(kernel_size)
        if channels % oscillator_dim != 0:
            raise ValueError("channels must be divisible by oscillator_dim")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")

        self.oscillator_dim = oscillator_dim
        self.apply_projection = bool(apply_projection)
        self.connectivity = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            padding_mode=str(padding_mode),
        )

        norm_key = str(condition_norm).lower().replace("_", "")
        if norm_key in {"group", "groupnorm", "gn"}:
            self.condition_norm = nn.GroupNorm(channels // oscillator_dim, channels, affine=True)
        elif norm_key in {"none", "identity"}:
            self.condition_norm = nn.Identity()
        else:
            raise ValueError("condition_norm must be 'group'/'gn' or 'none'")

        self.omega = (
            _Omega(
                oscillator_dim=oscillator_dim,
                channels=channels,
                init_omega=init_omega,
                global_omega=global_omega,
                learn_omega=learn_omega,
            )
            if use_omega
            else None
        )

    def _update(self, x: Tensor, condition: Tensor) -> Tensor:
        interaction = self.connectivity(x) + condition
        grouped_x = _oscillator_view(x, self.oscillator_dim)
        grouped_interaction = _oscillator_view(interaction, self.oscillator_dim)
        similarity = grouped_x * grouped_interaction
        if self.apply_projection:
            grouped_interaction = grouped_interaction - similarity.sum(
                dim=2, keepdim=True
            ) * grouped_x
        dx = _flatten_oscillators(grouped_interaction)
        if self.omega is not None:
            dx = dx + self.omega(x)
        return dx

    def forward(self, x: Tensor, condition: Tensor, *, steps: int, gamma: Tensor) -> Tensor:
        condition = self.condition_norm(condition)
        x = _normalize_oscillators(x, self.oscillator_dim)
        for _ in range(int(steps)):
            x = _normalize_oscillators(x + gamma * self._update(x, condition), self.oscillator_dim)
        return x


class _InvariantReadout(nn.Module):
    """Norm-based invariant convolution from the official readout block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int,
        kernel_size: int,
        *,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        self.out_channels = int(out_channels)
        self.rank = int(rank)
        if self.rank < 1:
            raise ValueError("readout rank must be positive")
        self.conv = nn.Conv2d(
            int(in_channels),
            self.out_channels * self.rank,
            kernel_size=int(kernel_size),
            stride=1,
            padding=int(kernel_size) // 2,
            padding_mode=str(padding_mode),
        )
        self.bias = nn.Parameter(torch.zeros(self.out_channels))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        values = self.conv(x).reshape(
            batch, self.out_channels, self.rank, height, width
        )
        return torch.linalg.vector_norm(values, dim=2) + self.bias.view(1, -1, 1, 1)


def _normalization(kind: str, channels: int) -> nn.Module:
    key = str(kind).lower().replace("_", "")
    if key in {"batch", "batchnorm", "bn"}:
        return nn.BatchNorm2d(channels)
    if key in {"group", "groupnorm", "gn"}:
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if key in {"none", "identity"}:
        return nn.Identity()
    raise ValueError("readout_norm must be 'batch'/'bn', 'group'/'gn', or 'none'")


class _PreActivationConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        norm: str,
        padding_mode: str,
    ):
        super().__init__()
        self.block = nn.Sequential(
            _normalization(norm, in_channels),
            nn.ReLU(),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=kernel_size // 2,
                padding_mode=padding_mode,
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class _ReadoutBlock(nn.Module):
    """Official invariant readout followed by its residual convolutional head."""

    def __init__(
        self,
        channels: int,
        *,
        rank: int = 2,
        kernel_size: int = 3,
        norm: str = "batch",
        padding_mode: str = "zeros",
    ):
        super().__init__()
        self.invariant = _InvariantReadout(
            channels,
            channels,
            rank,
            kernel_size,
            padding_mode=padding_mode,
        )
        self.ff1 = _PreActivationConv(
            channels,
            channels,
            kernel_size,
            norm=norm,
            padding_mode=padding_mode,
        )
        self.ff2 = _PreActivationConv(
            channels,
            channels,
            kernel_size,
            norm=norm,
            padding_mode=padding_mode,
        )
        self.output = _PreActivationConv(
            channels,
            channels,
            kernel_size,
            norm=norm,
            padding_mode=padding_mode,
        )

    def forward(self, x: Tensor) -> Tensor:
        condition = self.invariant(x)
        condition = condition + self.ff2(self.ff1(condition))
        return self.output(condition)


class AKOrNOperator(nn.Module):
    """Resolution-preserving AKOrN architecture for dense operator learning.

    This is an architectural control, not a claim that the original AKOrN
    paper proposed a neural operator.  The default configuration fixes one
    reference architecture: n=4, width=64, L=3, T=4, kernels=(9, 7, 5).
    """

    implementation_source = "autonomousvision/akorn (dense field adapter)"

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        size: int = 64,
        oscillator_dim: int = 4,
        width: int = 64,
        n_layers: int = 3,
        steps: IntOrSequence = 4,
        kernel_sizes: IntOrSequence = (9, 7, 5),
        readout_kernel: int = 3,
        readout_rank: IntOrSequence = 2,
        readout_norm: str = "batch",
        condition_norm: str = "group",
        gamma: float = 1.0,
        use_omega: bool = True,
        init_omega: float = 1.0,
        global_omega: bool = True,
        learn_omega: bool = True,
        apply_projection: bool = True,
        padding_mode: str = "zeros",
        fixed_eval_noise: bool = True,
        eval_noise_seed: int = 0,
    ):
        super().__init__()
        del size  # Kept for compatibility with the other RPB model adapters.
        n_layers = int(n_layers)
        width = int(width)
        oscillator_dim = int(oscillator_dim)
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if width % oscillator_dim != 0:
            raise ValueError("width must be divisible by oscillator_dim")
        if int(readout_kernel) < 1 or int(readout_kernel) % 2 == 0:
            raise ValueError("readout_kernel must be a positive odd integer")

        self.oscillator_dim = oscillator_dim
        self.width = width
        self.n_layers = n_layers
        self.steps = _expand_int(steps, n_layers, name="steps")
        self.kernel_sizes = _expand_int(kernel_sizes, n_layers, name="kernel_sizes")
        readout_ranks = _expand_int(readout_rank, n_layers, name="readout_rank")
        self.fixed_eval_noise = bool(fixed_eval_noise)
        self.eval_noise_seed = int(eval_noise_seed)

        self.gamma = nn.Parameter(torch.tensor(float(gamma)), requires_grad=False)
        self.lifting = nn.Conv2d(
            int(in_channels),
            width,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            padding_mode=str(padding_mode),
        )
        self.k_layers = nn.ModuleList(
            [
                _KLayer(
                    oscillator_dim,
                    width,
                    kernel_size,
                    condition_norm=condition_norm,
                    use_omega=use_omega,
                    init_omega=init_omega,
                    global_omega=global_omega,
                    learn_omega=learn_omega,
                    apply_projection=apply_projection,
                    padding_mode=padding_mode,
                )
                for kernel_size in self.kernel_sizes
            ]
        )
        self.readouts = nn.ModuleList(
            [
                _ReadoutBlock(
                    width,
                    rank=rank,
                    kernel_size=int(readout_kernel),
                    norm=readout_norm,
                    padding_mode=padding_mode,
                )
                for rank in readout_ranks
            ]
        )
        self.projection = nn.Conv2d(width, int(out_channels), kernel_size=1)

    def _initial_state(self, condition: Tensor) -> Tensor:
        if self.training or not self.fixed_eval_noise:
            return torch.randn_like(condition)
        generator = torch.Generator(device=condition.device)
        generator.manual_seed(self.eval_noise_seed)
        return torch.randn(
            condition.shape,
            dtype=condition.dtype,
            device=condition.device,
            generator=generator,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"AKOrNOperator expects NCHW input, got {tuple(inputs.shape)}")
        condition = self.lifting(inputs)
        x = self._initial_state(condition)
        for steps, layer, readout in zip(self.steps, self.k_layers, self.readouts):
            x = layer(x, condition, steps=steps, gamma=self.gamma)
            condition = readout(x)
        return self.projection(condition)




