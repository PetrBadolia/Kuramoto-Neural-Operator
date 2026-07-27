from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.layers.embeddings import GridEmbeddingND
from neuralop.models.base_model import BaseModel

from .kno import (
    ConvND,
    LocalMessage,
    Shape,
    StimulusEncoder,
    StimulusReadout,
    Tensor,
    _logit,
    _modes,
    _same_shape,
    _shape,
    osc_flatten,
    osc_normalize,
    osc_reshape,
    random_oscillators,
    spectral_lowpass,
    spectral_resample,
    tangent_project,
)

Backend = Literal["kuramoto", "cnn", "iter_cnn"]
Geometry = Literal[
    "projected_retracted",
    "unprojected_retracted",
    "projected_unretracted",
    "euclidean",
]


def global_order(q: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    q = osc_reshape(osc_normalize(q, n_osc, osc_dim), n_osc, osc_dim)
    spatial_dims = tuple(range(3, q.ndim))
    return q.mean(dim=spatial_dims).norm(dim=2)


def _rms(x: Tensor) -> Tensor:
    x = torch.nan_to_num(x.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    return x.square().mean().sqrt()


def _q_norm_error(q: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    q = osc_reshape(q.detach(), n_osc, osc_dim)
    return (q.norm(dim=2) - 1.0).abs().mean()


def _local_alignment(q: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    q = osc_reshape(osc_normalize(q, n_osc, osc_dim), n_osc, osc_dim)
    values: List[Tensor] = []
    for dim in range(3, q.ndim):
        if q.shape[dim] <= 1:
            continue
        left = [slice(None)] * q.ndim
        right = [slice(None)] * q.ndim
        left[dim] = slice(1, None)
        right[dim] = slice(None, -1)
        values.append((q[tuple(left)] * q[tuple(right)]).sum(dim=2).abs().mean())
    return torch.stack(values).mean() if values else q.new_tensor(0.0)


def _trace_tensor(x: Tensor, to_cpu: bool, max_batch: int) -> Tensor:
    x = x.detach()[: max(1, int(max_batch))]
    return x.cpu() if to_cpu else x


def _append_trace(
    trace: Optional[List[Dict[str, Any]]],
    name: str,
    role: str,
    tensor: Tensor,
    to_cpu: bool,
    max_batch: int,
    **metadata: Any,
) -> None:
    if trace is not None:
        trace.append(
            {
                "name": name,
                "role": role,
                "tensor": _trace_tensor(tensor, to_cpu, max_batch),
                **metadata,
            }
        )


def _energy_record(
    q: Tensor,
    stimulus: Tensor,
    omega: Tensor,
    local: Tensor,
    n_osc: int,
    osc_dim: int,
    block: int,
    stage: int,
    step: int,
) -> Dict[str, float]:
    alignment = _local_alignment(q, n_osc, osc_dim)
    coupling = 1.0 - alignment
    drive = _rms(omega)
    stimulus_rms = _rms(stimulus)
    conditional = _rms(local)
    energy = coupling + 0.05 * (drive + stimulus_rms + conditional)
    return {
        "macro_layer": block,
        "micro_layer": stage,
        "inner_step": step,
        "energy": float(energy.detach().cpu()),
        "energy_coupling": float(coupling.detach().cpu()),
        "energy_conditional": float(conditional.detach().cpu()),
        "energy_stimulus": float(stimulus_rms.detach().cpu()),
        "energy_drive": float(drive.detach().cpu()),
        "order": float(global_order(q, n_osc, osc_dim).mean().detach().cpu()),
        "q_norm": float(
            osc_reshape(q.detach(), n_osc, osc_dim).norm(dim=2).mean().cpu()
        ),
        "local_align": float(alignment.detach().cpu()),
    }


class OmegaDrive(nn.Module):
    """Constant skew-symmetric frequency used by the reported Omega ablation."""

    def __init__(self, n_osc: int, osc_dim: int, init_scale: float):
        super().__init__()
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        triangle = osc_dim * (osc_dim - 1) // 2
        upper, lower = torch.triu_indices(osc_dim, osc_dim, offset=1)
        self.register_buffer("upper", upper, persistent=False)
        self.register_buffer("lower", lower, persistent=False)
        self.coefficients = nn.Parameter(init_scale * torch.randn(n_osc, triangle))

    def forward(self, q: Tensor) -> Tensor:
        matrix = self.coefficients.new_zeros(
            self.n_osc, self.osc_dim, self.osc_dim
        )
        matrix[:, self.upper, self.lower] = self.coefficients
        matrix[:, self.lower, self.upper] = -self.coefficients
        return osc_flatten(
            torch.einsum(
                "mij,bmj...->bmi...",
                matrix,
                osc_reshape(q, self.n_osc, self.osc_dim),
            )
        )


class AblationDynamics(nn.Module):
    def __init__(
        self,
        field_channels: int,
        n_osc: int,
        osc_dim: int,
        ndim: int,
        micro_steps: int,
        gamma_init: float,
        geometry: Geometry,
        use_local: bool,
        use_omega: bool,
        omega_init_scale: float,
    ):
        super().__init__()
        if geometry not in {
            "projected_retracted",
            "unprojected_retracted",
            "projected_unretracted",
            "euclidean",
        }:
            raise ValueError(f"unknown geometry: {geometry}")
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        self.micro_steps = int(micro_steps)
        self.eval_micro_steps: Optional[int] = None
        self.geometry = geometry
        self.local = (
            LocalMessage(field_channels, n_osc * osc_dim, ndim)
            if use_local
            else None
        )
        self.omega = (
            OmegaDrive(n_osc, osc_dim, omega_init_scale)
            if use_omega
            else None
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.omega_scale = (
            nn.Parameter(torch.tensor(1.0)) if use_omega else None
        )

    def effective_steps(self) -> int:
        return self.micro_steps if self.eval_micro_steps is None else self.eval_micro_steps

    def forward(
        self,
        q: Tensor,
        h: Tensor,
        stimulus: Tensor,
        trace: Optional[List[Dict[str, Any]]],
        energy: Optional[List[Dict[str, float]]],
        block_index: int,
        stage_index: int,
        trace_to_cpu: bool,
        trace_max_batch: int,
    ) -> Tensor:
        project = self.geometry in {
            "projected_retracted",
            "projected_unretracted",
        }
        retract = self.geometry in {
            "projected_retracted",
            "unprojected_retracted",
        }

        for step_index in range(self.effective_steps()):
            local = torch.zeros_like(q) if self.local is None else self.local(q, h)
            if self.omega is None:
                omega = torch.zeros_like(q)
            else:
                omega = self.omega_scale.to(q.device, q.dtype) * self.omega(q)
            rhs = local + stimulus + omega
            update = (
                tangent_project(rhs, q, self.n_osc, self.osc_dim)
                if project
                else rhs
            )
            q = q + self.gamma.to(q.device, q.dtype) * update
            if retract:
                q = osc_normalize(q, self.n_osc, self.osc_dim)

            _append_trace(
                trace,
                f"macro_{block_index}/micro_{stage_index}/step_{step_index}/q",
                "latent_q_after_dynamics_step",
                q,
                trace_to_cpu,
                trace_max_batch,
                macro_idx=block_index,
                micro_idx=stage_index,
                inner_step=step_index,
            )
            if energy is not None:
                energy.append(
                    _energy_record(
                        q,
                        stimulus,
                        omega,
                        local,
                        self.n_osc,
                        self.osc_dim,
                        block_index,
                        stage_index,
                        step_index,
                    )
                )
        return q


class KuramotoAblationBlock(nn.Module):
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
        geometry: Geometry,
        use_local: bool,
        use_omega: bool,
        omega_init_scale: float,
        use_stimulus: bool,
    ):
        super().__init__()
        self.ndim = ndim
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        self.canonical_size = canonical_size
        self.use_stimulus = use_stimulus
        self.stimulus_ema_logit = nn.Parameter(
            torch.tensor(_logit(stimulus_ema_init))
        )
        self.dynamics = nn.ModuleList(
            AblationDynamics(
                field_channels,
                n_osc,
                osc_dim,
                ndim,
                micro_steps,
                gamma_init,
                geometry,
                use_local,
                use_omega,
                omega_init_scale,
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
        trace: Optional[List[Dict[str, Any]]],
        energy: Optional[List[Dict[str, float]]],
        block_index: int,
        trace_to_cpu: bool,
        trace_max_batch: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if not self.dynamics:
            return h, q, stimulus

        h_canonical = spectral_resample(h, self.canonical_size, self.ndim)
        if not _same_shape(q, self.canonical_size):
            q = spectral_resample(q, self.canonical_size, self.ndim)
            if self.dynamics[0].geometry != "euclidean":
                q = osc_normalize(q, self.n_osc, self.osc_dim)
        if not _same_shape(stimulus, self.canonical_size):
            stimulus = spectral_resample(
                stimulus, self.canonical_size, self.ndim
            )

        alpha = torch.sigmoid(self.stimulus_ema_logit).to(
            stimulus.device, stimulus.dtype
        )
        for stage_index, (dynamics, readout) in enumerate(
            zip(self.dynamics, self.readouts)
        ):
            _append_trace(
                trace,
                f"macro_{block_index}/micro_{stage_index}/stimulus_before",
                "stimulus_before_micro_layer",
                stimulus,
                trace_to_cpu,
                trace_max_batch,
                macro_idx=block_index,
                micro_idx=stage_index,
            )
            q = dynamics(
                q,
                h_canonical,
                stimulus,
                trace,
                energy,
                block_index,
                stage_index,
                trace_to_cpu,
                trace_max_batch,
            )
            if self.use_stimulus:
                stimulus = alpha * stimulus + (1.0 - alpha) * readout(q)
            _append_trace(
                trace,
                f"macro_{block_index}/micro_{stage_index}/stimulus_after",
                "stimulus_after_micro_layer",
                stimulus,
                trace_to_cpu,
                trace_max_batch,
                macro_idx=block_index,
                micro_idx=stage_index,
            )

        target = output_shape or tuple(h.shape[-self.ndim :])
        delta = spectral_resample(self.decoder(q), target, self.ndim)
        base = h if _same_shape(h, target) else spectral_resample(h, target, self.ndim)
        return base + delta, q, stimulus


class CanonicalCNNBlock(nn.Module):
    def __init__(
        self,
        field_channels: int,
        ndim: int,
        active: bool,
        gamma_init: float,
        canonical_size: Shape,
        latent_ratio: float,
    ):
        super().__init__()
        self.ndim = ndim
        self.active = active
        self.canonical_size = canonical_size
        hidden = max(field_channels, round(latent_ratio * field_channels))
        self.net = nn.Sequential(
            ConvND(field_channels, hidden, ndim, 5),
            nn.GELU(),
            ConvND(hidden, hidden, ndim, 3),
            nn.GELU(),
            ConvND(hidden, field_channels, ndim, 3),
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(
        self,
        h: Tensor,
        q: Tensor,
        stimulus: Tensor,
        output_shape: Optional[Shape],
        trace: Optional[List[Dict[str, Any]]],
        energy: Optional[List[Dict[str, float]]],
        block_index: int,
        trace_to_cpu: bool,
        trace_max_batch: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if not self.active:
            return h, q, stimulus
        h_canonical = spectral_resample(h, self.canonical_size, self.ndim)
        delta = self.net(h_canonical)
        h_canonical = h_canonical + self.gamma.to(h.device, h.dtype) * delta
        _append_trace(
            trace,
            f"macro_{block_index}/canonical_cnn_h",
            "canonical_cnn_field",
            h_canonical,
            trace_to_cpu,
            trace_max_batch,
            macro_idx=block_index,
        )
        if energy is not None:
            value = float(_rms(delta).cpu())
            energy.append(
                {
                    "macro_layer": block_index,
                    "micro_layer": -1,
                    "inner_step": 0,
                    "energy": value,
                    "energy_coupling": value,
                    "energy_conditional": value,
                    "energy_stimulus": 0.0,
                    "energy_drive": 0.0,
                    "order": 0.0,
                    "q_norm": 0.0,
                    "local_align": 0.0,
                }
            )
        target = output_shape or tuple(h.shape[-self.ndim :])
        return spectral_resample(h_canonical, target, self.ndim), q, stimulus


class IterativeCNNMessage(nn.Module):
    def __init__(self, field_channels: int, latent_channels: int, ndim: int):
        super().__init__()
        input_channels = field_channels + 2 * latent_channels
        hidden = max(32, input_channels)
        self.net = nn.Sequential(
            ConvND(input_channels, hidden, ndim, 5),
            nn.GELU(),
            ConvND(hidden, hidden, ndim, 3),
            nn.GELU(),
            ConvND(hidden, latent_channels, ndim, 3),
        )

    def forward(self, q: Tensor, h: Tensor, stimulus: Tensor) -> Tensor:
        return self.net(torch.cat((q, h, stimulus), dim=1))


class IterativeCNNBlock(nn.Module):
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
        use_stimulus: bool,
    ):
        super().__init__()
        self.ndim = ndim
        self.n_osc = n_osc
        self.osc_dim = osc_dim
        self.micro_steps = micro_steps
        self.eval_micro_steps: Optional[int] = None
        self.canonical_size = canonical_size
        self.use_stimulus = use_stimulus
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.stimulus_ema_logit = nn.Parameter(
            torch.tensor(_logit(stimulus_ema_init))
        )
        latent_channels = n_osc * osc_dim
        self.messages = nn.ModuleList(
            IterativeCNNMessage(field_channels, latent_channels, ndim)
            for _ in range(n_stages)
        )
        self.readouts = nn.ModuleList(
            StimulusReadout(latent_channels, osc_dim, ndim)
            for _ in range(n_stages)
        )
        self.decoder = ChannelMLP(
            latent_channels,
            field_channels,
            max(field_channels, round(latent_ratio * latent_channels)),
            n_layers=2,
            n_dim=ndim,
        )

    def effective_steps(self) -> int:
        return self.micro_steps if self.eval_micro_steps is None else self.eval_micro_steps

    def forward(
        self,
        h: Tensor,
        q: Tensor,
        stimulus: Tensor,
        output_shape: Optional[Shape],
        trace: Optional[List[Dict[str, Any]]],
        energy: Optional[List[Dict[str, float]]],
        block_index: int,
        trace_to_cpu: bool,
        trace_max_batch: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if not self.messages:
            return h, q, stimulus

        h_canonical = spectral_resample(h, self.canonical_size, self.ndim)
        q = spectral_resample(q, self.canonical_size, self.ndim)
        stimulus = spectral_resample(stimulus, self.canonical_size, self.ndim)
        alpha = torch.sigmoid(self.stimulus_ema_logit).to(
            stimulus.device, stimulus.dtype
        )

        for stage_index, (message, readout) in enumerate(
            zip(self.messages, self.readouts)
        ):
            for step_index in range(self.effective_steps()):
                delta = message(q, h_canonical, stimulus)
                q = q + self.gamma.to(q.device, q.dtype) * delta
                _append_trace(
                    trace,
                    f"macro_{block_index}/micro_{stage_index}/iter_cnn_step_{step_index}/q",
                    "iterative_cnn_latent_after_step",
                    q,
                    trace_to_cpu,
                    trace_max_batch,
                    macro_idx=block_index,
                    micro_idx=stage_index,
                    inner_step=step_index,
                )
                if energy is not None:
                    value = float(_rms(delta).cpu())
                    energy.append(
                        {
                            "macro_layer": block_index,
                            "micro_layer": stage_index,
                            "inner_step": step_index,
                            "energy": value,
                            "energy_coupling": value,
                            "energy_conditional": value,
                            "energy_stimulus": float(_rms(stimulus).cpu()),
                            "energy_drive": 0.0,
                            "order": float(
                                global_order(q, self.n_osc, self.osc_dim)
                                .mean()
                                .detach()
                                .cpu()
                            ),
                            "q_norm": float(
                                osc_reshape(q, self.n_osc, self.osc_dim)
                                .norm(dim=2)
                                .mean()
                                .detach()
                                .cpu()
                            ),
                            "local_align": float(
                                _local_alignment(q, self.n_osc, self.osc_dim)
                                .detach()
                                .cpu()
                            ),
                        }
                    )
            if self.use_stimulus:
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
        backend: Backend = "kuramoto",
        geometry: Geometry = "projected_retracted",
        use_local: bool = True,
        use_stimulus: bool = True,
        use_omega: bool = False,
        omega_init_scale: float = 0.02,
    ):
        super().__init__()
        if backend not in {"kuramoto", "cnn", "iter_cnn"}:
            raise ValueError(f"unknown backend: {backend}")
        if backend != "kuramoto" and use_omega:
            raise ValueError("Omega is defined only for backend='kuramoto'")

        self.modes = _modes(modes)
        self.ndim = len(self.modes)
        self.n_layers = int(n_layers)
        self.n_osc = int(n_osc)
        self.osc_dim = int(osc_dim)
        self.n_oscillators = self.n_osc
        self.oscillator_dim = self.osc_dim
        self.latent_channels = self.n_osc * self.osc_dim
        self.canonical_size = _shape(canonical_size)
        self.layer_steps = _shape(layer_steps)
        self.backend = backend
        self.geometry = geometry
        self.use_local = use_local
        self.use_stimulus = use_stimulus
        self.use_omega = use_omega
        self.last_trace: Optional[List[Dict[str, Any]]] = None
        self.last_energy_trace: Optional[List[Dict[str, float]]] = None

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
        self.stimulus_encoder = (
            StimulusEncoder(width, self.latent_channels, self.ndim, stimulus_ratio)
            if use_stimulus
            else None
        )

        blocks: List[nn.Module] = []
        for index in range(self.n_layers):
            n_stages = self.layer_steps[index]
            if backend == "kuramoto":
                block = KuramotoAblationBlock(
                    width,
                    self.n_osc,
                    self.osc_dim,
                    self.ndim,
                    n_stages,
                    micro_steps,
                    gamma_init,
                    self.canonical_size,
                    latent_ratio,
                    stimulus_ema_init,
                    geometry,
                    use_local,
                    use_omega,
                    omega_init_scale,
                    use_stimulus,
                )
            elif backend == "cnn":
                block = CanonicalCNNBlock(
                    width,
                    self.ndim,
                    bool(n_stages),
                    gamma_init,
                    self.canonical_size,
                    latent_ratio,
                )
            else:
                block = IterativeCNNBlock(
                    width,
                    self.n_osc,
                    self.osc_dim,
                    self.ndim,
                    n_stages,
                    micro_steps,
                    gamma_init,
                    self.canonical_size,
                    latent_ratio,
                    stimulus_ema_init,
                    use_stimulus,
                )
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)

    def _dynamics(self) -> List[Union[AblationDynamics, IterativeCNNBlock]]:
        dynamics: List[Union[AblationDynamics, IterativeCNNBlock]] = []
        for block in self.blocks:
            if isinstance(block, KuramotoAblationBlock):
                dynamics.extend(block.dynamics)
            elif isinstance(block, IterativeCNNBlock):
                dynamics.append(block)
        return dynamics

    def eval_micro_step_schedule(self) -> Tuple[Tuple[int, ...], ...]:
        schedule: List[Tuple[int, ...]] = []
        for block in self.blocks:
            if isinstance(block, KuramotoAblationBlock):
                schedule.append(
                    tuple(dynamics.effective_steps() for dynamics in block.dynamics)
                )
            elif isinstance(block, IterativeCNNBlock):
                schedule.append(
                    tuple(block.effective_steps() for _ in block.messages)
                )
            else:
                schedule.append(())
        return tuple(schedule)

    def set_eval_micro_step_schedule(
        self, schedule: Optional[Sequence[Sequence[Optional[int]]]]
    ) -> None:
        if self.backend == "cnn":
            raise TypeError("the pure CNN ablation has no micro-step schedule")
        if schedule is None:
            for dynamics in self._dynamics():
                dynamics.eval_micro_steps = None
            return
        if len(schedule) != len(self.blocks):
            raise ValueError("schedule must contain one entry per block")

        for block_index, (block, values) in enumerate(zip(self.blocks, schedule)):
            values = list(values)
            if isinstance(block, KuramotoAblationBlock):
                if len(values) != len(block.dynamics):
                    raise ValueError(
                        f"block {block_index} expects {len(block.dynamics)} values"
                    )
                for dynamics, value in zip(block.dynamics, values):
                    dynamics.eval_micro_steps = None if value is None else int(value)
                    if dynamics.eval_micro_steps is not None and dynamics.eval_micro_steps < 1:
                        raise ValueError("micro-step counts must be positive")
            elif isinstance(block, IterativeCNNBlock):
                if len(values) != len(block.messages):
                    raise ValueError(
                        f"block {block_index} expects {len(block.messages)} values"
                    )
                non_null = {int(value) for value in values if value is not None}
                if len(non_null) > 1:
                    raise ValueError(
                        "iter_cnn uses one shared micro-step count per block"
                    )
                block.eval_micro_steps = next(iter(non_null), None)
                if block.eval_micro_steps is not None and block.eval_micro_steps < 1:
                    raise ValueError("micro-step counts must be positive")

    def last_stage_intervention_schedule(
        self, block_index: int, delta: int
    ) -> Tuple[Tuple[int, ...], ...]:
        schedule = [list(block) for block in self.eval_micro_step_schedule()]
        if not 0 <= block_index < len(schedule):
            raise IndexError("block_index is outside the model")
        if not schedule[block_index]:
            raise ValueError("the selected block has no iterative stage")
        schedule[block_index][-1] += int(delta)
        if schedule[block_index][-1] < 1:
            raise ValueError("the intervention produces fewer than one step")
        return tuple(tuple(block) for block in schedule)

    def _forward(
        self,
        x: Tensor,
        output_shape: Optional[Sequence[int]],
        collect_trace: bool,
        collect_energy: bool,
        trace_to_cpu: bool,
        trace_max_batch: int,
    ) -> Tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Optional[List[Dict[str, Any]]],
        Optional[List[Dict[str, float]]],
    ]:
        target = None if output_shape is None else _shape(output_shape)
        trace: Optional[List[Dict[str, Any]]] = [] if collect_trace else None
        energy: Optional[List[Dict[str, float]]] = [] if collect_energy else None

        h = self.lift(self.grid(x))
        _append_trace(
            trace,
            "initial/h_lift",
            "initial_h_lift",
            h,
            trace_to_cpu,
            trace_max_batch,
        )
        seed = spectral_resample(
            spectral_lowpass(h, self.modes, self.ndim),
            self.canonical_size,
            self.ndim,
        )
        q = random_oscillators(seed, self.n_osc, self.osc_dim)
        stimulus = (
            self.stimulus_encoder(seed)
            if self.stimulus_encoder is not None
            else seed.new_zeros(
                seed.shape[0], self.latent_channels, *seed.shape[2:]
            )
        )
        _append_trace(
            trace,
            "initial/q",
            "initial_latent_q",
            q,
            trace_to_cpu,
            trace_max_batch,
        )
        _append_trace(
            trace,
            "initial/stimulus",
            "initial_stimulus",
            stimulus,
            trace_to_cpu,
            trace_max_batch,
        )

        for index, block in enumerate(self.blocks):
            _append_trace(
                trace,
                f"macro_{index}/input_h",
                "macro_input_h",
                h,
                trace_to_cpu,
                trace_max_batch,
                macro_idx=index,
            )
            h, q, stimulus = block(
                h,
                q,
                stimulus,
                target if index == self.n_layers - 1 else None,
                trace,
                energy,
                index,
                trace_to_cpu,
                trace_max_batch,
            )
            _append_trace(
                trace,
                f"macro_{index}/output_h",
                "macro_output_h",
                h,
                trace_to_cpu,
                trace_max_batch,
                macro_idx=index,
            )

        prediction = self.project(h)
        _append_trace(
            trace,
            "output/y",
            "model_output_y",
            prediction,
            trace_to_cpu,
            trace_max_batch,
        )
        return prediction, h, q, stimulus, trace, energy

    def forward(
        self,
        x: Tensor,
        output_shape: Optional[Sequence[int]] = None,
        *,
        return_state: bool = False,
        return_aux: bool = False,
        return_trace: bool = False,
        return_energy: bool = False,
        trace_to_cpu: bool = True,
        trace_max_batch: int = 1,
    ) -> Union[Tensor, Dict[str, Any]]:
        prediction, h, q, stimulus, trace, energy = self._forward(
            x,
            output_shape,
            collect_trace=return_trace,
            collect_energy=return_energy,
            trace_to_cpu=trace_to_cpu,
            trace_max_batch=trace_max_batch,
        )
        self.last_trace = trace
        self.last_energy_trace = energy

        if not (return_state or return_aux or return_trace or return_energy):
            return prediction

        result: Dict[str, Any] = {"pred": prediction}
        if return_state or return_aux:
            result.update(state=q, stimulus=stimulus, field=h)
        if return_aux:
            order = global_order(q, self.n_osc, self.osc_dim)
            result["aux"] = {
                "order_mean": order.mean().detach(),
                "order_std": order.std(unbiased=False).detach(),
                "order_min": order.min().detach(),
                "order_max": order.max().detach(),
                "q_norm_error": _q_norm_error(q, self.n_osc, self.osc_dim).detach(),
                "stim_rms": _rms(stimulus),
                "field_rms": _rms(h),
            }
        if return_trace:
            result["trace"] = trace or []
        if return_energy:
            result["energy_trace"] = energy or []
        return result

    @torch.no_grad()
    def synchrony(self, q: Tensor) -> Tensor:
        return global_order(q, self.n_osc, self.osc_dim)

    def forward_with_trace(
        self,
        x: Tensor,
        output_shape: Optional[Sequence[int]] = None,
        *,
        trace_to_cpu: bool = True,
        trace_max_batch: int = 1,
    ) -> Dict[str, Any]:
        result = self.forward(
            x,
            output_shape,
            return_state=True,
            return_aux=True,
            return_trace=True,
            trace_to_cpu=trace_to_cpu,
            trace_max_batch=trace_max_batch,
        )
        assert isinstance(result, dict)
        return result

    def forward_with_energy(
        self, x: Tensor, output_shape: Optional[Sequence[int]] = None
    ) -> Dict[str, Any]:
        result = self.forward(
            x,
            output_shape,
            return_state=True,
            return_aux=True,
            return_energy=True,
        )
        assert isinstance(result, dict)
        return result
