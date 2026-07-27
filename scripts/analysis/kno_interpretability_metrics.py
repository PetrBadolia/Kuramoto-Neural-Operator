from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
BoundaryMode = Literal["periodic", "nonperiodic"]


def reshape_oscillators(q: Tensor, n_osc: int, osc_dim: int) -> Tensor:
    if q.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(q.shape)}")
    expected = int(n_osc) * int(osc_dim)
    if q.shape[1] != expected:
        raise ValueError(f"Expected {expected} oscillator channels, got {q.shape[1]}")
    field = q.float().reshape(q.shape[0], n_osc, osc_dim, *q.shape[-2:])
    return field / field.norm(dim=2, keepdim=True).clamp_min(1e-12)


def local_incoherence(
    q: Tensor,
    n_osc: int,
    osc_dim: int,
    *,
    boundary_mode: BoundaryMode,
) -> Tensor:
    field = reshape_oscillators(q, n_osc, osc_dim)
    if boundary_mode == "periodic":
        neighbours = [
            torch.roll(field, 1, -2),
            torch.roll(field, -1, -2),
            torch.roll(field, 1, -1),
            torch.roll(field, -1, -1),
        ]
        alignment = torch.stack(
            [(field * neighbour).sum(dim=2) for neighbour in neighbours], dim=0
        ).mean(dim=0)
        return 1.0 - alignment.mean(dim=1)

    alignment_sum = field.new_zeros((field.shape[0], field.shape[1], *field.shape[-2:]))
    count = field.new_zeros((1, 1, *field.shape[-2:]))
    for source, target in (
        ((slice(None), slice(None), slice(None), slice(None, -1), slice(None)),
         (slice(None), slice(None), slice(None), slice(1, None), slice(None))),
        ((slice(None), slice(None), slice(None), slice(1, None), slice(None)),
         (slice(None), slice(None), slice(None), slice(None, -1), slice(None))),
        ((slice(None), slice(None), slice(None), slice(None), slice(None, -1)),
         (slice(None), slice(None), slice(None), slice(None), slice(1, None))),
        ((slice(None), slice(None), slice(None), slice(None), slice(1, None)),
         (slice(None), slice(None), slice(None), slice(None), slice(None, -1))),
    ):
        neighbour = torch.zeros_like(field)
        valid = field.new_zeros((1, 1, *field.shape[-2:]))
        neighbour[target] = field[source]
        valid[target] = 1.0
        alignment_sum += (field * neighbour).sum(dim=2) * valid
        count += valid
    return 1.0 - (alignment_sum / count.clamp_min(1.0)).mean(dim=1)


def _finite_differences(field: Tensor, boundary_mode: BoundaryMode) -> tuple[Tensor, Tensor]:
    value = field.float()
    if boundary_mode == "periodic":
        dy = 0.5 * (torch.roll(value, -1, -2) - torch.roll(value, 1, -2))
        dx = 0.5 * (torch.roll(value, -1, -1) - torch.roll(value, 1, -1))
        return dy, dx
    dx = torch.zeros_like(value)
    dy = torch.zeros_like(value)
    if value.shape[-1] > 1:
        dx[..., 1:-1] = 0.5 * (value[..., 2:] - value[..., :-2])
        dx[..., 0] = value[..., 1] - value[..., 0]
        dx[..., -1] = value[..., -1] - value[..., -2]
    if value.shape[-2] > 1:
        dy[..., 1:-1, :] = 0.5 * (value[..., 2:, :] - value[..., :-2, :])
        dy[..., 0, :] = value[..., 1, :] - value[..., 0, :]
        dy[..., -1, :] = value[..., -1, :] - value[..., -2, :]
    return dy, dx


def resize_mean(field: Tensor, size: Sequence[int]) -> Tensor:
    if field.ndim == 3:
        field = field[:, None]
    if field.ndim != 4:
        raise ValueError(f"Expected [B,H,W] or [B,C,H,W], got {tuple(field.shape)}")
    return F.adaptive_avg_pool2d(field.float(), tuple(int(v) for v in size)).mean(dim=1)


def target_gradient(target: Tensor, size: Sequence[int], boundary_mode: BoundaryMode) -> Tensor:
    dy, dx = _finite_differences(target, boundary_mode)
    magnitude = torch.sqrt(dx.square() + dy.square() + 1e-20).mean(dim=1)
    return resize_mean(magnitude, size)


def absolute_error(prediction: Tensor, target: Tensor, size: Sequence[int]) -> Tensor:
    return resize_mean((prediction.float() - target.float()).abs().mean(dim=1), size)


def extract_q_trace(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    roles = {"initial_latent_q", "latent_q_after_dynamics_step"}
    for record in trace:
        role = str(record.get("role", ""))
        if role not in roles:
            continue
        tensor = record.get("tensor")
        if not torch.is_tensor(tensor):
            raise TypeError(f"Trace record {record.get('name')} has no tensor")
        states.append(
            {
                "name": str(record.get("name", role)),
                "role": role,
                "q": tensor,
                "macro_layer": int(record.get("macro_idx", -1)),
                "micro_layer": int(record.get("micro_idx", -1)),
                "inner_step": int(record.get("inner_step", -1)),
            }
        )
    if not states or states[0]["role"] != "initial_latent_q":
        raise RuntimeError("KNO trace is missing initial_latent_q")
    if len(states) < 2:
        raise RuntimeError("KNO trace contains no dynamics updates")
    return states
