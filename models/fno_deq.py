from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


@dataclass(frozen=True)
class _FixedPointInfo:
    iterations: int
    residual: float
    converged: bool
    method: str


class _SpectralConv2d(nn.Module):
    """Minimal two-sided Fourier layer for real NCHW fields."""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        if self.modes < 1:
            raise ValueError("modes must be positive")

        scale = 1.0 / max(1.0, float(self.in_channels * self.out_channels) ** 0.5)
        shape = (self.in_channels, self.out_channels, self.modes, self.modes)
        self.weight_pos_real = nn.Parameter(scale * torch.randn(*shape))
        self.weight_pos_imag = nn.Parameter(scale * torch.randn(*shape))
        self.weight_neg_real = nn.Parameter(scale * torch.randn(*shape))
        self.weight_neg_imag = nn.Parameter(scale * torch.randn(*shape))

    @staticmethod
    def _contract(x: Tensor, weight: Tensor) -> Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, weight)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"_SpectralConv2d expects NCHW input, got shape={tuple(x.shape)}")
        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        width_ft = x_ft.shape[-1]
        modes_h = min(self.modes, max(1, height // 2))
        modes_w = min(self.modes, width_ft)
        out_ft = x_ft.new_zeros((batch, self.out_channels, height, width_ft))
        weight_pos = torch.complex(self.weight_pos_real, self.weight_pos_imag)
        weight_neg = torch.complex(self.weight_neg_real, self.weight_neg_imag)
        out_ft[:, :, :modes_h, :modes_w] = self._contract(
            x_ft[:, :, :modes_h, :modes_w],
            weight_pos[:, :, :modes_h, :modes_w],
        )
        out_ft[:, :, -modes_h:, :modes_w] = self._contract(
            x_ft[:, :, -modes_h:, :modes_w],
            weight_neg[:, :, :modes_h, :modes_w],
        )
        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


def _relative_residual(fx: Tensor, x: Tensor, eps: float = 1.0e-8) -> Tensor:
    num = (fx - x).flatten(1).norm(dim=1)
    den = fx.flatten(1).norm(dim=1).clamp_min(eps)
    return num / den


def _fixed_point_iteration(
    func: Callable[[Tensor], Tensor],
    x0: Tensor,
    *,
    max_iter: int,
    tol: float,
    damping: float,
) -> Tuple[Tensor, _FixedPointInfo]:
    x = x0
    residual = float("inf")
    iterations = 0
    for iterations in range(1, max(1, int(max_iter)) + 1):
        fx = func(x)
        x_next = float(damping) * fx + (1.0 - float(damping)) * x
        residual = float(_relative_residual(fx, x).max().detach().cpu())
        x = x_next
        if residual <= float(tol):
            break
    return x, _FixedPointInfo(
        iterations=iterations,
        residual=residual,
        converged=residual <= float(tol),
        method="fixed_point",
    )


def _anderson(
    func: Callable[[Tensor], Tensor],
    x0: Tensor,
    *,
    max_iter: int,
    tol: float,
    history: int,
    regularization: float,
    beta: float,
) -> Tuple[Tensor, _FixedPointInfo]:
    """Batched type-I Anderson acceleration with a small dense history solve."""

    max_iter = max(1, int(max_iter))
    history = max(2, min(int(history), max_iter))
    batch = int(x0.shape[0])
    original_shape = x0.shape

    def flatten(x: Tensor) -> Tensor:
        return x.reshape(batch, -1)

    def unflatten(x: Tensor) -> Tensor:
        return x.reshape(original_shape)

    x_hist = x0.new_zeros((batch, history, x0[0].numel()))
    f_hist = x0.new_zeros((batch, history, x0[0].numel()))
    x_hist[:, 0] = flatten(x0)
    f_hist[:, 0] = flatten(func(x0))
    residual = float(_relative_residual(unflatten(f_hist[:, 0]), x0).max().detach().cpu())
    if max_iter == 1 or residual <= float(tol):
        out = unflatten(f_hist[:, 0])
        return out, _FixedPointInfo(1, residual, residual <= float(tol), "anderson")

    x_hist[:, 1 % history] = f_hist[:, 0]
    f_hist[:, 1 % history] = flatten(func(unflatten(x_hist[:, 1 % history])))
    residual = float(
        _relative_residual(unflatten(f_hist[:, 1 % history]), unflatten(x_hist[:, 1 % history]))
        .max()
        .detach()
        .cpu()
    )
    if max_iter == 2 or residual <= float(tol):
        out = unflatten(f_hist[:, 1 % history])
        return out, _FixedPointInfo(2, residual, residual <= float(tol), "anderson")

    iterations = 2
    for k in range(2, max_iter):
        n = min(k, history)
        indices = [(k - n + j) % history for j in range(n)]
        x_n = x_hist[:, indices]
        f_n = f_hist[:, indices]
        g_n = f_n - x_n

        gram = torch.bmm(g_n, g_n.transpose(1, 2))
        eye = torch.eye(n, dtype=gram.dtype, device=gram.device).unsqueeze(0)
        gram = gram + float(regularization) * eye
        ones = torch.ones((batch, n, 1), dtype=gram.dtype, device=gram.device)
        try:
            coeff = torch.linalg.solve(gram, ones)
        except RuntimeError:
            coeff = torch.bmm(torch.linalg.pinv(gram), ones)
        coeff = coeff / coeff.sum(dim=1, keepdim=True).clamp_min(1.0e-12)

        mixed_f = torch.bmm(coeff.transpose(1, 2), f_n).squeeze(1)
        mixed_x = torch.bmm(coeff.transpose(1, 2), x_n).squeeze(1)
        next_x = float(beta) * mixed_f + (1.0 - float(beta)) * mixed_x
        slot = k % history
        x_hist[:, slot] = next_x
        f_hist[:, slot] = flatten(func(unflatten(next_x)))
        iterations = k + 1
        residual = float(
            _relative_residual(unflatten(f_hist[:, slot]), unflatten(x_hist[:, slot]))
            .max()
            .detach()
            .cpu()
        )
        if residual <= float(tol):
            break

    slot = (iterations - 1) % history
    out = unflatten(f_hist[:, slot])
    return out, _FixedPointInfo(
        iterations=iterations,
        residual=residual,
        converged=residual <= float(tol),
        method="anderson",
    )


class _EquilibriumFNOBlock(nn.Module):
    def __init__(self, width: int, modes: int, depth: int, damping: float):
        super().__init__()
        self.damping = float(damping)
        self.spectral = nn.ModuleList([_SpectralConv2d(width, width, modes) for _ in range(depth)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.inject = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])

    def forward(self, z: Tensor, source: Tensor) -> Tensor:
        h = z
        for spectral, local, inject in zip(self.spectral, self.local, self.inject):
            h = F.gelu(spectral(h) + local(h) + inject(source))
        return (1.0 - self.damping) * z + self.damping * h


class FNODEQ(nn.Module):
    """FNO equilibrium baseline with paper-style phantom gradients.

    The public API is NCHW -> NCHW and is independent of the training runner.
    ``set_train_step`` enables a short differentiable unrolled warm start when
    called by :class:`StandaloneTrainer`; evaluation always uses the fixed-point
    solver.  After the warm start, training solves the forward equilibrium
    without building a graph and differentiates through only a few damped
    applications of the equilibrium map.  The former exact implicit-gradient
    path remains available as an explicit diagnostic mode.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        modes: int = 12,
        width: int = 32,
        block_depth: int = 3,
        padding: int = 8,
        size: int = 64,
        include_grid: bool = True,
        equilibrium_damping: float = 1.0,
        solver: str = "anderson",
        forward_max_iter: int = 32,
        backward_max_iter: int = 32,
        forward_tol: float = 1.0e-3,
        backward_tol: float = 1.0e-3,
        solver_history: int = 5,
        solver_regularization: float = 1.0e-4,
        solver_beta: float = 1.0,
        solver_max_history_elements: int = 50_000_000,
        pretrain_steps: int = 300,
        pretrain_unrolls: int = 8,
        gradient_mode: str = "phantom",
        phantom_tau: float = 0.5,
        phantom_steps: int = 1,
    ):
        super().__init__()
        if block_depth < 1:
            raise ValueError("block_depth must be >= 1")
        if not 0.0 < equilibrium_damping <= 1.0:
            raise ValueError("equilibrium_damping must be in (0, 1]")
        if str(solver).lower() not in {"anderson", "fixed_point"}:
            raise ValueError("solver must be 'anderson' or 'fixed_point'")
        if str(gradient_mode).lower() not in {"phantom", "exact"}:
            raise ValueError("gradient_mode must be 'phantom' or 'exact'")
        if not 0.0 < float(phantom_tau) <= 1.0:
            raise ValueError("phantom_tau must be in (0, 1]")
        if int(phantom_steps) < 1:
            raise ValueError("phantom_steps must be positive")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.size = int(size)
        self.padding = max(0, int(padding))
        self.include_grid = bool(include_grid)
        self.solver = str(solver).lower()
        self.forward_max_iter = int(forward_max_iter)
        self.backward_max_iter = int(backward_max_iter)
        self.forward_tol = float(forward_tol)
        self.backward_tol = float(backward_tol)
        self.solver_history = int(solver_history)
        self.solver_regularization = float(solver_regularization)
        self.solver_beta = float(solver_beta)
        self.solver_max_history_elements = int(solver_max_history_elements)
        self.pretrain_steps = max(0, int(pretrain_steps))
        self.pretrain_unrolls = max(1, int(pretrain_unrolls))
        self.gradient_mode = str(gradient_mode).lower()
        self.phantom_tau = float(phantom_tau)
        self.phantom_steps = int(phantom_steps)
        self._train_step = 0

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
        self.last_backward_info: Dict[str, object] = {}

    def set_train_step(self, step: int) -> None:
        self._train_step = max(0, int(step))

    @staticmethod
    def _grid(x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        gy = torch.linspace(0.0, 1.0, height, device=x.device, dtype=x.dtype)
        gx = torch.linspace(0.0, 1.0, width, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        return torch.stack((xx, yy), dim=0).unsqueeze(0).expand(x.shape[0], -1, -1, -1)

    def _solver_method(self, x: Tensor) -> str:
        if self.solver != "anderson":
            return "fixed_point"
        estimated = 2 * int(x.numel()) * max(2, self.solver_history)
        if estimated > self.solver_max_history_elements:
            return "fixed_point"
        return "anderson"

    def _solve(
        self,
        func: Callable[[Tensor], Tensor],
        x0: Tensor,
        *,
        max_iter: int,
        tol: float,
    ) -> Tuple[Tensor, _FixedPointInfo]:
        method = self._solver_method(x0)
        if method == "anderson":
            return _anderson(
                func,
                x0,
                max_iter=max_iter,
                tol=tol,
                history=self.solver_history,
                regularization=self.solver_regularization,
                beta=self.solver_beta,
            )
        return _fixed_point_iteration(
            func,
            x0,
            max_iter=max_iter,
            tol=tol,
            damping=self.solver_beta,
        )

    def _implicit_equilibrium(self, source: Tensor) -> Tensor:
        func = lambda z: self.equilibrium(z, source)
        with torch.no_grad():
            z_star, info = self._solve(
                func,
                source,
                max_iter=self.forward_max_iter,
                tol=self.forward_tol,
            )
        self.last_forward_info = asdict(info)
        self.last_backward_info = {}

        if not self.training or not torch.is_grad_enabled():
            return z_star

        if self.gradient_mode == "phantom":
            z = z_star.detach().requires_grad_(True)
            for _ in range(self.phantom_steps):
                z = (1.0 - self.phantom_tau) * z + self.phantom_tau * func(z)
            self.last_backward_info = {
                "iterations": self.phantom_steps,
                "method": "phantom",
            }
            return z
        z = z_star.detach().requires_grad_()
        f_z = func(z)
        if not f_z.requires_grad:
            return f_z

        hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None

        def backward_hook(grad: Tensor) -> Tensor:
            nonlocal hook_handle
            if hook_handle is not None:
                hook_handle.remove()
                hook_handle = None

            def adjoint_map(y: Tensor) -> Tensor:
                jty = torch.autograd.grad(f_z, z, y, retain_graph=True, allow_unused=False)[0]
                return jty + grad

            implicit_grad, backward_info = self._solve(
                adjoint_map,
                grad,
                max_iter=self.backward_max_iter,
                tol=self.backward_tol,
            )
            self.last_backward_info = asdict(backward_info)
            return implicit_grad

        hook_handle = f_z.register_hook(backward_hook)
        return f_z

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"FNODEQ expects NCHW input, got shape={tuple(x.shape)}")
        original_height, original_width = x.shape[-2:]
        if self.include_grid:
            x = torch.cat((x, self._grid(x)), dim=1)
        source = self.lifting(x)
        if self.padding:
            source = F.pad(source, (0, self.padding, 0, self.padding))

        use_pretrain = self.training and self._train_step < self.pretrain_steps
        if use_pretrain:
            self.last_backward_info = {}
            z = source
            for _ in range(self.pretrain_unrolls):
                z = self.equilibrium(z, source)
            residual = float(_relative_residual(self.equilibrium(z, source), z).max().detach().cpu())
            self.last_forward_info = {
                "iterations": self.pretrain_unrolls,
                "residual": residual,
                "converged": residual <= self.forward_tol,
                "method": "unrolled_pretrain",
            }
        else:
            z = self._implicit_equilibrium(source)

        out = self.projection(z)
        if self.padding:
            out = out[..., :original_height, :original_width]
        return out




