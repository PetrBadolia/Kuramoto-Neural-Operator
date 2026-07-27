from __future__ import annotations

from typing import Any, Callable, Dict, Optional


import torch
from torch import nn
from torch.optim import Optimizer


try:
    from neuralop.losses import H1Loss as NeuralOpH1Loss  # type: ignore[attr-defined]
    from neuralop.losses import LpLoss as NeuralOpLpLoss  # type: ignore[attr-defined]
    from neuralop.training import AdamW as NeuralOpAdamW  # type: ignore[attr-defined]
except Exception:
    NeuralOpH1Loss = None  # type: ignore[assignment]
    NeuralOpLpLoss = None  # type: ignore[assignment]
    NeuralOpAdamW = None  # type: ignore[assignment]


LOSS_REGISTRY: Dict[str, Callable[..., Any]] = {
    "mse": lambda **kwargs: nn.MSELoss(**kwargs),
    "l2": lambda **kwargs: nn.MSELoss(**kwargs),
    "l1": lambda **kwargs: nn.L1Loss(**kwargs),
    "mae": lambda **kwargs: nn.L1Loss(**kwargs),
    "smooth_l1": lambda **kwargs: nn.SmoothL1Loss(**kwargs),
    "huber": lambda **kwargs: nn.SmoothL1Loss(**kwargs),
}

if NeuralOpLpLoss is not None:
    LOSS_REGISTRY["lp"] = lambda **kwargs: NeuralOpLpLoss(**kwargs)
if NeuralOpH1Loss is not None:
    LOSS_REGISTRY["h1"] = lambda **kwargs: NeuralOpH1Loss(**kwargs)

_DEFAULT_ADAMW = NeuralOpAdamW if NeuralOpAdamW is not None else torch.optim.AdamW

OPTIMIZER_REGISTRY: Dict[str, Callable[..., Optimizer]] = {
    "adam": lambda params, **kwargs: torch.optim.Adam(params, **kwargs),
    "adamw": lambda params, **kwargs: _DEFAULT_ADAMW(params, **kwargs),
    "sgd": lambda params, **kwargs: torch.optim.SGD(params, **kwargs),
    "rmsprop": lambda params, **kwargs: torch.optim.RMSprop(params, **kwargs),
}

if NeuralOpAdamW is not None:
    OPTIMIZER_REGISTRY["neuralop_adamw"] = lambda params, **kwargs: NeuralOpAdamW(params, **kwargs)

def make_warmup_cosine_scheduler(
    optimizer: Optimizer,
    *,
    warmup_epochs: int = 10,
    max_epochs: Optional[int] = None,
    T_max: Optional[int] = None,
    eta_min: float = 0.0,
    warmup_start_factor: float = 1e-3,
    last_epoch: int = -1,
):
    """
    Linear warmup -> cosine annealing.

    Designed for scheduler_step_on="epoch".

    Args:
        optimizer:
            PyTorch optimizer.
        warmup_epochs:
            Number of warmup epochs.
        max_epochs / T_max:
            Total number of epochs including warmup.
            T_max is accepted for compatibility with CosineAnnealingLR-style configs.
        eta_min:
            Final minimum LR for cosine phase.
        warmup_start_factor:
            Initial LR multiplier during warmup.
            Example: 1e-3 means start from 0.001 * base_lr.
        last_epoch:
            PyTorch scheduler last_epoch.
    """
    if max_epochs is None:
        max_epochs = T_max

    if max_epochs is None:
        raise ValueError("warmup_cosine requires either max_epochs or T_max.")

    max_epochs = int(max_epochs)
    warmup_epochs = int(warmup_epochs)

    if max_epochs <= 0:
        raise ValueError(f"max_epochs must be positive, got {max_epochs}.")

    if warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be non-negative, got {warmup_epochs}.")

    if not (0.0 < warmup_start_factor <= 1.0):
        raise ValueError(
            f"warmup_start_factor must be in (0, 1], got {warmup_start_factor}."
        )

    warmup_epochs = min(warmup_epochs, max_epochs)

    if warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )

    if warmup_epochs == max_epochs:
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=warmup_start_factor,
            end_factor=1.0,
            total_iters=warmup_epochs,
            last_epoch=last_epoch,
        )

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs - warmup_epochs,
        eta_min=eta_min,
    )

    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
        last_epoch=last_epoch,
    )

SCHEDULER_REGISTRY: Dict[str, Callable[..., Any]] = {
    "step": lambda optimizer, **kwargs: torch.optim.lr_scheduler.StepLR(optimizer, **kwargs),
    "multistep": lambda optimizer, **kwargs: torch.optim.lr_scheduler.MultiStepLR(optimizer, **kwargs),
    "cosine": lambda optimizer, **kwargs: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **kwargs),
    "warmup_cosine": lambda optimizer, **kwargs: make_warmup_cosine_scheduler(optimizer, **kwargs),
    "linear_warmup_cosine": lambda optimizer, **kwargs: make_warmup_cosine_scheduler(optimizer, **kwargs),
    "cosine_warmup": lambda optimizer, **kwargs: make_warmup_cosine_scheduler(optimizer, **kwargs),
    "exponential": lambda optimizer, **kwargs: torch.optim.lr_scheduler.ExponentialLR(optimizer, **kwargs),
    "plateau": lambda optimizer, **kwargs: torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kwargs),
    "onecycle": lambda optimizer, **kwargs: torch.optim.lr_scheduler.OneCycleLR(optimizer, **kwargs),
    "cyclic": lambda optimizer, **kwargs: torch.optim.lr_scheduler.CyclicLR(optimizer, **kwargs),
}
