from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    ctor: Callable[..., nn.Module]
    args: Tuple[Any, ...] = ()
    kwargs: Optional[Dict[str, Any]] = None
    name: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def build(self) -> nn.Module:
        kwargs = {} if self.kwargs is None else dict(self.kwargs)
        return self.ctor(*self.args, **kwargs)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    loader_fn: Callable[..., Any]
    args: Tuple[Any, ...] = ()
    kwargs: Optional[Dict[str, Any]] = None
    description: Optional[str] = None

    def load(self) -> Any:
        kwargs = {} if self.kwargs is None else dict(self.kwargs)
        return self.loader_fn(*self.args, **kwargs)


@dataclass(frozen=True)
class ComponentSpec:
    name: Optional[str] = None
    ctor: Optional[Callable[..., Any]] = None
    kwargs: Optional[Dict[str, Any]] = None

    def build(self, registry: Dict[str, Callable[..., Any]], *args, **extra_kwargs) -> Any:
        kwargs = {} if self.kwargs is None else dict(self.kwargs)
        kwargs.update(extra_kwargs)
        if self.ctor is not None:
            return self.ctor(*args, **kwargs)
        if self.name is None:
            raise ValueError("Нужно указать либо name, либо ctor в ComponentSpec.")
        key = self.name.lower()
        if key not in registry:
            raise KeyError(f"Компонент '{self.name}' не найден. Доступно: {sorted(registry.keys())}")
        return registry[key](*args, **kwargs)


@dataclass
class TrainConfig:
    epochs: int = 50
    optimizer: ComponentSpec = field(
        default_factory=lambda: ComponentSpec(
            name="adamw",
            kwargs={"lr": 1e-3, "weight_decay": 1e-5},
        )
    )
    scheduler: Optional[ComponentSpec] = field(
        default_factory=lambda: ComponentSpec(name="cosine", kwargs={"T_max": 50})
    )
    scheduler_step_on: str = "epoch"
    plateau_metric: Optional[str] = None
    train_loss: ComponentSpec = field(default_factory=lambda: ComponentSpec(name="mse"))
    eval_losses: Dict[str, ComponentSpec] = field(
        default_factory=lambda: {"mse": ComponentSpec(name="mse")}
    )
    eval_interval: int = 1
    log_interval: int = 50
    grad_accum_steps: int = 1
    max_grad_norm: Optional[float] = None
    mixed_precision: bool = False
    amp_dtype: str = "float16"
    tensorboard: bool = True
    rebuild_model_each_train: bool = False
    save_every: Optional[int] = None
    save_best: Optional[str] = None
    eval_before_training: bool = False
    resume: bool = False
    resume_skip_completed: bool = True
    resume_allow_best_fallback: bool = True

    def normalized(self) -> "TrainConfig":
        cfg = TrainConfig(
            epochs=self.epochs,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scheduler_step_on=self.scheduler_step_on,
            plateau_metric=self.plateau_metric,
            train_loss=self.train_loss,
            eval_losses=dict(self.eval_losses),
            eval_interval=self.eval_interval,
            log_interval=self.log_interval,
            grad_accum_steps=self.grad_accum_steps,
            max_grad_norm=self.max_grad_norm,
            mixed_precision=self.mixed_precision,
            amp_dtype=self.amp_dtype,
            tensorboard=self.tensorboard,
            rebuild_model_each_train=self.rebuild_model_each_train,
            save_every=self.save_every,
            save_best=self.save_best,
            eval_before_training=self.eval_before_training,
            resume=self.resume,
            resume_skip_completed=self.resume_skip_completed,
            resume_allow_best_fallback=self.resume_allow_best_fallback,
        )
        if cfg.epochs < 1:
            raise ValueError("epochs должен быть >= 1")
        if cfg.eval_interval < 1:
            raise ValueError("eval_interval должен быть >= 1")
        if cfg.log_interval < 1:
            raise ValueError("log_interval должен быть >= 1")
        if cfg.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps должен быть >= 1")
        if cfg.save_every is not None and cfg.save_every < 1:
            raise ValueError("save_every должен быть >= 1")

        cfg.scheduler_step_on = str(cfg.scheduler_step_on).lower()
        if cfg.scheduler_step_on not in {"epoch", "batch", "plateau"}:
            raise ValueError("scheduler_step_on должен быть одним из: epoch, batch, plateau")

        cfg.rebuild_model_each_train = bool(cfg.rebuild_model_each_train)
        cfg.tensorboard = bool(cfg.tensorboard)
        cfg.eval_before_training = bool(cfg.eval_before_training)
        cfg.resume = bool(cfg.resume)
        cfg.resume_skip_completed = bool(cfg.resume_skip_completed)
        cfg.resume_allow_best_fallback = bool(cfg.resume_allow_best_fallback)
        return cfg
