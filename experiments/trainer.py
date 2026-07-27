from __future__ import annotations

import logging
import math
import random
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from collections.abc import Mapping


from .common import _infer_batch_size, _maybe_to_device, _to_float, _move_to_device, _set_mode, _amp_dtype
from .specs import TrainConfig


def _torch_load_training_checkpoint(path: Union[str, Path], map_location: Any) -> Any:
    """Load our own checkpoint across PyTorch's weights_only default change."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _normalize_model_state_dict(state: Any) -> Any:
    """Move a serialized ``_metadata`` entry back to state-dict metadata.

    Some NeuralOperator FNO/ConvFNO versions expose ``_metadata`` as a mapping
    item instead of only as the private OrderedDict attribute expected by
    PyTorch.  Passing that item to ``load_state_dict(strict=True)`` produces an
    unexpected-key error even though the actual weights are compatible.
    """
    if not isinstance(state, Mapping) or "_metadata" not in state:
        return state

    metadata_item = state.get("_metadata")
    metadata_attr = getattr(state, "_metadata", None)
    clean = OrderedDict((key, value) for key, value in state.items() if key != "_metadata")
    metadata = metadata_attr if isinstance(metadata_attr, Mapping) else metadata_item
    if isinstance(metadata, Mapping):
        clean._metadata = dict(metadata)
    return clean


def _as_cpu_byte_rng_state(value: Any) -> torch.Tensor:
    """Normalize a serialized torch/CUDA RNG state for PyTorch's RNG API.

    Training checkpoints are loaded with ``map_location=self.device`` so
    optimizer tensors are immediately usable.  That also moves RNG-state
    tensors to CUDA, while ``torch.set_rng_state`` and
    ``torch.cuda.set_rng_state`` require a CPU ``torch.uint8`` tensor.
    Normalizing here also keeps older checkpoints containing array-like RNG
    states resumable.
    """
    if torch.is_tensor(value):
        tensor = value.detach().to(device="cpu", dtype=torch.uint8)
    else:
        tensor = torch.as_tensor(value, dtype=torch.uint8, device="cpu")
    return tensor.contiguous()


def _capture_rng_state(cuda_device: Optional[Union[str, torch.device]] = None) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
        device = torch.device(cuda_device) if cuda_device is not None else torch.device("cuda")
        if device.type == "cuda":
            index = device.index
            if index is None:
                index = torch.cuda.current_device()

            state["cuda_device_index"] = int(index)
    return state


def _restore_rng_state(
        state: Any,
        cuda_device: Optional[Union[str, torch.device]] = None,
) -> None:
    if not isinstance(state, Mapping):
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(_as_cpu_byte_rng_state(state["torch"]))

    if not torch.cuda.is_available() or state.get("cuda") is None:
        return

    target_device = torch.device(cuda_device) if cuda_device is not None else torch.device("cuda")
    if target_device.type != "cuda":
        return
    target_index = target_device.index
    if target_index is None:
        target_index = torch.cuda.current_device()
    target_device = torch.device("cuda", target_index)

    raw_cuda_states = state["cuda"]
    if torch.is_tensor(raw_cuda_states):
        raw_cuda_states = [raw_cuda_states]
    try:
        cuda_states = [_as_cpu_byte_rng_state(value) for value in raw_cuda_states]
    except TypeError:
        cuda_states = [_as_cpu_byte_rng_state(raw_cuda_states)]
    if not cuda_states:
        return

    raw_saved_index = state.get("cuda_device_index")
    try:
        saved_index = int(raw_saved_index)
    except (TypeError, ValueError):
        saved_index = target_index if target_index < len(cuda_states) else 0
    if saved_index < 0 or saved_index >= len(cuda_states):
        saved_index = 0

    torch.cuda.set_rng_state(cuda_states[saved_index], device=target_device)


def _copy_history(history: Optional[Mapping[str, Sequence[Any]]]) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    if not isinstance(history, Mapping):
        return out
    for key, values in history.items():
        if not isinstance(values, (list, tuple)):
            continue
        converted: List[float] = []
        for value in values:
            try:
                converted.append(float(value))
            except (TypeError, ValueError):
                continue
        out[str(key)] = converted
    return out


def _history_through_epoch(history: Optional[Mapping[str, Sequence[Any]]], epoch: int) -> Dict[str, List[float]]:
    """Trim an old history when falling back to an earlier best checkpoint."""
    copied = _copy_history(history)
    epochs = copied.get("epoch", [])
    if not epochs:
        return copied
    keep = sum(1 for value in epochs if int(value) <= int(epoch))
    return {key: values[: min(keep, len(values))] for key, values in copied.items()}


def _normalize_valid_loaders(valid_loaders: Any) -> Dict[str, DataLoader]:
    if isinstance(valid_loaders, Mapping):
        return {str(k): v for k, v in valid_loaders.items()}
    return {"val": valid_loaders}


def _call_preprocess(processor: Any, batch: Any) -> Any:
    if processor is None:
        return batch
    fn = getattr(processor, "preprocess", None)
    if not callable(fn):
        return batch
    tries = [
        ((batch,), {"batched": True}),
        ((batch,), {}),
    ]
    for args, kwargs in tries:
        try:
            return fn(*args, **kwargs)
        except TypeError:
            continue
    return fn(batch)


def _call_postprocess(processor: Any, out: Any, batch: MutableMapping[str, Any]) -> Tuple[
    Any, MutableMapping[str, Any]]:
    if processor is None:
        return out, batch
    fn = getattr(processor, "postprocess", None)
    if not callable(fn):
        return out, batch

    tries = [
        ((out, batch), {}),
        ((out,), {}),
        ((batch,), {}),
    ]
    for args, kwargs in tries:
        try:
            result = fn(*args, **kwargs)
        except TypeError:
            continue

        if isinstance(result, tuple) and len(result) == 2:
            out_new, batch_new = result
            return out_new, dict(batch_new) if isinstance(batch_new, Mapping) else batch
        if isinstance(result, Mapping):
            batch_new = dict(result)
            out_new = batch_new.get("out", batch_new.get("pred", batch_new.get("prediction", out)))
            return out_new, batch_new
        if isinstance(result, torch.Tensor):
            return result, batch
        return out, batch

    return out, batch


def _model_forward(model, batch):
    try:
        return model(**batch)
    except TypeError:
        if "x" in batch:
            return model(batch["x"])
        raise


def _set_model_train_step(model: nn.Module, step: int) -> None:
    """Notify models with an internal training schedule (e.g. FNO-DEQ)."""
    target = getattr(model, "module", model)
    setter = getattr(target, "set_train_step", None)
    if callable(setter):
        setter(int(step))




def _num_examples_from_batch(batch: Any) -> int:
    if isinstance(batch, Mapping) and "y" in batch:
        y = batch["y"]
        if isinstance(y, torch.Tensor):
            return int(y.shape[0]) if y.ndim > 0 else 1
    return _infer_batch_size(batch)


def _call_loss(loss_fn, pred, batch):
    """
    neuralop-style:
      1) сначала пытаемся вызвать loss(pred, **batch)
      2) если не вышло — loss(pred, batch["y"])
      3) если batch не mapping — loss(pred, batch)
    """
    if isinstance(batch, Mapping):
        try:
            value = loss_fn(pred, **batch)
        except TypeError as e_kwargs:
            if "y" in batch:
                try:
                    value = loss_fn(pred, batch["y"])
                except TypeError:
                    raise e_kwargs
            else:
                raise e_kwargs
    else:
        value = loss_fn(pred, batch)

    if isinstance(value, torch.Tensor):
        return value
    device = pred.device if isinstance(pred, torch.Tensor) else None
    return torch.as_tensor(value, device=device)


def _warn_if_mean_reduction(losses: Mapping[str, Callable[..., Any]], logger=None, where: str = "eval") -> None:
    for loss_name, loss_fn in losses.items():
        reduction = getattr(loss_fn, "reduction", None)
        if reduction == "mean":
            msg = (
                f"[{where}] loss '{loss_name}' has reduction='mean'. "
                "neuralop trainer expects losses to SUM over the batch dimension "
                "and only then divide by the total number of samples."
            )
            if logger is not None:
                logger.warning(msg)
            else:
                print(msg)






class StandaloneTrainer:
    def __init__(
            self,
            *,
            model: nn.Module,
            device: Union[str, torch.device],
            data_processor: Any = None,
            logger: Optional[logging.Logger] = None,
            tb_writer: Any = None,
    ):
        self.model = model
        self.device = torch.device(device)
        self.data_processor = _maybe_to_device(data_processor, self.device)
        self.logger = logger
        self.tb_writer = tb_writer
        self.history: Dict[str, List[float]] = {}

    def _append_history(self, metrics: Dict[str, Any]) -> None:
        for key, value in metrics.items():
            f = _to_float(value)
            if f is not None:
                self.history.setdefault(key, []).append(f)

    def _log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        self._append_history(metrics)
        if self.tb_writer is not None:
            for key, value in metrics.items():
                if key == "epoch":
                    continue
                f = _to_float(value)
                if f is not None:
                    self.tb_writer.add_scalar(key, f, epoch)
        if self.logger is not None:
            parts = "  ".join(
                f"{k}={v:.6f}" for k, v in metrics.items() if _to_float(v) is not None
            )
            self.logger.info(f"epoch={epoch:04d}  {parts}")

    def _prepare_batch(self, raw_batch: Any, *, training: bool) -> MutableMapping[str, Any]:
        batch = _move_to_device(raw_batch, self.device)
        _set_mode(self.data_processor, training=training)
        batch = _call_preprocess(self.data_processor, batch)
        if not isinstance(batch, Mapping):
            raise TypeError("После preprocess batch должен быть Mapping с ключами 'x' и 'y'.")
        return dict(batch)

    def _autocast_context(self, config: TrainConfig):
        if not config.mixed_precision or self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=_amp_dtype(config.amp_dtype))

    def train_epoch(
            self,
            *,
            train_loader: DataLoader,
            optimizer: Optimizer,
            train_loss: Callable[..., Any],
            scheduler: Optional[Any],
            config: TrainConfig,
            epoch: int,
            scaler: Optional[torch.amp.GradScaler],
    ) -> Dict[str, float]:
        self.model.train()
        _set_mode(self.data_processor, training=True)
        optimizer.zero_grad(set_to_none=True)

        _warn_if_mean_reduction({"train": train_loss}, logger=self.logger, where="train")

        total_loss = 0.0
        n_samples = 0

        total_mae = 0.0
        total_rel_l2 = 0.0

        for step, raw_batch in enumerate(train_loader):
            _set_model_train_step(self.model, epoch * len(train_loader) + step)
            batch = self._prepare_batch(raw_batch, training=True)

            with self._autocast_context(config):
                out = _model_forward(self.model, batch)
                out, batch = _call_postprocess(self.data_processor, out, batch)
                loss = _call_loss(train_loss, out, batch)
                loss_backward = loss / config.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss_backward).backward()
            else:
                loss_backward.backward()

            should_step = ((step + 1) % config.grad_accum_steps == 0) or (step + 1 == len(train_loader))
            if should_step:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if config.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.max_grad_norm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None and config.scheduler_step_on == "batch":
                    scheduler.step()

            loss_item = float(loss.detach().cpu())
            total_loss += loss_item

            batch_n = _num_examples_from_batch(batch)
            n_samples += batch_n

            try:
                if isinstance(batch, dict) and "y" in batch:
                    y_target = batch["y"]
                    if isinstance(out, torch.Tensor) and isinstance(y_target, torch.Tensor):
                        mae_val = torch.mean(torch.abs(out - y_target)).detach().cpu().item()
                        denom = torch.norm(y_target).detach().cpu().item() + 1e-8
                        rel_l2_val = torch.norm(out - y_target).detach().cpu().item() / denom
                        total_mae += mae_val * batch_n
                        total_rel_l2 += rel_l2_val * batch_n
            except Exception:
                pass

            if self.logger is not None and ((step + 1) % config.log_interval == 0):
                lr = optimizer.param_groups[0].get("lr", None)
                lr_msg = f"  lr={lr:.3e}" if lr is not None else ""
                self.logger.info(
                    f"epoch={epoch:04d}  step={step + 1:05d}/{len(train_loader):05d}"
                    f"  train_loss={loss_item:.6f}{lr_msg}"
                )

        metrics: Dict[str, float] = {
            "train/loss": total_loss / max(n_samples, 1),
            "train/lr": float(optimizer.param_groups[0].get("lr", float("nan"))),
        }

        if n_samples > 0 and total_mae > 0.0:
            metrics["train/mae"] = total_mae / n_samples
        if n_samples > 0 and total_rel_l2 > 0.0:
            metrics["train/rel_l2"] = total_rel_l2 / n_samples
        return metrics

    @torch.no_grad()
    def evaluate(
            self,
            *,
            valid_loaders: Mapping[str, DataLoader],
            eval_losses: Mapping[str, Callable[..., Any]],
    ) -> Dict[str, float]:
        self.model.eval()
        _set_mode(self.data_processor, training=False)

        _warn_if_mean_reduction(eval_losses, logger=self.logger, where="eval")

        metrics: Dict[str, float] = {}

        for split_name, loader in valid_loaders.items():

            totals = {loss_name: 0.0 for loss_name in eval_losses.keys()}

            tot_mae = 0.0
            tot_rel_l2 = 0.0
            n_samples = 0

            for raw_batch in loader:
                batch = self._prepare_batch(raw_batch, training=False)
                out = _model_forward(self.model, batch)
                out, batch = _call_postprocess(self.data_processor, out, batch)

                batch_n = _num_examples_from_batch(batch)
                n_samples += batch_n

                for loss_name, loss_fn in eval_losses.items():
                    value = _call_loss(loss_fn, out, batch)
                    totals[loss_name] += float(value.detach().cpu())

                try:
                    if isinstance(batch, dict) and "y" in batch:
                        y_target = batch["y"]
                        if isinstance(out, torch.Tensor) and isinstance(y_target, torch.Tensor):
                            mae_val = torch.mean(torch.abs(out - y_target)).detach().cpu().item()
                            denom = torch.norm(y_target).detach().cpu().item() + 1e-8
                            rel_l2_val = torch.norm(out - y_target).detach().cpu().item() / denom
                            tot_mae += mae_val * batch_n
                            tot_rel_l2 += rel_l2_val * batch_n
                except Exception:
                    pass

            for loss_name, total in totals.items():
                metrics[f"{split_name}/{loss_name}"] = total / max(n_samples, 1)

            if n_samples > 0 and tot_mae > 0.0:
                metrics[f"{split_name}/mae"] = tot_mae / n_samples
            if n_samples > 0 and tot_rel_l2 > 0.0:
                metrics[f"{split_name}/rel_l2"] = tot_rel_l2 / n_samples

        return metrics

    def save_checkpoint(
            self,
            path: Union[str, Path],
            *,
            optimizer: Optional[Optimizer] = None,
            scheduler: Optional[Any] = None,
            scaler: Optional[Any] = None,
            epoch: Optional[int] = None,
            best_metric: Optional[float] = None,
            last_metrics: Optional[Mapping[str, Any]] = None,
            checkpoint_kind: str = "periodic",
    ) -> None:
        payload = {
            "checkpoint_format_version": 3,
            "checkpoint_kind": str(checkpoint_kind),
            "model_state_dict": _normalize_model_state_dict(self.model.state_dict()),
            "epoch": epoch,
            "best_metric": best_metric,
            "history": dict(self.history),
            "last_metrics": dict(last_metrics or {}),
            "rng_state": _capture_rng_state(self.device),
            "scheduler_stepped_for_epoch": True,
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None and hasattr(scaler, "state_dict"):
            payload["scaler_state_dict"] = scaler.state_dict()

        path = Path(path)
        tmp_path = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)

    def load_training_checkpoint(
            self,
            path: Union[str, Path],
            *,
            optimizer: Optimizer,
            scheduler: Optional[Any],
            scaler: Optional[Any],
            config: TrainConfig,
            external_history: Optional[Mapping[str, Sequence[Any]]] = None,
    ) -> Tuple[int, float, Dict[str, Any]]:
        """Restore a training checkpoint and return the next epoch to run."""
        path = Path(path)
        payload = _torch_load_training_checkpoint(path, map_location=self.device)
        if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
            raise ValueError(f"Resume checkpoint has no model_state_dict: {path}")

        self.model.load_state_dict(_normalize_model_state_dict(payload["model_state_dict"]))
        if payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        elif self.logger is not None:
            self.logger.warning("[resume] optimizer state is missing; continuing with a fresh optimizer")

        if scheduler is not None:
            if payload.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(payload["scheduler_state_dict"])
            elif self.logger is not None:
                self.logger.warning("[resume] scheduler state is missing; continuing with a fresh scheduler")
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])

        epoch = int(payload.get("epoch", -1))
        history = payload.get("history")
        if not isinstance(history, Mapping):
            history = external_history
        self.history = _history_through_epoch(history, epoch)

        raw_best_metric = payload.get("best_metric", float("inf"))
        try:
            best_metric = float(raw_best_metric)
        except (TypeError, ValueError):
            best_metric = float("inf")
        if not self.history.get("epoch") and epoch >= 0:
            self.history["epoch"] = [float(epoch)]
            if config.save_best is not None and math.isfinite(best_metric):
                self.history[config.save_best] = [best_metric]

        legacy_pre_scheduler = (
            payload.get("checkpoint_format_version") is None
            and path.name == "checkpoint_best.pt"
            and scheduler is not None
            and config.scheduler_step_on == "epoch"
        )
        if legacy_pre_scheduler:
            scheduler.step()
            if self.logger is not None:
                self.logger.info("[resume] advanced legacy epoch scheduler by one step")

        _restore_rng_state(payload.get("rng_state"), self.device)
        last_metrics = dict(payload.get("last_metrics") or {})
        if self.logger is not None:
            self.logger.info(
                f"[resume] loaded {path} at epoch={epoch}; next_epoch={epoch + 1} "
                f"best_metric={best_metric:.8g}"
            )
        return epoch + 1, best_metric, last_metrics

    def fit(
            self,
            *,
            train_loader: DataLoader,
            valid_loaders: Mapping[str, DataLoader],
            optimizer: Optimizer,
            scheduler: Optional[Any],
            train_loss: Callable[..., Any],
            eval_losses: Mapping[str, Callable[..., Any]],
            config: TrainConfig,
            checkpoint_dir: Optional[Union[str, Path]] = None,
            checkpoint_prefix: str = "checkpoint",
            resume_checkpoint: Optional[Union[str, Path]] = None,
            resume_history: Optional[Mapping[str, Sequence[Any]]] = None,
    ) -> Dict[str, Any]:
        config = config.normalized()
        checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        scaler = None
        if config.mixed_precision and self.device.type == "cuda":
            scaler = torch.amp.GradScaler("cuda")

        best_metric_value = float("inf")
        best_metric_name = config.save_best
        last_metrics: Dict[str, Any] = {}
        start_epoch = 0

        if resume_checkpoint is not None:
            start_epoch, best_metric_value, last_metrics = self.load_training_checkpoint(
                resume_checkpoint,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                external_history=resume_history,
            )

        if config.eval_before_training and start_epoch == 0:
            init_metrics = {"epoch": -1}
            init_metrics.update(self.evaluate(valid_loaders=valid_loaders, eval_losses=eval_losses))
            self._log_epoch(-1, init_metrics)

        for epoch in range(start_epoch, config.epochs):
            metrics = {"epoch": epoch}
            metrics.update(
                self.train_epoch(
                    train_loader=train_loader,
                    optimizer=optimizer,
                    train_loss=train_loss,
                    scheduler=scheduler,
                    config=config,
                    epoch=epoch,
                    scaler=scaler,
                )
            )

            do_eval = (epoch % config.eval_interval == 0) or (epoch == config.epochs - 1)
            improved = False
            if do_eval:
                eval_metrics = self.evaluate(valid_loaders=valid_loaders, eval_losses=eval_losses)
                metrics.update(eval_metrics)
                if best_metric_name is not None:
                    if best_metric_name not in eval_metrics:
                        raise KeyError(
                            f"save_best='{best_metric_name}' не найден. Доступно: {sorted(eval_metrics.keys())}"
                        )
                    candidate = eval_metrics[best_metric_name]
                    if candidate < best_metric_value:
                        best_metric_value = candidate
                        improved = True

            if scheduler is not None:
                if config.scheduler_step_on == "epoch":
                    scheduler.step()
                elif config.scheduler_step_on == "plateau":
                    metric_name = config.plateau_metric or config.save_best or "train/loss"
                    if metric_name not in metrics:
                        raise KeyError(
                            f"Для plateau scheduler нужна метрика '{metric_name}', но есть только {sorted(metrics.keys())}"
                        )
                    scheduler.step(metrics[metric_name])

            self._log_epoch(epoch, metrics)
            last_metrics = dict(metrics)

            if checkpoint_dir is not None and improved:
                self.save_checkpoint(
                    checkpoint_dir / f"{checkpoint_prefix}_best.pt",
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric_value,
                    last_metrics=last_metrics,
                    checkpoint_kind="best",
                )

            if checkpoint_dir is not None and config.resume:
                self.save_checkpoint(
                    checkpoint_dir / f"{checkpoint_prefix}_last.pt",
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_metric_value,
                    last_metrics=last_metrics,
                    checkpoint_kind="last",
                )

            if checkpoint_dir is not None and config.save_every is not None:
                if (epoch + 1) % config.save_every == 0:
                    self.save_checkpoint(
                        checkpoint_dir / f"{checkpoint_prefix}_epoch_{epoch:04d}.pt",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        best_metric=best_metric_value,
                        last_metrics=last_metrics,
                        checkpoint_kind="periodic",
                    )

        return {
            "history": dict(self.history),
            "last_metrics": last_metrics,
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
            "start_epoch": start_epoch,
            "resumed_from": str(resume_checkpoint) if resume_checkpoint is not None else None,
        }
