from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from collections.abc import Mapping

from .history_io import _save_history_csv
from .trainer import (
    _call_postprocess,
    _model_forward,
    _normalize_model_state_dict,
    _normalize_valid_loaders,
    StandaloneTrainer,
)
from .specs import TaskSpec, ModelSpec, ComponentSpec, TrainConfig
from .common import (
    _make_logger,
    _count_model_params,
    _serialize,
    _maybe_to_device,
    _safe_name,
    _gpu_stats,
    _offload_to_cpu,
    _close_logger,
    set_global_seed,
    import_from_string,
)
from .registries import LOSS_REGISTRY, SCHEDULER_REGISTRY, OPTIMIZER_REGISTRY


@dataclass
class DataBundle:
    train_loader: DataLoader
    valid_loaders: Dict[str, DataLoader]
    data_processor: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_loader_output(cls, output: Any) -> "DataBundle":
        if isinstance(output, DataBundle):
            bundle = output
        elif isinstance(output, tuple):
            if len(output) == 3:
                train_loader, valid_loaders, data_processor = output
                bundle = cls(train_loader=train_loader,
                             valid_loaders=_normalize_valid_loaders(valid_loaders),
                             data_processor=data_processor)
            elif len(output) == 2:
                train_loader, valid_loaders = output
                bundle = cls(train_loader=train_loader,
                             valid_loaders=_normalize_valid_loaders(valid_loaders),
                             data_processor=None)
            else:
                raise ValueError(
                    "loader_fn должен вернуть DataBundle или tuple длины 2/3: "
                    "(train_loader, valid_loaders[, data_processor])."
                )
        else:
            raise TypeError(
                "loader_fn должен вернуть DataBundle или tuple длины 2/3: "
                "(train_loader, valid_loaders[, data_processor])."
            )
        bundle.valid_loaders = _normalize_valid_loaders(bundle.valid_loaders)
        return bundle


def _shutdown_dataloader(loader: Any) -> None:
    """Best-effort shutdown of DataLoader worker processes.

    PyTorch keeps persistent workers alive through the DataLoader iterator. In
    large sweeps this can exhaust the OS file-descriptor limit, especially with
    HDF5 datasets and TensorBoard logging. Resetting `_iterator` lets the same
    DataLoader be used again later: a fresh iterator/workers will be created on
    the next `iter(loader)` call.
    """
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
        try:
            loader._iterator = None
        except Exception:
            pass


def _shutdown_bundle_loaders(bundle: Any) -> None:
    if bundle is None:
        return
    _shutdown_dataloader(getattr(bundle, "train_loader", None))
    valid_loaders = getattr(bundle, "valid_loaders", None)
    if isinstance(valid_loaders, Mapping):
        for loader in valid_loaders.values():
            _shutdown_dataloader(loader)


def _torch_load_local(path: Path, *, map_location: Any = "cpu") -> Any:
    """Load a project-owned artifact across PyTorch weights_only defaults."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _read_history(run_dir: Path) -> Dict[str, List[float]]:
    path = run_dir / "history.json"
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError, TypeError):
        return _read_history_log(run_dir / "history.log")
    if not isinstance(raw, Mapping):
        return _read_history_log(run_dir / "history.log")

    history: Dict[str, List[float]] = {}
    for key, values in raw.items():
        if not isinstance(values, (list, tuple)):
            continue
        converted: List[float] = []
        for value in values:
            try:
                converted.append(float(value))
            except (TypeError, ValueError):
                continue
        history[str(key)] = converted
    return history


_HISTORY_LINE_RE = re.compile(r"epoch=-?\d+\s+epoch=(.*)$")
_HISTORY_VALUE_RE = re.compile(
    r"([A-Za-z0-9_./@-]+)=(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


def _read_history_log(path: Path) -> Dict[str, List[float]]:
    """Recover epoch summaries from an old interrupted run's append-only log."""
    history: Dict[str, List[float]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return history
    for line in lines:
        match = _HISTORY_LINE_RE.search(line)
        if match is None:
            continue
        metrics = {key: float(value) for key, value in _HISTORY_VALUE_RE.findall("epoch=" + match.group(1))}
        if "epoch" not in metrics:
            continue
        for key, value in metrics.items():
            history.setdefault(key, []).append(value)
    return history


def _history_last_epoch(history: Mapping[str, Sequence[Any]]) -> int:
    epochs: List[int] = []
    for value in history.get("epoch", ()):
        try:
            epochs.append(int(float(value)))
        except (TypeError, ValueError):
            continue
    return max(epochs, default=-1)


def _checkpoint_epoch(path: Path) -> Optional[int]:
    try:
        payload = _torch_load_local(path, map_location="cpu")
        if not isinstance(payload, Mapping) or payload.get("epoch") is None:
            return None
        return int(payload["epoch"])
    except Exception:
        return None


def _load_model_artifact(model: nn.Module, path: Path) -> None:
    payload = _torch_load_local(path, map_location="cpu")
    if isinstance(payload, Mapping) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, Mapping):
        raise ValueError(f"Model artifact is not a state dict: {path}")
    model.load_state_dict(_normalize_model_state_dict(payload))


@dataclass(frozen=True)
class _ResumeMatch:
    run_dir: Path
    history: Dict[str, List[float]]
    history_epoch: int
    checkpoint: Optional[Path]
    checkpoint_epoch: int
    complete: bool

class Experiment:
    """
    Автономный менеджер экспериментов без зависимости от :class:`neuralop.Trainer`.

    В отличие от стандартного ``neuralop.Trainer`` этот класс инкапсулирует
    цикл обучения, построение истории и сохранение контрольных точек.  Он
    поддерживает несколько моделей и несколько задач, и упрощает работу с
    конфигурациями.  Новые возможности по сравнению с предыдущей версией:

    * Поддержка чтения конфигураций из YAML-файлов с помощью
      :meth:`from_yaml`.  Это позволяет описывать задачи, модели и
      параметры обучения в отдельном файле.
    * Поддержка множественных сидов (сеансов) для воспроизводимости.  Метод
      :meth:`train` принимает аргумент ``seed``; соответствующие методы
      ``train_multiple_seeds`` и ``train_grid`` позволяют запустить
      несколько сидов подряд.  Сид включается в имя прогона и каталог
      сохранения.
    Контракт ``loader_fn`` остаётся прежним: функция должна вернуть либо
    ``DataBundle``, либо кортеж ``(train_loader, valid_loaders, data_processor)``
    или ``(train_loader, valid_loaders)``.
    """

    def __init__(
            self,
            *,
            models: Union[Dict[Any, Tuple[Any, ...]], Sequence[Any]],
            device: Union[str, torch.device],
            exp_name: str = "exp",
            out_dir: Union[str, Path] = "./runs",
            tasks: Optional[Sequence[TaskSpec]] = None,
            load_func: Optional[Callable[..., Any]] = None,
            load_params: Tuple[Any, ...] = (),
            seeds: Optional[Sequence[int]] = None,
    ):
        if tasks is None:
            if load_func is None:
                raise ValueError("Нужно передать либо tasks, либо load_func + load_params.")
            tasks = [TaskSpec(name="default", loader_fn=load_func, args=tuple(load_params))]

        self.device = torch.device(device)
        self.exp_name = exp_name

        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(out_dir) / exp_name / ts
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._logger = _make_logger(f"exp.{exp_name}.{ts}", self.run_dir / "experiment.log")
        self._logger.info(f"Experiment '{exp_name}'  run_dir={self.run_dir}  device={self.device}")

        self.task_specs: Dict[str, TaskSpec] = {}
        for task in tasks:
            if task.name in self.task_specs:
                raise ValueError(f"Повторяющееся имя задачи: '{task.name}'")
            self.task_specs[task.name] = task

        self.model_specs: List[ModelSpec] = self._normalize_models(models)
        self.models: List[Optional[nn.Module]] = []
        self.task_data: Dict[str, DataBundle] = {}
        self.history: Dict[str, Dict[str, List[float]]] = {}
        self._checkpoints: Dict[str, str] = {}

        self.seeds: Optional[List[int]] = list(seeds) if seeds is not None else None

    def _normalize_models(self, models: Union[Dict[Any, Tuple[Any, ...]], Sequence[Any]]) -> List[ModelSpec]:
        specs: List[ModelSpec] = []
        if isinstance(models, dict):
            for ctor, args in models.items():
                name = getattr(ctor, "__name__", None) or repr(ctor)
                metadata = getattr(ctor, "__model_metadata__", None)
                specs.append(ModelSpec(ctor=ctor, args=tuple(args), name=name, metadata=metadata))
            return specs

        if not isinstance(models, (list, tuple)):
            raise TypeError(f"models должен быть dict или list/tuple, получено {type(models)}")

        for item in models:
            if isinstance(item, ModelSpec):
                specs.append(item)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                if isinstance(item[0], str):
                    name, ctor, *rest = item
                else:
                    ctor, *rest = item
                    name = getattr(ctor, "__name__", None) or repr(ctor)
                metadata = getattr(ctor, "__model_metadata__", None)
                specs.append(ModelSpec(ctor=ctor, args=tuple(rest), name=name, metadata=metadata))
            else:
                raise ValueError(f"Неизвестный формат модели: {item}")
        return specs

    def create_models(self) -> None:
        self.models = [spec.build().cpu() for spec in self.model_specs]
        for i, (model, spec) in enumerate(zip(self.models, self.model_specs)):
            meta_msg = ""
            if spec.metadata is not None:
                kind = spec.metadata.get("kind") if isinstance(spec.metadata, Mapping) else None
                family = spec.metadata.get("family") if isinstance(spec.metadata, Mapping) else None
                summary = ", ".join(str(v) for v in [family, kind] if v)
                if summary:
                    meta_msg = f"  [{summary}]"
            self._logger.info(
                f"  [{i}] {spec.name or model.__class__.__name__}  params={_count_model_params(model):,}{meta_msg}")

    def prepare_data(self, task_names: Optional[Sequence[str]] = None) -> None:
        names = list(task_names) if task_names is not None else list(self.task_specs.keys())
        for task_name in names:
            if task_name not in self.task_specs:
                raise KeyError(f"Неизвестная задача '{task_name}'. Доступно: {sorted(self.task_specs.keys())}")
            bundle = DataBundle.from_loader_output(self.task_specs[task_name].load())
            bundle.data_processor = _maybe_to_device(bundle.data_processor, self.device)
            self.task_data[task_name] = bundle
            self._logger.info(f"Task '{task_name}' prepared: splits={list(bundle.valid_loaders.keys())}")

    def _get_model(self, num: int) -> nn.Module:
        if not self.models:
            raise RuntimeError("Сначала вызови create_models().")
        if num < 0 or num >= len(self.models):
            raise IndexError(f"Некорректный индекс модели: {num}")
        model = self.models[num]
        if model is None:
            raise RuntimeError(f"Модель num={num} не инициализирована.")
        return model

    def _model_key(self, model: nn.Module, name_hint: Optional[str] = None) -> str:
        base = name_hint or model.__class__.__name__
        return f"{base}[{_count_model_params(model)}]"

    def _run_key(self, task_name: str, model_key: str) -> str:
        return f"{task_name}::{model_key}"

    def _run_dir_for(self, task_name: str, model_key: str) -> Path:
        return self.run_dir / _safe_name(task_name) / _safe_name(model_key)

    def _resolve_resume_match(
            self,
            *,
            task_name: str,
            model_key: str,
            seed_tag: Optional[str],
            config: TrainConfig,
    ) -> Optional[_ResumeMatch]:
        """Find the most advanced compatible run across timestamp sessions."""
        relative = Path(_safe_name(task_name)) / _safe_name(model_key)
        if seed_tag is not None:
            relative /= seed_tag

        matches: List[_ResumeMatch] = []
        exp_root = self.run_dir.parent
        try:
            sessions = [path for path in exp_root.iterdir() if path.is_dir()]
        except OSError:
            sessions = []

        for session in sessions:
            candidate_dir = session / relative
            if not candidate_dir.is_dir():
                continue

            history = _read_history(candidate_dir)
            history_epoch = _history_last_epoch(history)
            required = [
                candidate_dir / "history.json",
                candidate_dir / "model_last.pt",
                candidate_dir / "model_spec.json",
            ]
            if config.save_best is not None:
                required.append(candidate_dir / "checkpoint_best.pt")
            complete = history_epoch >= config.epochs - 1 and all(path.is_file() for path in required)

            checkpoint_options: List[Tuple[int, int, float, Path]] = []

            if not (complete and config.resume_skip_completed):
                last_path = candidate_dir / "checkpoint_last.pt"
                if last_path.is_file():
                    epoch = _checkpoint_epoch(last_path)
                    if epoch is not None:
                        checkpoint_options.append((epoch, 1, last_path.stat().st_mtime, last_path))
                best_path = candidate_dir / "checkpoint_best.pt"
                if config.resume_allow_best_fallback and best_path.is_file():
                    epoch = _checkpoint_epoch(best_path)
                    if epoch is not None:
                        checkpoint_options.append((epoch, 0, best_path.stat().st_mtime, best_path))

            if checkpoint_options:
                checkpoint_epoch, _, _, checkpoint = max(checkpoint_options)
            else:
                checkpoint_epoch, checkpoint = -1, None

            matches.append(_ResumeMatch(
                run_dir=candidate_dir,
                history=history,
                history_epoch=history_epoch,
                checkpoint=checkpoint,
                checkpoint_epoch=checkpoint_epoch,
                complete=complete,
            ))

        if not matches:
            return None

        complete_matches = [match for match in matches if match.complete]
        if complete_matches and config.resume_skip_completed:
            return max(
                complete_matches,
                key=lambda match: (match.history_epoch, match.run_dir.stat().st_mtime),
            )

        resumable = [match for match in matches if match.checkpoint is not None]
        if not resumable:
            return None
        return max(
            resumable,
            key=lambda match: (match.checkpoint_epoch, match.run_dir.stat().st_mtime),
        )

    def _serialize_model_spec(self, spec: ModelSpec) -> Dict[str, Any]:
        return {
            "name": spec.name,
            "ctor": getattr(spec.ctor, "__name__", repr(spec.ctor)),
            "args": _serialize(spec.args),
            "kwargs": _serialize(spec.kwargs),
            "metadata": _serialize(spec.metadata),
        }

    def _build_loss(self, spec: ComponentSpec) -> Callable[..., Any]:
        return spec.build(LOSS_REGISTRY)

    def _build_eval_losses(self, specs: Mapping[str, ComponentSpec]) -> Dict[str, Callable[..., Any]]:
        return {name: spec.build(LOSS_REGISTRY) for name, spec in specs.items()}

    def _build_optimizer(self, model: nn.Module, spec: ComponentSpec) -> Optimizer:
        return spec.build(OPTIMIZER_REGISTRY, model.parameters())

    def _build_scheduler(self, optimizer: Optimizer, spec: Optional[ComponentSpec]) -> Optional[Any]:
        if spec is None:
            return None
        return spec.build(SCHEDULER_REGISTRY, optimizer)

    def close(self) -> None:
        """Close file handlers owned by this experiment logger."""
        _close_logger(self._logger)

    def set_seed(self, seed: int) -> None:
        """Set the global random seed for the current experiment.

        This calls :func:`set_global_seed` from :mod:`.common` to seed
        Python's ``random`` module, NumPy and PyTorch.  It also logs the
        chosen seed via the experiment's logger.

        Parameters
        ----------
        seed : int
            A non-negative integer to use as the random seed.
        """
        set_global_seed(int(seed))
        self._logger.info(f"Global seed set to {seed}")

    def train(
            self,
            num: int,
            *,
            task_name: str = "default",
            config: Optional[TrainConfig] = None,
            seed: Optional[int] = None,
    ) -> nn.Module:
        """Train a single model on a single task.

        Parameters
        ----------
        num : int
            Index of the model in ``self.model_specs`` to train.
        task_name : str, optional
            Name of the task, by default ``"default"``.
        config : TrainConfig, optional
            Configuration object controlling the training loop.  If omitted,
            a default :class:`TrainConfig` is used.
        seed : int, optional
            If provided, set the global random seed before training and
            include the seed in the run key and output directory.  This
            facilitates running multiple independent trainings for the same
            model/task pair.  If ``None``, the global random state is left
            unchanged and the run key does not include a seed tag.

        Returns
        -------
        nn.Module
            The trained model (on CPU).
        """
        if task_name not in self.task_data:
            raise RuntimeError(f"Данные для задачи '{task_name}' не подготовлены. Сначала вызови prepare_data().")
        config = TrainConfig() if config is None else config.normalized()

        if seed is not None:
            self.set_seed(int(seed))

        bundle = self.task_data[task_name]
        if config.rebuild_model_each_train:
            model = self.model_specs[num].build().cpu()
        else:
            model = self._get_model(num)
        model = model.to(self.device)
        self.models[num] = model

        spec_name = self.model_specs[num].name if num < len(self.model_specs) else None
        model_key = self._model_key(model, spec_name)
        base_run_key = self._run_key(task_name, model_key)

        seed_tag = f"seed{seed}" if seed is not None else None
        run_key = base_run_key if seed_tag is None else f"{base_run_key}::{seed_tag}"

        if seed_tag is None:
            run_dir = self._run_dir_for(task_name, model_key)
        else:
            run_dir = self._run_dir_for(task_name, model_key) / seed_tag

        resume_checkpoint: Optional[Path] = None
        resume_history: Optional[Dict[str, List[float]]] = None
        resume_match = None
        if config.resume:
            resume_match = self._resolve_resume_match(
                task_name=task_name,
                model_key=model_key,
                seed_tag=seed_tag,
                config=config,
            )
        if resume_match is not None and resume_match.complete and config.resume_skip_completed:
            completed_model = resume_match.run_dir / "model_last.pt"
            _load_model_artifact(model, completed_model)
            self.history[run_key] = dict(resume_match.history)
            self._checkpoints[run_key] = str(completed_model)
            model = _offload_to_cpu(model, self.device)
            self.models[num] = model
            _shutdown_bundle_loaders(bundle)
            self._logger.info(
                f"[resume] skip complete task={task_name} model={model_key} seed={seed}; "
                f"epoch={resume_match.history_epoch} run_dir={resume_match.run_dir}"
            )
            return model
        if resume_match is not None and resume_match.checkpoint is not None:
            run_dir = resume_match.run_dir
            resume_checkpoint = resume_match.checkpoint
            resume_history = resume_match.history or None
            self._logger.info(
                f"[resume] continue task={task_name} model={model_key} seed={seed} "
                f"from epoch={resume_match.checkpoint_epoch} checkpoint={resume_checkpoint}"
            )
        run_dir.mkdir(parents=True, exist_ok=True)

        self._logger.info(f"=== Training task={task_name} model={model_key}  {_gpu_stats(self.device)} ===")

        optimizer = self._build_optimizer(model, config.optimizer)
        scheduler = self._build_scheduler(optimizer, config.scheduler)
        train_loss = self._build_loss(config.train_loss)
        eval_losses = self._build_eval_losses(config.eval_losses)

        history_logger = _make_logger(
            f"hist.{_safe_name(task_name)}.{_safe_name(model_key)}",
            run_dir / "history.log",
            )

        tb_writer = None
        if config.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_writer = SummaryWriter(run_dir / "tensorboard")
            except Exception as e:
                self._logger.warning(f"TensorBoard writer не создался: {e}")
                tb_writer = None

        trainer = StandaloneTrainer(
            model=model,
            device=self.device,
            data_processor=bundle.data_processor,
            logger=history_logger,
            tb_writer=tb_writer,
        )

        try:
            fit_result = trainer.fit(
                train_loader=bundle.train_loader,
                valid_loaders=bundle.valid_loaders,
                optimizer=optimizer,
                scheduler=scheduler,
                train_loss=train_loss,
                eval_losses=eval_losses,
                config=config,
                checkpoint_dir=run_dir,
                checkpoint_prefix="checkpoint",
                resume_checkpoint=resume_checkpoint,
                resume_history=resume_history,
            )
        finally:
            if tb_writer is not None:
                try:
                    tb_writer.flush()
                finally:
                    tb_writer.close()
            _shutdown_bundle_loaders(bundle)
            _close_logger(history_logger)
            model = _offload_to_cpu(model, self.device)
            self.models[num] = model
            self._logger.info(f"Model offloaded to CPU after training.  {_gpu_stats(self.device)}")

        history = dict(trainer.history)
        self.history[run_key] = history

        ckpt_path = run_dir / "model_last.pt"
        torch.save(_normalize_model_state_dict(model.state_dict()), ckpt_path)
        self._checkpoints[run_key] = str(ckpt_path)

        _save_history_csv(self, history, run_dir / "history.csv")
        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        with open(run_dir / "train_config.json", "w", encoding="utf-8") as f:
            json.dump(_serialize(config), f, ensure_ascii=False, indent=2)
        with open(run_dir / "fit_result.json", "w", encoding="utf-8") as f:
            json.dump(_serialize(fit_result), f, ensure_ascii=False, indent=2)
        serialized_spec = self._serialize_model_spec(self.model_specs[num])

        serialized_spec["parameter_count"] = _count_model_params(model)
        with open(run_dir / "model_spec.json", "w", encoding="utf-8") as f:
            json.dump(serialized_spec, f, ensure_ascii=False, indent=2)

        self._logger.info(f"Checkpoint saved → {ckpt_path}")
        self._logger.info(f"History CSV  → {run_dir / 'history.csv'}")
        self._logger.info(f"History JSON → {run_dir / 'history.json'}")
        self._logger.info(f"=== Done: task={task_name} model={model_key} ===\n")
        return model

    def train_all_models(
            self,
            *,
            task_name: str = "default",
            config: Optional[TrainConfig] = None,
            seed: Optional[int] = None,
    ) -> None:
        """Train all registered models on a single task.

        Parameters
        ----------
        task_name : str, optional
            Name of the task to train on.
        config : TrainConfig, optional
            Training configuration.  Passed through to :meth:`train`.
        seed : int, optional
            If provided, use this seed for all runs.  See :meth:`train` for
            details.
        """
        for idx in range(len(self.model_specs)):
            self._logger.info(f"\n==== Task {task_name} | Model {idx + 1}/{len(self.model_specs)} ====")
            self.train(idx, task_name=task_name, config=config, seed=seed)

    def train_all_tasks(
            self,
            *,
            num: int,
            config: Optional[TrainConfig] = None,
            seed: Optional[int] = None,
    ) -> None:
        """Train a single model on all registered tasks.

        Parameters
        ----------
        num : int
            Index of the model to train on all tasks.
        config : TrainConfig, optional
            Training configuration.
        seed : int, optional
            Seed to use for all runs.  Passed to :meth:`train`.
        """
        for task_name in self.task_specs.keys():
            self._logger.info(f"\n==== Task {task_name} ====")
            self.train(num, task_name=task_name, config=config, seed=seed)

    def train_grid(
            self,
            *,
            model_indices: Optional[Sequence[int]] = None,
            task_names: Optional[Sequence[str]] = None,
            config: Optional[TrainConfig] = None,
            seed: Optional[int] = None,
    ) -> None:
        """Train a grid of models and tasks.

        All combinations of the provided ``model_indices`` and ``task_names``
        are trained.  Optional parameters are forwarded to :meth:`train`.
        """
        model_indices = list(model_indices) if model_indices is not None else list(range(len(self.model_specs)))
        task_names = list(task_names) if task_names is not None else list(self.task_specs.keys())
        for task_name in task_names:
            for idx in model_indices:
                self._logger.info(f"\n==== Task {task_name} | Model {idx + 1}/{len(self.model_specs)} ====")
                self.train(idx, task_name=task_name, config=config, seed=seed)


    def train_multiple_seeds(
            self,
            num: int,
            *,
            task_name: str = "default",
            config: Optional[TrainConfig] = None,
            seeds: Optional[Sequence[int]] = None,
    ) -> None:
        """Train the same model on the same task for multiple random seeds.

        This is a convenience wrapper around :meth:`train` that iterates over
        a sequence of seeds.  If ``seeds`` is ``None``, the experiment's
        stored ``self.seeds`` attribute is used.  If that is also ``None``,
        a :class:`ValueError` is raised.

        Parameters
        ----------
        num : int
            Index of the model to train.
        task_name : str, optional
            Name of the task.  Defaults to ``"default"``.
        config : TrainConfig, optional
            Training configuration.
        seeds : Sequence[int], optional
            Sequence of integer seeds.  Overrides the experiment's stored
            seeds if provided.
        """
        seed_list = list(seeds) if seeds is not None else (list(self.seeds) if self.seeds is not None else None)
        if seed_list is None or len(seed_list) == 0:
            raise ValueError("train_multiple_seeds requires a non-empty list of seeds (pass seeds or set self.seeds)")
        for s in seed_list:
            self._logger.info(f"\n==== Task {task_name} | Model {num + 1}/{len(self.model_specs)} | Seed {s} ====")
            self.train(num, task_name=task_name, config=config, seed=s)

    def train_grid_multiple_seeds(
            self,
            *,
            model_indices: Optional[Sequence[int]] = None,
            task_names: Optional[Sequence[str]] = None,
            config: Optional[TrainConfig] = None,
            seeds: Optional[Sequence[int]] = None,
    ) -> None:
        """Train a grid of model/task combinations over multiple seeds.

        All combinations of the provided models, tasks and seeds are trained.
        See :meth:`train_multiple_seeds` for details.
        """
        model_indices = list(model_indices) if model_indices is not None else list(range(len(self.model_specs)))
        task_names = list(task_names) if task_names is not None else list(self.task_specs.keys())
        seed_list = list(seeds) if seeds is not None else (list(self.seeds) if self.seeds is not None else None)
        if seed_list is None or len(seed_list) == 0:
            raise ValueError("train_grid_multiple_seeds requires a non-empty list of seeds (pass seeds or set self.seeds)")
        for task_name in task_names:
            for idx in model_indices:
                for s in seed_list:
                    self._logger.info(
                        f"\n==== Task {task_name} | Model {idx + 1}/{len(self.model_specs)} | Seed {s} ===="
                    )
                    self.train(idx, task_name=task_name, config=config, seed=s)


    def load_checkpoint(self, num: int, *, task_name: str = "default") -> nn.Module:
        model = self._get_model(num).cpu()
        spec_name = self.model_specs[num].name if num < len(self.model_specs) else None
        model_key = self._model_key(model, spec_name)
        run_key = self._run_key(task_name, model_key)
        if run_key not in self._checkpoints:
            raise RuntimeError(f"Нет чекпоинта для {run_key}. Доступно: {list(self._checkpoints.keys())}")

        payload = torch.load(self._checkpoints[run_key], map_location="cpu")
        state_dict = payload["model_state_dict"] if isinstance(payload,
                                                               Mapping) and "model_state_dict" in payload else payload
        model.load_state_dict(_normalize_model_state_dict(state_dict))
        self.models[num] = model
        self._logger.info(f"Checkpoint loaded ← {self._checkpoints[run_key]}")
        return model




    @staticmethod
    def from_yaml(
            yaml_path: Union[str, Path],
            *,
            device: Union[str, torch.device] = "cpu",
            exp_name: str = "exp",
            out_dir: Union[str, Path] = "./runs",
    ) -> "Experiment":
        """Construct an Experiment from a YAML configuration file.

        The YAML file may define tasks, models, training parameters and seeds.
        A minimal example looks like this::

            tasks:
              default:
                loader_fn: my_package.data.load_dataset
                args: ["/path/to/data"]
            models:
              - ctor: my_package.models.MyModel
                args: [16, 32]
                name: "MyModel"
            train:
              epochs: 20
              optimizer:
                name: adamw
                kwargs:
                  lr: 0.001
            seeds: [0, 1, 2]

        Keys are optional; if a section is missing, sensible defaults are used.

        Parameters
        ----------
        yaml_path : str or Path
            Path to the YAML configuration file.
        device : str or torch.device, optional
            Device to run training on.  Defaults to ``"cpu"``.
        exp_name : str, optional
            Name of the experiment.  Used in directory naming.
        out_dir : str or Path, optional
            Base directory for all run outputs.

        Returns
        -------
        Experiment
            A fully initialised Experiment instance with tasks, models and
            optional default training configuration loaded from the file.  The
            loaded training configuration is stored on the returned instance
            as ``default_config`` for later use.
        """
        import yaml
        from .specs import TaskSpec, ModelSpec, ComponentSpec, TrainConfig

        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"YAML config '{yaml_path}' не найден")
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        def _parse_component(c) -> Optional[ComponentSpec]:
            if c is None:
                return None
            if isinstance(c, ComponentSpec):
                return c
            if isinstance(c, str):
                return ComponentSpec(name=c)
            if isinstance(c, Mapping):
                name = c.get("name")
                ctor = c.get("ctor")
                if isinstance(ctor, str):
                    ctor = import_from_string(ctor)
                kwargs = c.get("kwargs")
                return ComponentSpec(name=name, ctor=ctor, kwargs=kwargs)
            raise ValueError(f"Не удалось распарсить ComponentSpec из {c!r}")

        tasks_cfg = cfg.get("tasks") or cfg.get("task") or {}
        tasks: List[TaskSpec] = []
        if isinstance(tasks_cfg, Mapping):
            for name, tconf in tasks_cfg.items():
                loader_str = tconf.get("loader_fn") or tconf.get("fn") or tconf.get("loader")
                if loader_str is None:
                    raise ValueError(f"Задача '{name}' должна иметь ключ 'loader_fn'")
                loader_fn = import_from_string(loader_str) if isinstance(loader_str, str) else loader_str
                args = tconf.get("args") or []
                kwargs = tconf.get("kwargs") or None
                desc = tconf.get("description")
                tasks.append(TaskSpec(name=name, loader_fn=loader_fn, args=tuple(args), kwargs=kwargs, description=desc))
        else:
            raise ValueError("tasks должны быть маппингом 'name' -> {...}")

        models_cfg = cfg.get("models") or []
        models: List[ModelSpec] = []
        if isinstance(models_cfg, Sequence) and not isinstance(models_cfg, (str, bytes)):
            for mconf in models_cfg:
                if isinstance(mconf, str):
                    ctor = import_from_string(mconf)
                    models.append(ModelSpec(ctor=ctor))
                elif isinstance(mconf, Mapping):
                    ctor = mconf.get("ctor")
                    if isinstance(ctor, str):
                        ctor = import_from_string(ctor)
                    args = mconf.get("args") or []
                    kwargs = mconf.get("kwargs")
                    name = mconf.get("name")
                    metadata = mconf.get("metadata")
                    models.append(ModelSpec(ctor=ctor, args=tuple(args), kwargs=kwargs, name=name, metadata=metadata))
                elif isinstance(mconf, (list, tuple)):
                    if not mconf:
                        raise ValueError(f"Неверная спецификация модели: {mconf}")
                    ctor = mconf[0]
                    if isinstance(ctor, str):
                        ctor = import_from_string(ctor)
                    args = list(mconf[1:])
                    models.append(ModelSpec(ctor=ctor, args=tuple(args)))
                else:
                    raise ValueError(f"Не удалось распарсить модель: {mconf}")
        else:
            raise ValueError("models должна быть списком")

        seeds_cfg = cfg.get("seeds") or cfg.get("seed")
        if seeds_cfg is None:
            seeds_list: Optional[List[int]] = None
        elif isinstance(seeds_cfg, (list, tuple)):
            seeds_list = [int(s) for s in seeds_cfg]
        else:
            seeds_list = [int(seeds_cfg)]

        train_cfg_dict = cfg.get("train") or {}
        train_cfg = TrainConfig()
        if isinstance(train_cfg_dict, Mapping):
            for k, v in train_cfg_dict.items():
                if not hasattr(train_cfg, k):
                    continue
                if k in {"optimizer", "scheduler", "train_loss"}:
                    setattr(train_cfg, k, _parse_component(v))
                elif k == "eval_losses":
                    if isinstance(v, Mapping):
                        parsed_losses = {str(name): _parse_component(comp) for name, comp in v.items()}
                        setattr(train_cfg, k, parsed_losses)
                    else:
                        raise ValueError("eval_losses должна быть словарём")
                else:
                    setattr(train_cfg, k, v)
        train_cfg = train_cfg.normalized()

        exp = Experiment(models=models, device=device, exp_name=exp_name, out_dir=out_dir, tasks=tasks, seeds=seeds_list)
        exp.default_config = train_cfg
        return exp
