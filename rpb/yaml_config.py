from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import yaml

from experiments.experiment import Experiment
from experiments.specs import ComponentSpec, ModelSpec, TrainConfig
from rpb.baselines import make_rpb_baseline_specs
from rpb.data import make_rpb_task_specs

_CONFIG_KEYS = {"experiment", "rpb", "models", "train", "run"}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise TypeError("YAML root must be a mapping")
    return dict(data)


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Section {name!r} must be a mapping")
    return dict(value)


def _tuple(value: Any) -> Tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _tag(value: Any, default: str) -> str:
    text = str(value or default).strip().replace("/", "__")
    text = "".join(char if char.isalnum() or char in "_-." else "_" for char in text)
    return text.strip("_") or default


def _component(value: Any, allow_none: bool = False) -> Optional[ComponentSpec]:
    if value is None:
        if allow_none:
            return None
        raise TypeError("Component cannot be null")
    if isinstance(value, ComponentSpec):
        return value
    if isinstance(value, str):
        return ComponentSpec(name=value)
    if not isinstance(value, Mapping):
        raise TypeError("Component must be a string or mapping")
    raw = dict(value)
    name = raw.pop("name", None)
    kwargs = raw.pop("kwargs", {})
    if not isinstance(kwargs, Mapping):
        raise TypeError("Component kwargs must be a mapping")
    return ComponentSpec(name=name, kwargs={**dict(kwargs), **raw})


def train_config_from_mapping(config: Mapping[str, Any]) -> TrainConfig:
    raw = dict(config)
    allowed = {field.name for field in fields(TrainConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise KeyError(f"Unknown TrainConfig fields: {unknown}")

    parsed = {}
    for key, value in raw.items():
        if key in {"optimizer", "scheduler", "train_loss"}:
            parsed[key] = _component(value, allow_none=key == "scheduler")
        elif key == "eval_losses":
            if not isinstance(value, Mapping):
                raise TypeError("eval_losses must be a mapping")
            parsed[key] = {str(name): _component(spec) for name, spec in value.items()}
        else:
            parsed[key] = value
    return TrainConfig(**parsed).normalized()


def train_config_from_yaml(path: str | Path) -> TrainConfig:
    return train_config_from_mapping(_mapping(load_yaml(path).get("train"), "train"))


def _task_specs(config: Mapping[str, Any]):
    raw = dict(config)
    if "datasets" in raw:
        raw["datasets"] = _tuple(raw["datasets"])
    return make_rpb_task_specs(**raw)


def _tagged(spec: ModelSpec, tag: str) -> ModelSpec:
    metadata = dict(spec.metadata or {})
    metadata["sweep_tag"] = tag
    return replace(spec, name=f"{spec.name}__{tag}", metadata=metadata)


def _model_specs(config: Mapping[str, Any]) -> List[ModelSpec]:
    raw = dict(config)
    variants = raw.pop("variants", None)

    def build(mapping: Mapping[str, Any], tag: Optional[str] = None) -> List[ModelSpec]:
        local = dict(mapping)
        if "names" in local:
            local["names"] = _tuple(local["names"])
        specs = make_rpb_baseline_specs(**local)
        return [_tagged(spec, tag) for spec in specs] if tag else specs

    if variants is None:
        return build(raw)
    if not isinstance(variants, list):
        raise TypeError("models.variants must be a list")

    specs = []
    for index, variant in enumerate(variants):
        if not isinstance(variant, Mapping):
            raise TypeError(f"models.variants[{index}] must be a mapping")
        item = dict(variant)
        tag = _tag(item.pop("tag", None), f"model{index}")
        specs.extend(build(_merge(raw, item), tag))
    return specs


def _device(value: Any) -> str:
    if value is None or str(value).lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(value)


def build_experiment_from_mapping(config: Mapping[str, Any]) -> tuple[Experiment, TrainConfig, Dict[str, Any]]:
    top = dict(config)
    unknown = sorted(set(top) - _CONFIG_KEYS)
    if unknown:
        raise KeyError(f"Unknown top-level sections: {unknown}")

    experiment_config = _mapping(top.get("experiment"), "experiment")
    rpb_config = _mapping(top.get("rpb"), "rpb")
    model_config = _mapping(top.get("models"), "models")
    run_config = _mapping(top.get("run"), "run")
    if "root" not in rpb_config:
        raise KeyError("rpb.root is required")

    experiment = Experiment(
        models=_model_specs(model_config),
        tasks=_task_specs(rpb_config),
        device=_device(experiment_config.pop("device", "auto")),
        exp_name=str(experiment_config.pop("exp_name", "rpb")),
        out_dir=str(experiment_config.pop("out_dir", "runs")),
        seeds=experiment_config.pop("seeds", None),
    )
    if experiment_config:
        raise KeyError(f"Unknown experiment fields: {sorted(experiment_config)}")
    return experiment, train_config_from_mapping(_mapping(top.get("train"), "train")), run_config


def build_experiment_from_yaml(path: str | Path) -> tuple[Experiment, TrainConfig, Dict[str, Any]]:
    return build_experiment_from_mapping(load_yaml(path))


def _run(experiment: Experiment, config: TrainConfig, run: Mapping[str, Any]) -> None:
    mode = str(run.get("mode", "grid"))
    if mode == "grid":
        experiment.train_grid(
            model_indices=run.get("model_indices"),
            task_names=run.get("task_names"),
            config=config,
            seed=run.get("seed"),
        )
    elif mode == "grid_seeds":
        experiment.train_grid_multiple_seeds(
            model_indices=run.get("model_indices"),
            task_names=run.get("task_names"),
            config=config,
            seeds=run.get("seeds"),
        )
    elif mode == "single":
        experiment.train(
            int(run.get("model_index", 0)),
            task_name=str(run.get("task_name", "default")),
            config=config,
            seed=run.get("seed"),
        )
    else:
        raise ValueError("run.mode must be grid, grid_seeds, or single")


def run_experiment_from_mapping(config: Mapping[str, Any]) -> Experiment:
    experiment, train_config, run = build_experiment_from_mapping(config)
    experiment.create_models()
    experiment.prepare_data(task_names=run.get("prepare_task_names"))
    _run(experiment, train_config, run)
    return experiment


def run_experiment_from_yaml(path: str | Path, *, resume: Optional[bool] = None) -> Experiment:
    config = load_yaml(path)
    if resume is not None:
        train = _mapping(config.get("train"), "train")
        train["resume"] = bool(resume)
        config["train"] = train
    return run_experiment_from_mapping(config)
