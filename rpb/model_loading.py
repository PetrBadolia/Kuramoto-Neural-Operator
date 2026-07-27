"""Model-spec and checkpoint loading shared by evaluation and analysis scripts."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from models import (
    AKOrNOperator,
    CNO,
    ConvFNO,
    DeepONet,
    FNO,
    FNODEQ,
    FNOWT,
    KNO,
    KNOAblation,
    RNO,
    UNet,
)


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


def read_json(path: str | Path) -> dict[str, Any]:
    resolved = expand_path(path)
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON mapping in {resolved}")
    return value


def model_output(value: Any) -> torch.Tensor:
    if isinstance(value, Mapping):
        for key in ("pred", "out", "prediction", "y"):
            if key in value and torch.is_tensor(value[key]):
                return value[key]
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]):
        return value[0]
    if torch.is_tensor(value):
        return value
    raise TypeError(f"Cannot extract a prediction tensor from {type(value).__name__}")


def _normalise_state_dict(state: Any) -> Mapping[str, Any]:
    if isinstance(state, Mapping) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, Mapping):
        raise TypeError("Checkpoint does not contain a state mapping")
    if "_metadata" not in state:
        return state
    metadata_item = state.get("_metadata")
    metadata_attr = getattr(state, "_metadata", None)
    clean = OrderedDict((key, value) for key, value in state.items() if key != "_metadata")
    metadata = metadata_attr if isinstance(metadata_attr, Mapping) else metadata_item
    if isinstance(metadata, Mapping):
        clean._metadata = dict(metadata)
    return clean


def load_state(model: torch.nn.Module, checkpoint: str | Path, device: torch.device) -> None:
    path = expand_path(checkpoint)
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    state = _normalise_state_dict(payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"State dict is incompatible with {type(model).__name__}: "
            f"missing={list(missing)}, unexpected={list(unexpected)}"
        )


def _kind(spec: Mapping[str, Any]) -> str:
    metadata = spec.get("metadata") or {}
    kind = str(metadata.get("kind") or "").strip().lower().replace("-", "_")
    if kind:
        aliases = {
            "riesz_neural_operator": "rno",
            "deeponet_cartesian_prod": "deeponet",
            "unet2d": "unet",
            "akorn_operator": "akorn",
        }
        return aliases.get(kind, kind)
    text = " ".join(str(spec.get(key, "")) for key in ("name", "ctor")).lower()
    for token, result in (
        ("kno-ablation", "kno_ablation"),
        ("kno_ablation", "kno_ablation"),
        ("fno-deq", "fno_deq"),
        ("fnodeq", "fno_deq"),
        ("fno-wt", "fno_wt"),
        ("fnowt", "fno_wt"),
        ("convfno", "convfno"),
        ("deeponet", "deeponet"),
        ("akorn", "akorn"),
        ("unet", "unet"),
        ("cno", "cno"),
        ("rno", "rno"),
        ("kno", "kno"),
        ("fno", "fno"),
    ):
        if token in text:
            return result
    raise KeyError(f"Cannot infer model kind from spec: {dict(spec)}")


def _clean_kno_kwargs(kwargs: Mapping[str, Any], *, trace: bool) -> dict[str, Any]:
    cleaned = dict(kwargs)
    for key in (
        "size",
        "add_coords",
        "fourier_features",
        "project_rhs",
        "renormalize_state",
        "use_stimulus_encoder",
        "use_stimulus_readout",
        "omega_mode",
    ):
        cleaned.pop(key, None)
    if trace:
        cleaned.setdefault("backend", "kuramoto")
        cleaned.setdefault("geometry", "projected_retracted")
        cleaned.setdefault("use_local", True)
        cleaned.setdefault("use_stimulus", True)
        cleaned.setdefault("use_omega", False)
    return cleaned


_CONSTRUCTORS = {
    "fno": FNO,
    "fno_wt": FNOWT,
    "fno_deq": FNODEQ,
    "cno": CNO,
    "convfno": ConvFNO,
    "rno": RNO,
    "deeponet": DeepONet,
    "unet": UNet,
    "akorn": AKOrNOperator,
    "kno": KNO,
    "kno_ablation": KNOAblation,
}


def build_model_from_spec(spec: Mapping[str, Any], *, trace: bool = False) -> torch.nn.Module:
    kind = _kind(spec)
    args = list(spec.get("args") or [])
    kwargs = dict(spec.get("kwargs") or {})
    if kind in {"kno", "kno_ablation"}:
        kwargs = _clean_kno_kwargs(kwargs, trace=trace)
        constructor = KNOAblation if trace else _CONSTRUCTORS[kind]
    else:
        if trace:
            raise TypeError(f"Trace loading is available only for KNO, got {kind}")
        constructor = _CONSTRUCTORS[kind]
    return constructor(*args, **kwargs)


def infer_task(run_dir: str | Path) -> str:
    path = expand_path(run_dir)
    candidates = [part[4:] for part in path.parts if part.lower().startswith("rpb_")]
    if candidates:
        return candidates[-1].lower()
    return ""


def load_run_model(
    *,
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
    trace: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any], Path]:
    run_path = expand_path(run_dir)
    spec_path = run_path / "model_spec.json"
    checkpoint_path = expand_path(checkpoint) if checkpoint else run_path / "checkpoint_best.pt"
    if not spec_path.is_file():
        raise FileNotFoundError(spec_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    spec = read_json(spec_path)
    model = build_model_from_spec(spec, trace=trace)
    target_device = torch.device(device)
    load_state(model, checkpoint_path, target_device)
    return model, spec, checkpoint_path


def input_augmentation_from_spec(spec: Mapping[str, Any]) -> tuple[bool, int]:
    kwargs = dict(spec.get("kwargs") or {})
    return bool(kwargs.get("add_coords", False)), int(kwargs.get("fourier_features", 0) or 0)


__all__ = [
    "build_model_from_spec",
    "expand_path",
    "infer_task",
    "input_augmentation_from_spec",
    "load_run_model",
    "load_state",
    "model_output",
    "read_json",
]
