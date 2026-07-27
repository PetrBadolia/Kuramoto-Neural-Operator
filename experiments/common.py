from __future__ import annotations

import logging
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import nn

from collections.abc import Mapping

import importlib
import random
import numpy as np


try:
    from neuralop.utils import count_model_params as neuralop_count_model_params  # type: ignore[attr-defined]
except Exception:
    neuralop_count_model_params = None


def _make_logger(name: str, log_path: Union[str, Path]) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _count_model_params(model: nn.Module) -> int:
    if neuralop_count_model_params is not None:
        try:
            return int(neuralop_count_model_params(model))
        except Exception:
            pass
    return int(sum(p.numel() for p in model.parameters()))


def _to_float(x: Any) -> Optional[float]:
    try:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu()
            return float(x.item()) if x.numel() == 1 else None
        if isinstance(x, (int, float, np.number)):
            return float(x)
    except Exception:
        pass
    return None


def _gpu_stats(device: torch.device) -> str:
    if device.type != "cuda":
        return ""
    alloc = torch.cuda.memory_allocated(device) / 1e6
    reserved = torch.cuda.memory_reserved(device) / 1e6
    return f"GPU allocated={alloc:.1f} MB  reserved={reserved:.1f} MB"


def _move_to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, Mapping):
        return {k: _move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_move_to_device(v, device) for v in x)
    if isinstance(x, list):
        return [_move_to_device(v, device) for v in x]
    return x


def _maybe_to_device(module: Any, device: torch.device) -> Any:
    if module is None:
        return None
    fn = getattr(module, "to", None)
    if callable(fn):
        try:
            return fn(device)
        except Exception:
            return module
    return module


def _offload_to_cpu(model: nn.Module, device: torch.device) -> nn.Module:
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def _set_mode(module: Any, training: bool) -> None:
    if module is None:
        return
    fn = getattr(module, "train" if training else "eval", None)
    if callable(fn):
        fn()


def _infer_batch_size(batch: Any) -> int:
    if isinstance(batch, Mapping):
        for value in batch.values():
            bs = _infer_batch_size(value)
            if bs > 0:
                return bs
        return 1
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.ndim > 0 else 1
    if isinstance(batch, (tuple, list)) and batch:
        return _infer_batch_size(batch[0])
    return 1


def _safe_name(name: str) -> str:
    out = name
    for ch in "/\\ [](){}:=,":
        out = out.replace(ch, "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def _serialize(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    if callable(obj):
        return getattr(obj, "__name__", repr(obj))
    return obj


def _amp_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Неизвестный amp_dtype='{name}'.")
    return mapping[key]


def import_from_string(path: str) -> Any:
    """Import a callable or object from a dotted module path string.

    Parameters
    ----------
    path : str
        Dotted import string, e.g. ``"mypackage.mymodule.myfunc"``.

    Returns
    -------
    Any
        The imported attribute.

    Raises
    ------
    ImportError
        If the module or attribute cannot be imported.
    ValueError
        If the path does not contain at least one dot.

    Notes
    -----
    This helper is used by the Experiment class to dynamically import model
    constructors and data loader functions from YAML configuration files.
    """
    if not isinstance(path, str) or "." not in path:
        raise ValueError(f"import_from_string ожидает строку с точкой, получено: {path!r}")
    module_path, attr_name = path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    try:
        return getattr(module, attr_name)
    except AttributeError as e:
        raise ImportError(f"Не удалось импортировать '{attr_name}' из модуля '{module_path}'") from e


def set_global_seed(seed: int) -> None:
    """Set the global random seed for reproducible experiments.

    This function seeds Python's ``random`` module, NumPy and PyTorch.  If
    available, all CUDA devices are seeded as well.  It is safe to call this
    function multiple times; each call will overwrite the previous seed.

    Parameters
    ----------
    seed : int
        The seed to set.  Must be a non-negative integer.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed должен быть неотрицательным целым числом, получено: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _close_logger(logger: logging.Logger) -> None:
    """Flush, close and detach all handlers owned by a logger."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
        except Exception:
            pass
        try:
            handler.close()
        except Exception:
            pass
        try:
            logger.removeHandler(handler)
        except Exception:
            pass
