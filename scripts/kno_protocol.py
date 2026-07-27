"""Shared definitions for the two-stage KNO architecture-selection protocol."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = "${RPB_DATA_ROOT}"
RUNS_ROOT = Path("runs/kno")
CONFIG_ROOT = ROOT / "configs" / "kno"
STAGE1_CONFIG_ROOT = CONFIG_ROOT / "stage1"
STAGE2_CONFIG_ROOT = CONFIG_ROOT / "stage2"
STAGE1_MANIFEST = CONFIG_ROOT / "stage1_top2.yaml"
FINAL_MANIFEST = CONFIG_ROOT / "final_selection.yaml"

TASKS = (
    "airfoil",
    "allen_cahn",
    "cont_translation",
    "darcy",
    "disc_translation",
    "navier_stokes",
    "poisson",
    "wave",
)


@dataclass(frozen=True)
class KNOVariantSpec:
    tag: str
    kwargs: dict[str, Any]


# The three predeclared KNO architectures are screened on every task.  Their
# optimization protocol is identical; only the effective block/stage layout
# and initial integration coefficient differ.
KNO_VARIANTS: tuple[KNOVariantSpec, ...] = (
    KNOVariantSpec(
        tag="KNO-1",
        kwargs={
            "modes": 16,
            "width": 64,
            "n_layers": 8,
            "n_osc": 16,
            "osc_dim": 4,
            "micro_steps": 4,
            "gamma_init": 5.0,
            "canonical_size": [32, 32],
            "layer_steps": [1, 1, 1, 1, 1, 1, 1, 1],
            "stimulus_ema_init": 0.9,
        },
    ),
    KNOVariantSpec(
        tag="KNO-2",
        kwargs={
            "modes": 16,
            "width": 64,
            "n_layers": 6,
            "n_osc": 16,
            "osc_dim": 4,
            "micro_steps": 4,
            "gamma_init": 5.0,
            "canonical_size": [32, 32],
            "layer_steps": [2, 1, 1, 1, 1, 2],
            "stimulus_ema_init": 0.9,
        },
    ),
    KNOVariantSpec(
        tag="KNO-3",
        kwargs={
            "modes": 16,
            "width": 64,
            "n_layers": 4,
            "n_osc": 16,
            "osc_dim": 4,
            "micro_steps": 4,
            "gamma_init": 0.05,
            "canonical_size": [32, 32],
            "layer_steps": [2, 2, 2, 2],
            "stimulus_ema_init": 0.9,
        },
    ),
)
VARIANT_BY_TAG = {variant.tag: variant for variant in KNO_VARIANTS}


def train_protocol() -> dict[str, Any]:
    return {
        "epochs": 500,
        "optimizer": {
            "name": "adamw",
            "lr": 1.0e-3,
            "weight_decay": 1.0e-5,
        },
        "scheduler": {
            "name": "warmup_cosine",
            "warmup_epochs": 20,
            "max_epochs": 500,
            "eta_min": 1.0e-6,
        },
        "scheduler_step_on": "epoch",
        "train_loss": {"name": "lp", "d": 2, "p": 2},
        "eval_losses": {"l2": {"name": "lp", "d": 2, "p": 2}},
        "eval_interval": 1,
        "log_interval": 50,
        "tensorboard": True,
        "save_best": "val/l2",
        "rebuild_model_each_train": True,
        "max_grad_norm": 0.5,
        "mixed_precision": False,
        "resume": True,
    }


def _variant_mapping(spec: KNOVariantSpec) -> dict[str, Any]:
    return {
        "tag": spec.tag,
        "names": ["kno"],
        "kno_kwargs": dict(spec.kwargs),
    }


def make_config(
    *,
    task: str,
    stage: int,
    seeds: list[int],
    variants: Optional[Sequence[KNOVariantSpec]] = None,
) -> dict[str, Any]:
    if task not in TASKS:
        raise KeyError(task)
    if stage not in {1, 2}:
        raise ValueError("stage must be 1 or 2")
    selected = tuple(variants or KNO_VARIANTS)
    if not selected:
        raise ValueError("at least one KNO variant is required")
    size = 128 if task == "airfoil" else 64
    return {
        "experiment": {
            "exp_name": f"rpb_kno_s{stage}_{task}",
            "out_dir": str(RUNS_ROOT),
            "device": "auto",
            "seeds": list(seeds),
        },
        "rpb": {
            "root": DATA_ROOT,
            "datasets": [task],
            "batch_size": 8,
            "num_workers": 2,
            "persistent_workers": False,
            # Test data are evaluated only by scripts/evaluate_final.py.
            "include_test": False,
            "include_ood": False,
            "pin_memory": True,
        },
        "models": {
            "in_channels": 1,
            "out_channels": 1,
            "size": size,
            "variants": [_variant_mapping(spec) for spec in selected],
        },
        "train": train_protocol(),
        "run": {"mode": "grid_seeds", "seeds": list(seeds)},
    }


def _finite_list(value: Any) -> list[float]:
    values = value if isinstance(value, list) else [value]
    out = []
    for item in values:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _task(path: Path) -> Optional[str]:
    parts = [part.lower() for part in path.parts]
    for task in TASKS:
        if f"rpb_{task}" in parts:
            return task
    text = "/".join(parts)
    for task in sorted(TASKS, key=len, reverse=True):
        if re.search(rf"(^|[/_\-=]){re.escape(task)}($|[/_\-=])", text):
            return task
    return None


def _seed(path: Path) -> Optional[int]:
    for part in reversed(path.parts):
        match = re.fullmatch(r"seed[=_-]?(\d+)", part.lower())
        if match:
            return int(match.group(1))
    return None


def _tag(spec: dict[str, Any]) -> Optional[str]:
    metadata = spec.get("metadata") or {}
    sweep_tag = metadata.get("sweep_tag")
    if sweep_tag:
        return str(sweep_tag)
    name = str(spec.get("name") or "")
    if "__" in name:
        return name.split("__", 1)[1]
    return name or None


@dataclass(frozen=True)
class KNORun:
    task: str
    tag: str
    seed: int
    val_l2: float
    kwargs: dict[str, Any]
    run_dir: str
    checkpoint: str
    completed_epoch: int
    stage: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "tag": self.tag,
            "seed": self.seed,
            "val_l2": self.val_l2,
            "kwargs": self.kwargs,
            "run_dir": self.run_dir,
            "checkpoint": self.checkpoint,
            "completed_epoch": self.completed_epoch,
            "stage": self.stage,
        }


def collect_runs(
    runs_root: Path,
    *,
    stage: Optional[int] = None,
    min_epoch: int = 499,
) -> list[KNORun]:
    if stage is not None and stage not in {1, 2}:
        raise ValueError("stage must be 1, 2, or None")
    records: list[KNORun] = []
    for history_path in sorted(Path(runs_root).rglob("history.json")):
        run_dir = history_path.parent
        text = str(run_dir)
        detected_stage = 1 if "rpb_kno_s1_" in text else 2 if "rpb_kno_s2_" in text else None
        if detected_stage is None or (stage is not None and detected_stage != stage):
            continue
        spec_path = run_dir / "model_spec.json"
        if not spec_path.exists():
            continue
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            model_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if any(str(key).startswith("test") for key in history):
            raise RuntimeError(f"Test metric found during KNO selection: {history_path}")
        epochs = _finite_list(history.get("epoch", []))
        values = _finite_list(history.get("val/l2", []))
        if not epochs or max(epochs) < int(min_epoch) or not values:
            continue
        task = _task(run_dir)
        seed = _seed(run_dir)
        tag = _tag(model_spec)
        if task is None or seed is None or tag is None:
            continue
        checkpoint = run_dir / "checkpoint_best.pt"
        records.append(
            KNORun(
                task=task,
                tag=tag,
                seed=seed,
                val_l2=min(values),
                kwargs=dict(model_spec.get("kwargs") or {}),
                run_dir=str(run_dir.resolve()),
                checkpoint=str(checkpoint.resolve()),
                completed_epoch=int(max(epochs)),
                stage=detected_stage,
            )
        )
    return records


def collect_stage1_runs(runs_root: Path, *, min_epoch: int = 499) -> list[KNORun]:
    return collect_runs(runs_root, stage=1, min_epoch=min_epoch)


def latest_by_seed(records: Iterable[KNORun]) -> dict[int, KNORun]:
    selected: dict[int, KNORun] = {}
    for record in sorted(records, key=lambda row: row.run_dir):
        selected[record.seed] = record
    return selected


def variant_from_record(record: KNORun) -> KNOVariantSpec:
    if record.tag in VARIANT_BY_TAG:
        return VARIANT_BY_TAG[record.tag]
    kwargs = dict(record.kwargs)
    for key in ("in_channels", "out_channels", "size"):
        kwargs.pop(key, None)
    return KNOVariantSpec(record.tag, kwargs)


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


__all__ = [
    "ROOT",
    "DATA_ROOT",
    "RUNS_ROOT",
    "STAGE1_CONFIG_ROOT",
    "STAGE1_MANIFEST",
    "STAGE2_CONFIG_ROOT",
    "FINAL_MANIFEST",
    "TASKS",
    "KNO_VARIANTS",
    "VARIANT_BY_TAG",
    "KNOVariantSpec",
    "KNORun",
    "collect_runs",
    "collect_stage1_runs",
    "latest_by_seed",
    "make_config",
    "variant_from_record",
    "write_yaml",
]
