"""Shared definitions for the baseline selection protocol."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = "${RPB_DATA_ROOT}"
RUNS_ROOT = Path("runs/baselines")
CONFIG_ROOT = ROOT / "configs" / "baselines"
STAGE1_CONFIG_ROOT = CONFIG_ROOT / "stage1"
STAGE2_CONFIG_ROOT = CONFIG_ROOT / "stage2"
TOP2_MANIFEST = CONFIG_ROOT / "stage1_top2.yaml"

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
MODELS = (
    "fno",
    "fno_wt",
    "fno_deq",
    "cno",
    "convfno",
    "rno",
    "deeponet",
    "unet",
)


def train_protocol() -> dict[str, Any]:
    return {
        "epochs": 500,
        "optimizer": {"name": "adamw", "lr": 1.0e-3, "weight_decay": 1.0e-5},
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


def _variant(model: str, label: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "tag": f"{model}_{label}",
        "names": [model],
        f"{model}_kwargs": kwargs,
    }


def _padding(task: str) -> int:
    return 12 if task == "airfoil" else 8


def _high_modes(task: str) -> int:
    return 24 if task == "airfoil" else 20


def fno_variants(task: str) -> list[dict[str, Any]]:
    pad = _padding(task)
    compact_modes = 16 if task == "airfoil" else 12
    spectral_modes = _high_modes(task)
    variants = [
        _variant("fno", f"compact_m{compact_modes}_w48_l4_p{pad}", {
            "modes": compact_modes, "width": 48, "n_layers": 4, "padding": pad, "include_grid": True,
        }),
        _variant("fno", f"reference_m16_w64_l4_p{pad}", {
            "modes": 16, "width": 64, "n_layers": 4, "padding": pad, "include_grid": True,
        }),
        _variant("fno", "previous_strong_m16_w128_l5_p0", {
            "modes": 16, "width": 128, "n_layers": 5, "padding": 0, "include_grid": True,
        }),
        _variant("fno", f"spectral_m{spectral_modes}_w64_l4_p{pad}", {
            "modes": spectral_modes, "width": 64, "n_layers": 4, "padding": pad, "include_grid": True,
        }),
    ]
    if task == "airfoil":
        variants.append(_variant("fno", "airfoil_strong_m24_w96_l4_p12", {
            "modes": 24, "width": 96, "n_layers": 4, "padding": 12, "include_grid": True,
        }))
    else:
        variants.append(_variant("fno", "deep_balanced_m20_w96_l5_p0", {
            "modes": 20, "width": 96, "n_layers": 5, "padding": 0, "include_grid": True,
        }))
    return variants


def _deq_common(task: str, padding: int) -> dict[str, Any]:
    # Paper settings: Darcy uses one phantom step with tau=0.5 and 32
    # forward iterations; steady-state Navier--Stokes uses three phantom
    # steps with tau=0.8 and 16 forward iterations.  RPB Navier--Stokes is
    # not the paper's steady-state task, so the latter is a declared
    # paper-derived setting rather than a direct reproduction.
    if task == "navier_stokes":
        phantom_tau, phantom_steps, forward_max_iter = 0.8, 3, 16
    else:
        phantom_tau, phantom_steps, forward_max_iter = 0.5, 1, 32
    return {
        "padding": padding,
        "include_grid": True,
        # Keep the equilibrium map itself undamped.  ``phantom_tau`` is the
        # paper's damping parameter; damping both here and in the phantom
        # update would apply it twice.
        "equilibrium_damping": 1.0,
        "solver": "anderson",
        "forward_max_iter": forward_max_iter,
        "forward_tol": 1.0e-3,
        "solver_history": 5,
        "solver_regularization": 1.0e-4,
        "solver_beta": 1.0,
        "pretrain_steps": 300,
        "pretrain_unrolls": 8,
        "gradient_mode": "phantom",
        "phantom_tau": phantom_tau,
        "phantom_steps": phantom_steps,
    }


def fno_deq_variants(task: str) -> list[dict[str, Any]]:
    pad = _padding(task)
    alt_pad = 0 if pad else 8
    definitions = (
        ("compact", 8, 40, 3, pad),
        ("reference", 12, 32, 3, pad),
        ("spectral", 16, 24, 3, pad),
        ("shallow_wide", 16, 32, 2, pad),
        ("reference_altpad", 12, 32, 3, alt_pad),
    )
    out = []
    for label, modes, width, depth, padding in definitions:
        kwargs = _deq_common(task, padding)
        kwargs.update(modes=modes, width=width, block_depth=depth)
        pg = f"pg_t{int(kwargs['phantom_tau'] * 10):02d}_s{kwargs['phantom_steps']}"
        out.append(_variant(
            "fno_deq",
            f"{label}_m{modes}_w{width}_d{depth}_p{padding}_{pg}",
            kwargs,
        ))
    return out


def fno_wt_variants(task: str) -> list[dict[str, Any]]:
    """Finite four-step controls matched parameter-for-parameter to DEQ."""

    pad = _padding(task)
    alt_pad = 0 if pad else 8
    definitions = (
        ("compact", 8, 40, 3, pad),
        ("reference", 12, 32, 3, pad),
        ("spectral", 16, 24, 3, pad),
        ("shallow_wide", 16, 32, 2, pad),
        ("reference_altpad", 12, 32, 3, alt_pad),
    )
    return [
        _variant("fno_wt", f"{label}_m{modes}_w{width}_d{depth}_p{padding}_u4", {
            "modes": modes,
            "width": width,
            "block_depth": depth,
            "unrolls": 4,
            "padding": padding,
            "include_grid": True,
            "equilibrium_damping": 1.0,
        })
        for label, modes, width, depth, padding in definitions
    ]


CNO_PAPER_ARCHITECTURES: dict[str, tuple[int, int, int, int]] = {
    # (N_layers, N_res at intermediate levels, N_res at neck, d_e)
    # NeurIPS 2023 supplementary Table 10 / official RPB model selection.
    "poisson": (3, 4, 6, 16),
    "wave": (3, 4, 6, 48),
    "cont_translation": (3, 2, 6, 32),
    "disc_translation": (3, 5, 4, 32),
    "allen_cahn": (3, 4, 8, 48),
    "navier_stokes": (3, 1, 8, 32),
    "darcy": (3, 4, 4, 48),
    "airfoil": (4, 1, 8, 48),
}


def cno_variants(task: str) -> list[dict[str, Any]]:
    """Paper reference plus four one-axis classic-CNO architecture controls."""

    layers, blocks, neck, channels = CNO_PAPER_ARCHITECTURES[task]
    compact_channels = 32 if channels == 48 else max(16, channels // 2)
    alternate_channels = {16: 32, 32: 64, 48: 32}[channels]
    alternate_blocks = 4 if blocks <= 2 else 2
    alternate_neck = 4 if neck >= 6 else 8
    definitions = (
        ("official_rpb_reference", layers, blocks, neck, channels),
        (
            "compact",
            max(2, layers - 1),
            min(blocks, 2),
            max(4, neck - 2),
            compact_channels,
        ),
        ("width_alt", layers, blocks, neck, alternate_channels),
        ("intermediate_res_alt", layers, alternate_blocks, neck, channels),
        ("neck_res_alt", layers, blocks, alternate_neck, channels),
    )
    return [
        _variant("cno", f"classic_torch_{label}_l{n_layers}_r{n_res}_n{n_neck}_c{width}", {
            "n_layers": n_layers,
            "n_res_blocks": n_res,
            "n_res_blocks_neck": n_neck,
            "channel_multiplier": width,
            "use_batch_norm": True,
            "latent_lift_proj_dim": 64,
            "add_inv": True,
            "activation": "cno_lrelu_torch",
        })
        for label, n_layers, n_res, n_neck, width in definitions
    ]


# The appendix of Liu et al. reports four task-specific FNO backbones.  RPB
# NeuralOperator's ``n_modes`` counts the full retained band and handles
# real-FFT redundancy internally, so the paper's 48 setting remains valid on
# the 64x64 RPB grid. Poisson uses the paper's elliptic Darcy setting; Wave and
# both translations are explicitly marked transfers because the paper did not
# evaluate them. Airfoil uses the paper's compressible-flow FNO budget, while
# the adapter changes the raw data channels from that dataset's six to RPB's
# scalar field plus coordinates.
CONVFNO_PAPER_REFERENCES: dict[str, dict[str, Any]] = {
    "darcy": {"source": "darcy", "modes": 32, "lifting_ratio": 2, "projection_ratio": 2},
    "poisson": {"source": "darcy_transfer", "modes": 32, "lifting_ratio": 2, "projection_ratio": 2},
    "allen_cahn": {"source": "allen_cahn", "modes": 48, "lifting_ratio": 4, "projection_ratio": 2},
    "navier_stokes": {"source": "navier_stokes", "modes": 48, "lifting_ratio": 4, "projection_ratio": 4},
    "airfoil": {"source": "compressible_flow_transfer", "modes": 48, "lifting_ratio": 4, "projection_ratio": 4},
    "wave": {"source": "darcy_budget_transfer", "modes": 32, "lifting_ratio": 2, "projection_ratio": 2},
    "cont_translation": {"source": "darcy_budget_transfer", "modes": 32, "lifting_ratio": 2, "projection_ratio": 2},
    "disc_translation": {"source": "darcy_budget_transfer", "modes": 32, "lifting_ratio": 2, "projection_ratio": 2},
}


def convfno_variants(task: str) -> list[dict[str, Any]]:
    """Exact UNet-FNO reference plus four validation-only capacity controls."""

    reference = CONVFNO_PAPER_REFERENCES[task]
    ref_modes = int(reference["modes"])
    lift_ratio = int(reference["lifting_ratio"])
    projection_ratio = int(reference["projection_ratio"])
    source = str(reference["source"])

    definitions = (
        (f"paper_reference_{source}", ref_modes, 64, 16, 32),
        ("spectral_low", 24 if ref_modes <= 32 else 32, 64, 16, 32),
        ("fno_compact", 24 if ref_modes <= 32 else 32, 48, 16, 32),
        ("fno_wide", ref_modes, 80, 16, 32),
        ("local_wide", ref_modes, 64, 24, 48),
    )
    variants = []
    for label, modes, width, unet_base, lsf_channels in definitions:
        kwargs = {
            "modes": modes,
            "width": width,
            "n_layers": 4,
            "lifting_channels": lift_ratio * width,
            "projection_channels": projection_ratio * width,
            "padding": 0,
            "include_grid": True,
            "lsf_channels": lsf_channels,
            "unet_base_channels": unet_base,
            # Scheme 2 retains the original-resolution field.  Scheme 1 is a
            # weight-compatible evaluation option and need not duplicate a
            # training candidate because both are identical at train size.
            "resizing_scheme": 2,
            "interpolation_mode": "bicubic",
            "norm": "group_norm",
            "use_mlp": True,
            "skip": "linear",
            "factorization": "Tucker",
            # Keep this YAML value an integer. Float 1.0 can request full
            # relative rank in modern NeuralOperator/tltorch releases.
            "factorization_rank": 1,
            "factorized_implementation": "factorized",
        }
        variants.append(_variant(
            "convfno",
            f"{label}_m{modes}_w{width}_ub{unet_base}_lsf{lsf_channels}_r1_s2",
            kwargs,
        ))
    return variants


def rno_variants(task: str) -> list[dict[str, Any]]:
    spectral_modes = 24 if task != "airfoil" else 28
    definitions = (
        ("compact", 12, 64),
        ("mid", 16, 96),
        ("reference", 20, 128),
        ("spectral", spectral_modes, 128),
        ("wide", 20, 160),
    )
    return [
        _variant("rno", f"{label}_m{modes}_w{width}", {"modes": modes, "width": width})
        for label, modes, width in definitions
    ]


def deeponet_variants(task: str) -> list[dict[str, Any]]:
    del task
    definitions = (
        ("compact", 64, 32, 3, 64, 3, "tanh"),
        ("reference", 128, 64, 4, 128, 4, "tanh"),
        ("wide_basis", 256, 64, 4, 128, 4, "tanh"),
        ("wide_hidden", 128, 128, 4, 128, 4, "tanh"),
        ("reference_relu", 128, 64, 4, 128, 4, "relu"),
    )
    return [
        _variant("deeponet", f"official_{label}_b{basis}_bw{bw}_bd{bd}_tw{tw}_td{td}_{act}", {
            "basis": basis,
            "branch_width": bw,
            "branch_depth": bd,
            "trunk_width": tw,
            "trunk_depth": td,
            "activation": act,
            "kernel_initializer": "Glorot normal",
            "sensor_interpolation": "bilinear",
        })
        for label, basis, bw, bd, tw, td, act in definitions
    ]


def unet_variants(task: str) -> list[dict[str, Any]]:
    del task
    return [
        _variant("unet", f"pdebench_c{channels}", {"channels": channels, "pad_mode": "replicate"})
        for channels in (12, 16, 24, 32, 40)
    ]


VARIANT_BUILDERS = {
    "fno": fno_variants,
    "fno_wt": fno_wt_variants,
    "fno_deq": fno_deq_variants,
    "cno": cno_variants,
    "convfno": convfno_variants,
    "rno": rno_variants,
    "deeponet": deeponet_variants,
    "unet": unet_variants,
}


def architecture_variants(task: str, model: str) -> list[dict[str, Any]]:
    if task not in TASKS:
        raise KeyError(task)
    if model not in MODELS:
        raise KeyError(model)
    variants = VARIANT_BUILDERS[model](task)
    if len(variants) != 5:
        raise AssertionError(f"{task}/{model}: expected five candidates, got {len(variants)}")
    tags = [str(v["tag"]) for v in variants]
    if len(set(tags)) != len(tags):
        raise AssertionError(f"{task}/{model}: duplicate candidate tags")
    return variants


def make_config(*, task: str, model: str, variants: list[dict[str, Any]], stage: int, seeds: list[int]) -> dict[str, Any]:
    if stage not in {1, 2}:
        raise ValueError("stage must be 1 or 2")
    size = 128 if task == "airfoil" else 64
    return {
        "experiment": {
            "exp_name": f"rpb_baselines_s{stage}_{task}_{model}",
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
            "include_test": False,
            "include_ood": False,
        },
        "models": {
            "in_channels": 1,
            "out_channels": 1,
            "size": size,
            "variants": variants,
        },
        "train": train_protocol(),
        "run": {"mode": "grid_seeds", "seeds": list(seeds)},
    }


def stripped_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    for key in ("in_channels", "out_channels", "size"):
        out.pop(key, None)
    return out


def variant_from_record(record: "RunRecord") -> dict[str, Any]:
    return _variant(record.model, record.tag.removeprefix(record.model + "_"), stripped_kwargs(record.kwargs))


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


def _model(spec: dict[str, Any]) -> Optional[str]:
    metadata = spec.get("metadata") or {}
    kind = str(metadata.get("kind", "")).lower()
    kind_map = {
        "fno": "fno",
        "fno_wt": "fno_wt",
        "fno_deq": "fno_deq",
        "cno": "cno",
        "convfno": "convfno",
        "riesz_neural_operator": "rno",
        "deeponet_cartesian_prod": "deeponet",
        "unet2d": "unet",
    }
    if kind in kind_map:
        return kind_map[kind]
    text = f"{spec.get('name', '')}/{spec.get('ctor', '')}".lower()
    checks = (
        ("fno_deq", ("fno-deq", "fno_deq", "fnodeq")),
        ("fno_wt", ("fno-wt", "fno_wt", "fnowt")),
        ("convfno", ("convfno", "conv_fno")),
        ("deeponet", ("deeponet", "deep_onet")),
        ("unet", ("unet", "u-net")),
        ("rno", ("rno", "riesz")),
        ("cno", ("cno",)),
        ("fno", ("fno",)),
    )
    for family, tokens in checks:
        if any(token in text for token in tokens):
            return family
    return None


def _seed(path: Path) -> Optional[int]:
    for part in reversed(path.parts):
        match = re.fullmatch(r"seed[=_-]?(\d+)", part.lower())
        if match:
            return int(match.group(1))
    return None


@dataclass(frozen=True)
class RunRecord:
    task: str
    model: str
    tag: str
    seed: int
    val_l2: float
    kwargs: dict[str, Any]
    run_dir: str
    checkpoint: str
    completed_epoch: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "model": self.model,
            "tag": self.tag,
            "seed": self.seed,
            "val_l2": self.val_l2,
            "kwargs": self.kwargs,
            "run_dir": self.run_dir,
            "checkpoint": self.checkpoint,
            "completed_epoch": self.completed_epoch,
        }


def collect_runs(runs_root: Path, *, stage: int, min_epoch: int = 499) -> list[RunRecord]:
    marker = f"rpb_baselines_s{int(stage)}_"
    records = []
    for history_path in sorted(Path(runs_root).rglob("history.json")):
        run_dir = history_path.parent
        if marker not in str(run_dir):
            continue
        spec_path = run_dir / "model_spec.json"
        if not spec_path.exists():
            continue
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        epochs = _finite_list(history.get("epoch", []))
        values = _finite_list(history.get("val/l2", []))
        if not epochs or max(epochs) < int(min_epoch) or not values:
            continue
        if any(str(key).startswith("test") for key in history):
            raise RuntimeError(f"Test metric found during selection: {history_path}")
        task = _task(run_dir)
        model = _model(spec)
        seed = _seed(run_dir)
        if task is None or model is None or seed is None:
            continue
        metadata = spec.get("metadata") or {}
        name = str(spec.get("name") or model)
        tag = str(metadata.get("sweep_tag") or (name.split("__", 1)[1] if "__" in name else name))
        records.append(RunRecord(
            task=task,
            model=model,
            tag=tag,
            seed=seed,
            val_l2=min(values),
            kwargs=dict(spec.get("kwargs") or {}),
            run_dir=str(run_dir.resolve()),
            checkpoint=str((run_dir / "checkpoint_best.pt").resolve()),
            completed_epoch=int(max(epochs)),
        ))
    return records


def latest_by_seed(records: Iterable[RunRecord]) -> dict[int, RunRecord]:
    """Resolve reruns deterministically to the lexicographically latest path."""
    selected: dict[int, RunRecord] = {}
    for record in sorted(records, key=lambda row: row.run_dir):
        selected[record.seed] = record
    return selected


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


__all__ = [
    "MODELS", "ROOT", "RUNS_ROOT", "STAGE1_CONFIG_ROOT",
    "STAGE2_CONFIG_ROOT", "TASKS", "TOP2_MANIFEST", "RunRecord",
    "architecture_variants", "collect_runs", "latest_by_seed", "make_config",
    "variant_from_record", "write_yaml",
]
