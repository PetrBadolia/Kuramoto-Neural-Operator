from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from experiments.specs import ModelSpec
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

BASELINE_NAMES = (
    "fno",
    "fno_wt",
    "fno_deq",
    "cno",
    "convfno",
    "rno",
    "deeponet",
    "unet",
    "akorn",
)
MODEL_NAMES = BASELINE_NAMES + ("kno", "kno_ablation")


def _merged(defaults: Mapping[str, Any], override: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    result = dict(defaults)
    result.update(override or {})
    return result


def make_rpb_baseline_specs(
    *,
    in_channels: int = 1,
    out_channels: int = 1,
    size: int = 64,
    names: Sequence[str] = BASELINE_NAMES,
    fno_kwargs: Optional[Mapping[str, Any]] = None,
    fno_wt_kwargs: Optional[Mapping[str, Any]] = None,
    fno_deq_kwargs: Optional[Mapping[str, Any]] = None,
    cno_kwargs: Optional[Mapping[str, Any]] = None,
    convfno_kwargs: Optional[Mapping[str, Any]] = None,
    rno_kwargs: Optional[Mapping[str, Any]] = None,
    deeponet_kwargs: Optional[Mapping[str, Any]] = None,
    unet_kwargs: Optional[Mapping[str, Any]] = None,
    akorn_kwargs: Optional[Mapping[str, Any]] = None,
    kno_kwargs: Optional[Mapping[str, Any]] = None,
    kno_ablation_kwargs: Optional[Mapping[str, Any]] = None,
) -> List[ModelSpec]:
    common = {"in_channels": in_channels, "out_channels": out_channels}
    specs = []

    for raw_name in names:
        name = str(raw_name).lower().replace("-", "_")
        if name == "fno":
            specs.append(ModelSpec(
                name="FNO",
                ctor=FNO,
                kwargs=_merged({**common, "modes": 16, "width": 64, "n_layers": 4, "padding": 8, "size": size, "include_grid": True}, fno_kwargs),
                metadata={"family": "FNO", "kind": "fno"},
            ))
        elif name == "fno_wt":
            specs.append(ModelSpec(
                name="FNO-WT",
                ctor=FNOWT,
                kwargs=_merged({**common, "modes": 12, "width": 32, "block_depth": 3, "unrolls": 4, "padding": 8, "size": size, "include_grid": True, "equilibrium_damping": 1.0}, fno_wt_kwargs),
                metadata={"family": "FNO-WT", "kind": "fno_wt"},
            ))
        elif name == "fno_deq":
            specs.append(ModelSpec(
                name="FNO-DEQ",
                ctor=FNODEQ,
                kwargs=_merged({
                    **common,
                    "modes": 12,
                    "width": 32,
                    "block_depth": 3,
                    "padding": 8,
                    "size": size,
                    "include_grid": True,
                    "equilibrium_damping": 0.5,
                    "solver": "anderson",
                    "forward_max_iter": 32,
                    "backward_max_iter": 32,
                    "forward_tol": 1e-3,
                    "backward_tol": 1e-3,
                    "solver_history": 5,
                    "pretrain_steps": 300,
                    "pretrain_unrolls": 8,
                    "gradient_mode": "phantom",
                    "phantom_tau": 0.5,
                    "phantom_steps": 1,
                }, fno_deq_kwargs),
                metadata={"family": "FNO-DEQ", "kind": "fno_deq"},
            ))
        elif name == "cno":
            specs.append(ModelSpec(
                name="CNO",
                ctor=CNO,
                kwargs=_merged({
                    **common,
                    "size": size,
                    "n_layers": 3,
                    "n_res_blocks": 3,
                    "n_res_blocks_neck": 3,
                    "channel_multiplier": 32,
                    "use_batch_norm": True,
                    "latent_lift_proj_dim": 64,
                    "add_inv": True,
                }, cno_kwargs),
                metadata={"family": "CNO", "kind": "cno"},
            ))
        elif name == "convfno":
            specs.append(ModelSpec(
                name="ConvFNO",
                ctor=ConvFNO,
                kwargs=_merged({
                    **common,
                    "modes": 32,
                    "width": 64,
                    "n_layers": 4,
                    "lifting_channels": 128,
                    "projection_channels": 128,
                    "padding": 0,
                    "size": size,
                    "include_grid": True,
                    "lsf_channels": 32,
                    "unet_base_channels": 16,
                    "resizing_scheme": 2,
                    "norm": "group_norm",
                    "use_mlp": True,
                    "skip": "linear",
                    "factorization": "Tucker",
                    "factorization_rank": 1,
                    "factorized_implementation": "factorized",
                }, convfno_kwargs),
                metadata={"family": "ConvFNO", "kind": "convfno"},
            ))
        elif name == "rno":
            specs.append(ModelSpec(
                name="RNO",
                ctor=RNO,
                kwargs=_merged({**common, "size": size, "modes": 20, "width": 128}, rno_kwargs),
                metadata={"family": "RNO", "kind": "rno"},
            ))
        elif name == "deeponet":
            specs.append(ModelSpec(
                name="DeepONet",
                ctor=DeepONet,
                kwargs=_merged({**common, "size": size, "basis": 128, "branch_width": 64, "branch_depth": 4, "trunk_width": 128, "trunk_depth": 4}, deeponet_kwargs),
                metadata={"family": "DeepONet", "kind": "deeponet"},
            ))
        elif name == "unet":
            specs.append(ModelSpec(
                name="UNet",
                ctor=UNet,
                kwargs=_merged({**common, "channels": 32}, unet_kwargs),
                metadata={"family": "UNet", "kind": "unet"},
            ))
        elif name == "akorn":
            specs.append(ModelSpec(
                name="AKOrN-Op",
                ctor=AKOrNOperator,
                kwargs=_merged({
                    **common,
                    "size": size,
                    "oscillator_dim": 4,
                    "width": 64,
                    "n_layers": 3,
                    "steps": 4,
                    "kernel_sizes": (9, 7, 5),
                    "readout_kernel": 3,
                    "readout_rank": 2,
                    "readout_norm": "batch",
                    "condition_norm": "group",
                    "gamma": 1.0,
                    "use_omega": True,
                    "init_omega": 1.0,
                    "global_omega": True,
                    "learn_omega": True,
                    "apply_projection": True,
                    "padding_mode": "zeros",
                    "fixed_eval_noise": True,
                    "eval_noise_seed": 0,
                }, akorn_kwargs),
                metadata={"family": "AKOrN", "kind": "akorn"},
            ))
        elif name == "kno":
            specs.append(ModelSpec(
                name="KNO",
                ctor=KNO,
                kwargs=_merged({
                    **common,
                    "modes": 16,
                    "width": 64,
                    "n_layers": 4,
                    "n_osc": 48,
                    "osc_dim": 4,
                    "layer_steps": (2, 2, 2, 2),
                    "micro_steps": 4,
                    "gamma_init": 0.05,
                    "canonical_size": (32, 32),
                }, kno_kwargs),
                metadata={"family": "KNO", "kind": "kno"},
            ))
        elif name == "kno_ablation":
            specs.append(ModelSpec(
                name="KNO-Ablation",
                ctor=KNOAblation,
                kwargs=_merged({
                    **common,
                    "modes": 16,
                    "width": 64,
                    "n_layers": 4,
                    "n_osc": 48,
                    "osc_dim": 4,
                    "layer_steps": (2, 2, 2, 2),
                    "micro_steps": 4,
                    "gamma_init": 0.05,
                    "canonical_size": (32, 32),
                }, kno_ablation_kwargs),
                metadata={"family": "KNO", "kind": "kno_ablation"},
            ))
        else:
            raise KeyError(f"Unknown model {raw_name!r}; available: {MODEL_NAMES}")

    return specs
