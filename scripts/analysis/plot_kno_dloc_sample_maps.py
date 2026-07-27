#!/usr/bin/env python3
"""Plot paper-style KNO D_loc maps for one saved IN/OUT sample.

The script consumes the raw exports produced by
``scripts/analysis/run_kno_inference_diagnostics.py``.  It does not rerun the
model.  By default it chooses the sample whose seed-averaged relative L2 error
is closest to the split median, then chooses the display checkpoint whose
error on that sample is closest to the across-seed median.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


TASK_LABELS = {
    "allen_cahn": "Allen–Cahn",
    "cont_translation": "Continuous Translation",
    "disc_translation": "Discontinuous Translation",
    "poisson": "Poisson",
    "darcy": "Darcy",
    "wave": "Wave",
    "airfoil": "Airfoil",
    "navier_stokes": "Navier–Stokes",
}

COLORS = {
    "ink": "#252A30",
    "border": "#8A9098",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runs/analysis/kno_allen_cont_inference_diagnostics"),
        help=(
            "Inference-diagnostics root containing <task>/<run_id>/"
            "{summary.json,maps_mean.npz}."
        ),
    )
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--split",
        default="test",
        help="Expected split recorded in summary.json (usually test or test_ood).",
    )
    parser.add_argument(
        "--sample-index",
        default="auto",
        help=(
            "Dataset sample_index to display, or 'auto'. Auto selection uses "
            "--error-quantile and is based only on prediction error."
        ),
    )
    parser.add_argument(
        "--error-quantile",
        type=float,
        default=0.5,
        help="Error quantile used by --sample-index auto; 0.5 selects a median-error sample.",
    )
    parser.add_argument(
        "--display-seed",
        default="auto",
        help="model_seed to display, or 'auto' for the seed-median checkpoint.",
    )
    parser.add_argument(
        "--runs-manifest",
        type=Path,
        default=None,
        help=(
            "Optional resolved_runs.json. If omitted, <root>/resolved_runs.json "
            "is used when present."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <root>/analysis/figures/in_sample_maps.",
    )
    parser.add_argument("--field-channel", type=int, default=0)
    parser.add_argument("--contour-level", type=float, default=0.5)
    parser.add_argument(
        "--dloc-vmax",
        type=float,
        default=1.15,
        help="Shared linear upper limit for all D_loc states.",
    )
    parser.add_argument(
        "--delta-limit",
        type=float,
        default=0.0,
        help=(
            "Symmetric limit for blockwise changes. Values <= 0 use the 99.5th "
            "percentile with the OOD-figure-compatible floor --delta-limit-floor."
        ),
    )
    parser.add_argument(
        "--delta-limit-floor",
        type=float,
        default=0.6,
        help="Floor for an automatically selected symmetric delta limit.",
    )
    parser.add_argument("--delta-linthresh", type=float, default=0.03)
    parser.add_argument("--normalisation-quantile", type=float, default=0.99)
    parser.add_argument("--dpi", type=int, default=320)
    return parser.parse_args()


def _canonical_task(value: str) -> str:
    aliases = {
        "allen-cahn": "allen_cahn",
        "allencahn": "allen_cahn",
        "continuous_translation": "cont_translation",
        "continuous-translation": "cont_translation",
        "discontinuous_translation": "disc_translation",
        "discontinuous-translation": "disc_translation",
        "ns": "navier_stokes",
    }
    key = value.strip().lower().replace(" ", "_")
    return aliases.get(key, key)


def _canonical_split(value: str) -> str:
    aliases = {"validation": "val", "test_id": "test", "ood": "test_ood"}
    key = value.strip().lower()
    return aliases.get(key, key)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _selected_run_ids(manifest: Path | None, task: str) -> set[str] | None:
    if manifest is None:
        return None
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise TypeError(f"Expected a JSON list in {manifest}")
    selected = {
        str(item["run_id"])
        for item in value
        if isinstance(item, dict)
        and _canonical_task(str(item.get("task", ""))) == task
        and item.get("run_id")
    }
    if not selected:
        raise RuntimeError(f"No runs for task={task!r} in {manifest}")
    return selected


def _discover_runs(
    root: Path,
    task: str,
    expected_split: str,
    selected_run_ids: set[str] | None,
) -> list[tuple[dict[str, Any], dict[str, np.ndarray], Path]]:
    if selected_run_ids is None:
        summary_paths = sorted((root / task).glob("*/summary.json"))
        if not summary_paths:
            summary_paths = sorted(root.rglob("summary.json"))
    else:
        summary_paths = [root / task / run_id / "summary.json" for run_id in sorted(selected_run_ids)]

    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], Path]] = []
    for summary_path in summary_paths:
        maps_path = summary_path.with_name("maps_mean.npz")
        if not summary_path.is_file() or not maps_path.is_file():
            if selected_run_ids is not None:
                raise FileNotFoundError(f"Incomplete manifest-selected export: {summary_path.parent}")
            continue
        summary = _read_json(summary_path)
        if _canonical_task(str(summary.get("task", ""))) != task:
            continue
        run_id = str(summary.get("run_id", summary_path.parent.name))
        if selected_run_ids is not None and run_id not in selected_run_ids:
            continue
        actual_split = _canonical_split(str(summary.get("split", "")))
        if actual_split != expected_split:
            raise RuntimeError(
                f"{summary_path}: expected split={expected_split!r}, got {actual_split!r}"
            )
        maps = _load_npz(maps_path)
        required = {
            "sample_index",
            "target",
            "prediction",
            "target_gradient",
            "desynchronization_signed_trajectory",
            "trajectory_step_index",
            "trajectory_macro_layer",
        }
        missing = sorted(required - set(maps))
        if missing:
            raise RuntimeError(f"{maps_path}: missing arrays {missing}")
        runs.append((summary, maps, maps_path))

    runs.sort(key=lambda item: int(item[0].get("model_seed", -1)))
    if not runs:
        raise FileNotFoundError(f"No complete exports for task={task!r} under {root}")
    return runs


def _index_positions(sample_indices: np.ndarray) -> dict[int, int]:
    values = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
    result: dict[int, int] = {}
    for position, value in enumerate(values):
        key = int(value)
        if key in result:
            raise RuntimeError(f"Duplicate sample_index={key}")
        result[key] = position
    return result


def _relative_l2_one(prediction: np.ndarray, target: np.ndarray) -> float:
    numerator = float(np.linalg.norm(np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)))
    denominator = max(float(np.linalg.norm(np.asarray(target, dtype=np.float64))), 1e-12)
    return numerator / denominator


def _sample_error_table(
    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], Path]],
) -> tuple[np.ndarray, np.ndarray, list[dict[int, int]]]:
    positions = [_index_positions(maps["sample_index"]) for _, maps, _ in runs]
    common = set(positions[0])
    for mapping in positions[1:]:
        common.intersection_update(mapping)
    if not common:
        raise RuntimeError("The selected checkpoints have no common sample_index values")
    sample_ids = np.asarray(sorted(common), dtype=np.int64)
    errors = np.empty((len(runs), len(sample_ids)), dtype=np.float64)
    for run_index, (_, maps, _) in enumerate(runs):
        for sample_position, sample_id in enumerate(sample_ids):
            position = positions[run_index][int(sample_id)]
            errors[run_index, sample_position] = _relative_l2_one(
                maps["prediction"][position], maps["target"][position]
            )
    return sample_ids, errors, positions


def _choose_sample(
    sample_argument: str,
    quantile: float,
    sample_ids: np.ndarray,
    errors: np.ndarray,
) -> tuple[int, str, float]:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("--error-quantile must lie in [0,1]")
    seed_mean = errors.mean(axis=0)
    if sample_argument.strip().lower() != "auto":
        sample_id = int(sample_argument)
        matches = np.flatnonzero(sample_ids == sample_id)
        if len(matches) != 1:
            raise ValueError(
                f"sample_index={sample_id} is unavailable; valid range/list has "
                f"{len(sample_ids)} common samples, from {sample_ids.min()} to {sample_ids.max()}"
            )
        value = float(seed_mean[int(matches[0])])
        return sample_id, "explicit", value
    target_error = float(np.quantile(seed_mean, quantile))
    selected_position = int(np.argmin(np.abs(seed_mean - target_error)))
    return int(sample_ids[selected_position]), f"closest to q={quantile:g} seed-mean relative L2", float(seed_mean[selected_position])


def _choose_seed(
    seed_argument: str,
    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], Path]],
    errors: np.ndarray,
    sample_position: int,
) -> int:
    seeds = np.asarray([int(summary.get("model_seed", -1)) for summary, _, _ in runs], dtype=np.int64)
    if seed_argument.strip().lower() != "auto":
        requested = int(seed_argument)
        matches = np.flatnonzero(seeds == requested)
        if len(matches) != 1:
            raise ValueError(f"model_seed={requested} is unavailable; available seeds: {seeds.tolist()}")
        return int(matches[0])
    values = errors[:, sample_position]
    median = float(np.median(values))
    return int(np.argmin(np.abs(values - median)))


def _squeeze_field(values: np.ndarray, position: int, channel: int) -> np.ndarray:
    field = np.asarray(values[position])
    if field.ndim == 2:
        return field.astype(np.float64)
    if field.ndim == 3:
        if not 0 <= channel < field.shape[0]:
            raise IndexError(f"field channel {channel} outside [0,{field.shape[0]})")
        return np.asarray(field[channel], dtype=np.float64)
    raise ValueError(f"Expected sample field [H,W] or [C,H,W], got {field.shape}")


def _resize_mean(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(values, dtype=np.float64)
    if image.shape == shape:
        return image
    in_h, in_w = image.shape
    out_h, out_w = shape
    if in_h % out_h == 0 and in_w % out_w == 0:
        fh, fw = in_h // out_h, in_w // out_w
        return image.reshape(out_h, fh, out_w, fw).mean(axis=(1, 3))
    # Dependency-free bilinear resize for uncommon non-integer ratios.
    y_old = np.arange(in_h, dtype=np.float64)
    x_old = np.arange(in_w, dtype=np.float64)
    y_new = np.linspace(0.0, in_h - 1.0, out_h)
    x_new = np.linspace(0.0, in_w - 1.0, out_w)
    horizontal = np.stack([np.interp(x_new, x_old, row) for row in image], axis=0)
    return np.stack([np.interp(y_new, y_old, horizontal[:, column]) for column in range(out_w)], axis=1)


def _block_endpoints(maps: dict[str, np.ndarray]) -> list[int]:
    macro = np.asarray(maps["trajectory_macro_layer"], dtype=np.int64)
    steps = np.asarray(maps["trajectory_step_index"], dtype=np.int64)
    if macro.ndim != 1 or steps.ndim != 1 or len(macro) != len(steps):
        raise ValueError("Invalid trajectory metadata")
    zero_candidates = np.flatnonzero(steps == 0)
    initialization = int(zero_candidates[0]) if len(zero_candidates) else 0
    endpoints = [initialization]
    layers = sorted(set(int(value) for value in macro if value >= 0))
    for layer in layers:
        candidates = np.flatnonzero(macro == layer)
        endpoints.append(int(candidates[-1]))
    if len(endpoints) < 2:
        raise RuntimeError("No block endpoints found in trajectory metadata")
    return endpoints


def _normalise_by_quantile(values: np.ndarray, quantile: float) -> tuple[np.ndarray, float]:
    if not 0.0 < quantile <= 1.0:
        raise ValueError("--normalisation-quantile must lie in (0,1]")
    finite = np.asarray(values, dtype=np.float64)
    scale = max(float(np.quantile(finite, quantile)), 1e-12)
    return np.clip(finite / scale, 0.0, 1.0), scale


def _format_image_axis(ax: plt.Axes, title: str, title_size: float) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=title_size, pad=2.8, linespacing=0.95)
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])
        spine.set_linewidth(0.42)


def _draw_target_contour(ax: plt.Axes, target: np.ndarray, level: float) -> None:
    if not float(np.min(target)) < level < float(np.max(target)):
        return
    ax.contour(
        target,
        levels=[level],
        colors=[(0.02, 0.02, 0.02, 0.72)],
        linewidths=0.85,
        origin="lower",
    )
    ax.contour(
        target,
        levels=[level],
        colors=[(1.0, 1.0, 1.0, 0.92)],
        linewidths=0.38,
        origin="lower",
    )


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _prepare_example(
    summary: dict[str, Any],
    maps: dict[str, np.ndarray],
    position: int,
    field_channel: int,
) -> dict[str, Any]:
    trajectory = np.asarray(maps["desynchronization_signed_trajectory"], dtype=np.float64)[:, position]
    if trajectory.ndim != 3:
        raise ValueError(f"Expected D_loc trajectory [T,H,W], got {trajectory.shape}")
    dloc_shape = tuple(int(value) for value in trajectory.shape[-2:])
    target = _squeeze_field(maps["target"], position, field_channel)
    prediction = _squeeze_field(maps["prediction"], position, field_channel)
    error_key = "absolute_error_q0_mean" if "absolute_error_q0_mean" in maps else "absolute_error"
    error = _squeeze_field(maps[error_key], position, field_channel)
    gradient = _squeeze_field(maps["target_gradient"], position, field_channel)
    target_dloc = _resize_mean(target, dloc_shape)
    return {
        "summary": summary,
        "target": target,
        "prediction": prediction,
        "error": error,
        "gradient": gradient,
        "target_dloc": target_dloc,
        "trajectory": trajectory,
        "step_index": np.asarray(maps["trajectory_step_index"], dtype=np.int64),
        "macro_layer": np.asarray(maps["trajectory_macro_layer"], dtype=np.int64),
        "endpoints": _block_endpoints(maps),
    }


def _save_figure(figure: plt.Figure, pdf_path: Path, png_path: Path, dpi: int) -> None:
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_spatial_evolution(
    example: dict[str, Any],
    task: str,
    split_label: str,
    sample_id: int,
    seed: int,
    output_stem: Path,
    dloc_vmax: float,
    contour_level: float,
    normalisation_quantile: float,
    dpi: int,
) -> None:
    endpoints = list(example["endpoints"])
    trajectory = np.asarray(example["trajectory"])
    steps = np.asarray(example["step_index"])
    n_columns = len(endpoints) + 2
    figure_width = max(7.15, 0.67 * n_columns)
    figure = plt.figure(figsize=(figure_width, 1.82))
    grid = figure.add_gridspec(
        1,
        n_columns,
        left=0.02,
        right=0.995,
        bottom=0.27,
        top=0.75,
        wspace=0.07,
    )
    title_size = 6.4 if n_columns <= 8 else 5.7

    target = np.asarray(example["target"])
    target_ax = figure.add_subplot(grid[0, 0])
    target_ax.imshow(target, cmap="cividis", origin="lower", interpolation="nearest")
    _format_image_axis(target_ax, r"Target $u$", title_size)

    dloc_artist = None
    target_dloc = np.asarray(example["target_dloc"])
    for column, endpoint in enumerate(endpoints, start=1):
        ax = figure.add_subplot(grid[0, column])
        dloc_artist = ax.imshow(
            trajectory[endpoint],
            cmap="magma",
            vmin=0.0,
            vmax=dloc_vmax,
            origin="lower",
            interpolation="nearest",
        )
        _draw_target_contour(ax, target_dloc, contour_level)
        if column == 1:
            title = "Initialization\n" + rf"$r={int(steps[endpoint])}$"
        else:
            title = rf"$B_{{{column - 1}}}$ output" + "\n" + rf"$r={int(steps[endpoint])}$"
        _format_image_axis(ax, title, title_size)

    error_ax = figure.add_subplot(grid[0, -1])
    error_display, _ = _normalise_by_quantile(np.asarray(example["error"]), normalisation_quantile)
    error_ax.imshow(error_display, cmap="magma", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
    _format_image_axis(error_ax, rf"Error $E/Q_{{{normalisation_quantile:.2f}}}(E)$", title_size)

    if dloc_artist is None:
        raise RuntimeError("No D_loc maps were plotted")
    colorbar_axis = figure.add_axes([0.28, 0.095, 0.44, 0.045])
    colorbar = figure.colorbar(dloc_artist, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label(r"Local incoherence $D_{\mathrm{loc}}$ (shared linear scale)", fontsize=7.0, labelpad=1.5)
    colorbar.ax.tick_params(labelsize=6.2, length=2.0, pad=1.0)
    colorbar.outline.set_linewidth(0.45)
    figure.suptitle(
        f"{TASK_LABELS.get(task, task)} — {split_label} (seed {seed}, sample {sample_id})",
        y=0.955,
        fontsize=9.0,
        fontweight="semibold",
        color=COLORS["ink"],
    )
    _save_figure(figure, output_stem.with_suffix(".pdf"), output_stem.with_suffix(".png"), dpi)


def _delta_ticks(limit: float, linthresh: float) -> list[float]:
    canonical = [-limit, -0.3, -0.1, -linthresh, 0.0, linthresh, 0.1, 0.3, limit]
    clipped = [value for value in canonical if -limit <= value <= limit]
    result: list[float] = []
    for value in clipped:
        if not result or abs(value - result[-1]) > 1e-12:
            result.append(value)
    return result


def _plot_blockwise_changes(
    example: dict[str, Any],
    task: str,
    split_label: str,
    sample_id: int,
    seed: int,
    output_stem: Path,
    contour_level: float,
    normalisation_quantile: float,
    requested_delta_limit: float,
    delta_limit_floor: float,
    delta_linthresh: float,
    dpi: int,
) -> float:
    endpoints = list(example["endpoints"])
    trajectory = np.asarray(example["trajectory"])
    steps = np.asarray(example["step_index"])
    previous = endpoints[:-1]
    current = endpoints[1:]
    deltas = [trajectory[right] - trajectory[left] for left, right in zip(previous, current)]
    absolute = np.concatenate([np.abs(values).reshape(-1) for values in deltas])
    if requested_delta_limit > 0:
        delta_limit = float(requested_delta_limit)
    else:
        delta_limit = max(float(np.quantile(absolute, 0.995)), float(delta_limit_floor), 1e-6)
    linthresh = min(float(delta_linthresh), 0.5 * delta_limit)
    linthresh = max(linthresh, 1e-8)
    norm = mpl.colors.SymLogNorm(
        linthresh=linthresh,
        linscale=0.75,
        vmin=-delta_limit,
        vmax=delta_limit,
        base=10,
    )

    n_columns = len(deltas) + 2
    figure_width = max(7.15, 0.67 * n_columns)
    figure = plt.figure(figsize=(figure_width, 1.82))
    grid = figure.add_gridspec(
        1,
        n_columns,
        left=0.02,
        right=0.995,
        bottom=0.27,
        top=0.75,
        wspace=0.07,
    )
    title_size = 6.4 if n_columns <= 8 else 5.7

    gradient_ax = figure.add_subplot(grid[0, 0])
    gradient_display, _ = _normalise_by_quantile(np.asarray(example["gradient"]), normalisation_quantile)
    gradient_ax.imshow(gradient_display, cmap="magma", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
    _format_image_axis(gradient_ax, rf"Target $G/Q_{{{normalisation_quantile:.2f}}}(G)$", title_size)

    delta_artist = None
    target_dloc = np.asarray(example["target_dloc"])
    for column, (left, right, delta) in enumerate(zip(previous, current, deltas), start=1):
        ax = figure.add_subplot(grid[0, column])
        delta_artist = ax.imshow(delta, cmap="RdBu_r", norm=norm, origin="lower", interpolation="nearest")
        _draw_target_contour(ax, target_dloc, contour_level)
        _format_image_axis(
            ax,
            rf"$\Delta B_{{{column}}}$" + "\n" + rf"$r:{int(steps[left])}\!\to\!{int(steps[right])}$",
            title_size,
        )

    error_ax = figure.add_subplot(grid[0, -1])
    error_display, _ = _normalise_by_quantile(np.asarray(example["error"]), normalisation_quantile)
    error_ax.imshow(error_display, cmap="magma", vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
    _format_image_axis(error_ax, rf"Error $E/Q_{{{normalisation_quantile:.2f}}}(E)$", title_size)

    if delta_artist is None:
        raise RuntimeError("No blockwise changes were plotted")
    colorbar_axis = figure.add_axes([0.25, 0.095, 0.50, 0.045])
    colorbar = figure.colorbar(
        delta_artist,
        cax=colorbar_axis,
        orientation="horizontal",
        ticks=_delta_ticks(delta_limit, linthresh),
    )
    colorbar.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda value, _: f"{value:.2g}"))
    colorbar.set_label(
        r"Blockwise change $\Delta_\ell D_{\mathrm{loc}}$ (blue: suppressed; red: created)",
        fontsize=7.0,
        labelpad=1.5,
    )
    colorbar.ax.tick_params(labelsize=6.1, length=2.0, pad=1.0)
    colorbar.outline.set_linewidth(0.45)
    figure.suptitle(
        f"{TASK_LABELS.get(task, task)} — {split_label} (seed {seed}, sample {sample_id})",
        y=0.955,
        fontsize=9.0,
        fontweight="semibold",
        color=COLORS["ink"],
    )
    _save_figure(figure, output_stem.with_suffix(".pdf"), output_stem.with_suffix(".png"), dpi)
    return delta_limit


def _write_metadata(
    path: Path,
    *,
    root: Path,
    task: str,
    split: str,
    selection_rule: str,
    selected_sample_id: int,
    seed_mean_error: float,
    runs: list[tuple[dict[str, Any], dict[str, np.ndarray], Path]],
    errors: np.ndarray,
    sample_position: int,
    display_run_position: int,
    delta_limit: float,
    args: argparse.Namespace,
) -> None:
    per_seed = []
    for run_position, (summary, _, maps_path) in enumerate(runs):
        per_seed.append(
            {
                "model_seed": int(summary.get("model_seed", -1)),
                "run_id": str(summary.get("run_id", maps_path.parent.name)),
                "relative_l2": float(errors[run_position, sample_position]),
                "displayed": run_position == display_run_position,
                "maps_path": str(maps_path),
            }
        )
    payload = {
        "root": str(root),
        "task": task,
        "split": split,
        "sample_index": selected_sample_id,
        "selection_rule": selection_rule,
        "seed_mean_relative_l2": seed_mean_error,
        "display_seed": int(runs[display_run_position][0].get("model_seed", -1)),
        "per_seed": per_seed,
        "dloc_vmax": float(args.dloc_vmax),
        "delta_limit": float(delta_limit),
        "delta_linthresh": float(args.delta_linthresh),
        "normalisation_quantile": float(args.normalisation_quantile),
        "contour_level": float(args.contour_level),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    _configure_style()

    root = args.root.expanduser().resolve()
    task = _canonical_task(args.task)
    split = _canonical_split(args.split)
    manifest = args.runs_manifest
    if manifest is None:
        default_manifest = root / "resolved_runs.json"
        manifest = default_manifest if default_manifest.is_file() else None
    elif not manifest.is_absolute():
        manifest = manifest.expanduser().resolve()

    selected_run_ids = _selected_run_ids(manifest, task)
    runs = _discover_runs(root, task, split, selected_run_ids)
    sample_ids, errors, positions = _sample_error_table(runs)
    sample_id, selection_rule, seed_mean_error = _choose_sample(
        args.sample_index, args.error_quantile, sample_ids, errors
    )
    sample_position = int(np.flatnonzero(sample_ids == sample_id)[0])
    display_run_position = _choose_seed(args.display_seed, runs, errors, sample_position)
    summary, maps, _ = runs[display_run_position]
    map_position = positions[display_run_position][sample_id]
    example = _prepare_example(summary, maps, map_position, args.field_channel)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = root / "analysis" / "figures" / "in_sample_maps"
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    display_seed = int(summary.get("model_seed", -1))
    split_label = "IN" if split == "test" else "OUT" if split == "test_ood" else split
    stem_prefix = f"{task}_{split_label.lower()}_sample{sample_id}_seed{display_seed}"
    evolution_stem = out_dir / f"{stem_prefix}_dloc_evolution"
    changes_stem = out_dir / f"{stem_prefix}_dloc_blockwise_changes"

    _plot_spatial_evolution(
        example,
        task,
        split_label,
        sample_id,
        display_seed,
        evolution_stem,
        args.dloc_vmax,
        args.contour_level,
        args.normalisation_quantile,
        args.dpi,
    )
    delta_limit = _plot_blockwise_changes(
        example,
        task,
        split_label,
        sample_id,
        display_seed,
        changes_stem,
        args.contour_level,
        args.normalisation_quantile,
        args.delta_limit,
        args.delta_limit_floor,
        args.delta_linthresh,
        args.dpi,
    )
    metadata_path = out_dir / f"{stem_prefix}_selection.json"
    _write_metadata(
        metadata_path,
        root=root,
        task=task,
        split=split,
        selection_rule=selection_rule,
        selected_sample_id=sample_id,
        seed_mean_error=seed_mean_error,
        runs=runs,
        errors=errors,
        sample_position=sample_position,
        display_run_position=display_run_position,
        delta_limit=delta_limit,
        args=args,
    )

    print(f"[selected] task={task} split={split} sample={sample_id}")
    print(f"[selection] {selection_rule}; seed-mean relative L2={seed_mean_error:.8g}")
    print(f"[display] seed={display_seed}; relative L2={errors[display_run_position, sample_position]:.8g}")
    print(f"[saved] {evolution_stem.with_suffix('.pdf')}")
    print(f"[saved] {changes_stem.with_suffix('.pdf')}")
    print(f"[saved] {metadata_path}")


if __name__ == "__main__":
    main()
