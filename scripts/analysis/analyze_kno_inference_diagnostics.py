#!/usr/bin/env python3
"""Compute depth-dependent and final D_loc error-localisation metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from kno_interpretability_tasks import get_task_policy, normalize_task_name


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _manifest(path: Path | None) -> list[dict[str, Any]] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise TypeError(path)
    return [dict(item) for item in value]


def _discover(root: Path, manifest: list[dict[str, Any]] | None, tasks: set[str]):
    if manifest is not None:
        paths = []
        for item in manifest:
            task = normalize_task_name(str(item["task"]))
            split = str(item.get("split", "test"))
            run_id = str(item["run_id"])
            candidates = [
                root / split / task / run_id / "summary.json",
                root / task / run_id / "summary.json",
            ]
            path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            paths.append(path)
    else:
        paths = sorted(root.rglob("summary.json"))
    loaded = []
    for summary_path in paths:
        maps_path = summary_path.with_name("maps_mean.npz")
        if not summary_path.is_file() or not maps_path.is_file():
            raise FileNotFoundError(summary_path.parent)
        summary = _read_json(summary_path)
        task = normalize_task_name(summary["task"])
        if tasks and task not in tasks:
            continue
        loaded.append((summary, _load_npz(maps_path)))
    if not loaded:
        raise FileNotFoundError("No matching interpretability exports")
    return loaded


def _mask(shape: tuple[int, int], border: int) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    if border > 0:
        if 2 * border >= min(shape):
            raise ValueError(f"Border {border} removes the full {shape} grid")
        mask[:border] = False
        mask[-border:] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    return mask


def _valid_vectors(*arrays: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    vectors = [np.asarray(array, dtype=np.float64)[mask] for array in arrays]
    finite = np.ones(vectors[0].shape, dtype=bool)
    for vector in vectors:
        finite &= np.isfinite(vector)
    return [vector[finite] for vector in vectors]


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    xv, yv = _valid_vectors(x, y, mask=mask)
    return _corr(rankdata(xv, method="average"), rankdata(yv, method="average"))


def _partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray, mask: np.ndarray) -> float:
    xv, yv, cv = _valid_vectors(x, y, control, mask=mask)
    if xv.size < 4:
        return np.nan
    xr = rankdata(xv, method="average")
    yr = rankdata(yv, method="average")
    cr = rankdata(cv, method="average")
    design = np.column_stack([np.ones_like(cr), cr])
    x_res = xr - design @ np.linalg.lstsq(design, xr, rcond=None)[0]
    y_res = yr - design @ np.linalg.lstsq(design, yr, rcond=None)[0]
    return _corr(x_res, y_res)


def _binary_targets(error: np.ndarray, fraction: float) -> np.ndarray:
    threshold = float(np.quantile(error, 1.0 - fraction))
    labels = error >= threshold
    if labels.all() or not labels.any():
        order = np.argsort(error, kind="mergesort")
        count = max(1, min(len(order) - 1, int(np.ceil(fraction * len(order)))))
        labels = np.zeros(len(order), dtype=bool)
        labels[order[-count:]] = True
    return labels


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return np.nan
    ranks = rankdata(scores, method="average")
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return np.nan
    order = np.argsort(-scores, kind="mergesort")
    scores_sorted = scores[order]
    labels_sorted = labels[order].astype(np.int64)
    cumulative = np.cumsum(labels_sorted)
    group_end = np.r_[np.flatnonzero(scores_sorted[:-1] != scores_sorted[1:]), len(scores_sorted) - 1]
    tp = cumulative[group_end]
    retrieved = group_end + 1
    recall = tp / positives
    precision = tp / retrieved
    previous_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous_recall) * precision))


def _ranking_metrics(dloc: np.ndarray, error: np.ndarray, mask: np.ndarray, fraction: float) -> tuple[float, float]:
    scores, errors = _valid_vectors(dloc, error, mask=mask)
    if scores.size < 3 or np.all(scores == scores[0]):
        return np.nan, np.nan
    labels = _binary_targets(errors, fraction)
    return _auroc(scores, labels), _average_precision(scores, labels)


def analyze(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve() if args.out_dir else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tasks = {normalize_task_name(task) for task in args.tasks} if args.tasks else set()
    manifest = _manifest(Path(args.runs_manifest).expanduser().resolve()) if args.runs_manifest else None
    rows: list[dict[str, Any]] = []

    for summary, maps in _discover(root, manifest, tasks):
        task = normalize_task_name(summary["task"])
        policy = get_task_policy(task)
        trajectory = np.asarray(maps["desynchronization_signed_trajectory"], dtype=np.float64)
        gradient = np.asarray(maps["target_gradient"], dtype=np.float64)
        error = np.asarray(maps["absolute_error_q0_mean"], dtype=np.float64)
        sample_ids = np.asarray(maps["sample_index"], dtype=np.int64)
        if trajectory.shape[1:] != (len(sample_ids), *gradient.shape[-2:]):
            raise ValueError(f"Inconsistent map shapes for {summary['run_id']}")
        valid = _mask(tuple(gradient.shape[-2:]), policy.exclude_border)
        for position in range(trajectory.shape[0]):
            final_position = position == trajectory.shape[0] - 1
            for sample_position, sample_id in enumerate(sample_ids):
                dloc = trajectory[position, sample_position]
                grad = gradient[sample_position]
                err = error[sample_position]
                auroc, ap = _ranking_metrics(dloc, err, valid, args.top_error_fraction) if final_position else (np.nan, np.nan)
                rows.append({
                    "task": task,
                    "split": summary["split"],
                    "run_id": summary["run_id"],
                    "model_seed": int(summary["model_seed"]),
                    "sample_index": int(sample_id),
                    "step_index": int(maps["trajectory_step_index"][position]),
                    "macro_layer": int(maps["trajectory_macro_layer"][position]),
                    "micro_layer": int(maps["trajectory_micro_layer"][position]),
                    "inner_step": int(maps["trajectory_inner_step"][position]),
                    "rho_gradient": _spearman(dloc, grad, valid),
                    "rho_error": _spearman(dloc, err, valid),
                    "rho_error_given_gradient": _partial_spearman(dloc, err, grad, valid),
                    "auroc_top_error": auroc,
                    "ap_top_error": ap,
                })

    per_sample = pd.DataFrame(rows)
    metrics = ["rho_gradient", "rho_error", "rho_error_given_gradient", "auroc_top_error", "ap_top_error"]
    ids = ["task", "split", "run_id", "model_seed", "step_index", "macro_layer", "micro_layer", "inner_step"]
    per_seed = per_sample.groupby(ids, as_index=False)[metrics].median()
    group = ["task", "split", "step_index", "macro_layer", "micro_layer", "inner_step"]
    aggregations: dict[str, tuple[str, Any]] = {}
    for metric in metrics:
        aggregations[f"{metric}_seed_mean"] = (metric, "mean")
        aggregations[f"{metric}_seed_std"] = (metric, lambda x: float(np.nanstd(x, ddof=0)))
    aggregations["n_seeds"] = ("model_seed", "nunique")
    task_depth = per_seed.groupby(group, as_index=False).agg(**aggregations)
    task_depth.insert(2, "diagnostic", "dloc")
    final = task_depth.sort_values("step_index").groupby(["task", "split"], as_index=False).tail(1)

    per_sample.to_csv(out / "per_sample_depth_metrics.csv", index=False)
    per_seed.to_csv(out / "per_seed_depth_metrics.csv", index=False)
    task_depth.to_csv(out / "task_depth_metrics.csv", index=False)
    final.to_csv(out / "task_final_metrics.csv", index=False)
    summary = {
        "schema_version": 2,
        "tasks": sorted(per_sample["task"].unique().tolist()),
        "splits": sorted(per_sample["split"].unique().tolist()),
        "n_runs": int(per_sample[["task", "split", "run_id"]].drop_duplicates().shape[0]),
        "top_error_fraction": args.top_error_fraction,
        "outputs": ["per_sample_depth_metrics.csv", "per_seed_depth_metrics.csv", "task_depth_metrics.csv", "task_final_metrics.csv"],
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--runs-manifest", default="")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--top-error-fraction", type=float, default=0.10)
    args = parser.parse_args()
    if not 0.0 < args.top_error_fraction < 1.0:
        raise ValueError("--top-error-fraction must be in (0,1)")
    analyze(args)


if __name__ == "__main__":
    main()
