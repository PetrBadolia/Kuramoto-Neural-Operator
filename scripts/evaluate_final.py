#!/usr/bin/env python3
"""Select validation-best confirmed architectures and evaluate IN/OUT splits."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpb.data import RPBMapDataset
from rpb.model_loading import expand_path, load_run_model, model_output
from scripts.baseline_protocol import MODELS as BASELINE_MODELS
from scripts.baseline_protocol import collect_runs as collect_baseline_runs
from scripts.kno_protocol import TASKS, collect_runs as collect_kno_runs, write_yaml


@dataclass(frozen=True)
class SelectedRun:
    family: str
    model: str
    task: str
    tag: str
    seed: int
    val_l2: float
    run_dir: str
    checkpoint: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _latest_by_seed(records: Iterable[Any]) -> dict[int, Any]:
    out = {}
    for record in sorted(records, key=lambda row: row.run_dir):
        out[int(record.seed)] = record
    return out


def _select_confirmed(groups: dict[tuple[str, str, str], list[Any]], family: str) -> list[SelectedRun]:
    selected: list[SelectedRun] = []
    by_pair: dict[tuple[str, str], list[tuple[float, str, dict[int, Any]]]] = {}
    for (task, model, tag), records in groups.items():
        seeds = _latest_by_seed(records)
        if not all(seed in seeds for seed in (0, 1, 2)):
            continue
        mean_val = float(np.mean([seeds[seed].val_l2 for seed in (0, 1, 2)]))
        by_pair.setdefault((task, model), []).append((mean_val, tag, seeds))
    for (task, model), candidates in sorted(by_pair.items()):
        mean_val, tag, seeds = min(candidates, key=lambda item: (item[0], item[1]))
        for seed in (0, 1, 2):
            row = seeds[seed]
            if not Path(row.checkpoint).is_file():
                raise FileNotFoundError(row.checkpoint)
            selected.append(SelectedRun(family, model, task, tag, seed, row.val_l2, row.run_dir, row.checkpoint))
    return selected


def select_kno(runs_root: Path) -> list[SelectedRun]:
    groups = {}
    for row in collect_kno_runs(runs_root, stage=None):
        groups.setdefault((row.task, "kno", row.tag), []).append(row)
    return _select_confirmed(groups, "kno")


def select_baselines(runs_root: Path) -> list[SelectedRun]:
    groups = {}
    for stage in (1, 2):
        for row in collect_baseline_runs(runs_root, stage=stage):
            groups.setdefault((row.task, row.model, row.tag), []).append(row)
    return _select_confirmed(groups, "baseline")


def _path_task(path: Path) -> str | None:
    text = "/".join(part.lower() for part in path.parts)
    for task in sorted(TASKS, key=len, reverse=True):
        if re.search(rf"(^|[/_\-=]){re.escape(task)}($|[/_\-=])", text):
            return task
    return None


def select_akorn(runs_root: Path, min_epoch: int = 499) -> list[SelectedRun]:
    records = []
    for history_path in sorted(runs_root.rglob("history.json")):
        run_dir = history_path.parent
        spec_path = run_dir / "model_spec.json"
        checkpoint = run_dir / "checkpoint_best.pt"
        if not spec_path.is_file() or not checkpoint.is_file():
            continue
        history = json.loads(history_path.read_text())
        epochs = [float(v) for v in history.get("epoch", []) if math.isfinite(float(v))]
        values = [float(v) for v in history.get("val/l2", []) if math.isfinite(float(v))]
        if not epochs or max(epochs) < min_epoch or not values:
            continue
        task = _path_task(run_dir)
        match = next((re.fullmatch(r"seed[=_-]?(\d+)", part.lower()) for part in reversed(run_dir.parts) if re.fullmatch(r"seed[=_-]?(\d+)", part.lower())), None)
        if task is None or match is None:
            continue
        spec = json.loads(spec_path.read_text())
        tag = str((spec.get("metadata") or {}).get("sweep_tag") or spec.get("name") or "akorn")
        records.append(SelectedRun("akorn", "akorn", task, tag, int(match.group(1)), min(values), str(run_dir.resolve()), str(checkpoint.resolve())))
    groups = {}
    for row in records:
        groups.setdefault((row.task, row.model, row.tag), []).append(row)
    # Convert already-selected rows through the same confirmed-selection rule.
    class Obj:
        pass
    converted = {}
    for key, values in groups.items():
        out = []
        for value in values:
            obj = Obj()
            for field, item in value.as_dict().items():
                setattr(obj, field, item)
            out.append(obj)
        converted[key] = out
    return _select_confirmed(converted, "akorn")


def _sample_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    input_field: torch.Tensor,
    task: str,
) -> torch.Tensor:
    squared_error = (prediction - target).square()
    squared_target = target.square()

    if task == "airfoil":
        # The first input channel is the binary geometry characteristic field.
        # Infer the solid as the minority class so the metric is robust to the
        # two common 0/1 encoding conventions, then evaluate only in the fluid.
        geometry = input_field[:, :1]
        high = geometry >= 0.5
        reduce_axes = tuple(range(1, high.ndim))
        high_is_solid = high.float().mean(dim=reduce_axes) <= 0.5
        view_shape = (len(high_is_solid),) + (1,) * (high.ndim - 1)
        solid = torch.where(high_is_solid.view(view_shape), high, ~high)
        fluid = (~solid).expand_as(squared_error)
        squared_error = squared_error.masked_fill(~fluid, 0.0)
        squared_target = squared_target.masked_fill(~fluid, 0.0)

    axes = tuple(range(1, prediction.ndim))
    numerator = torch.sqrt(torch.sum(squared_error, dim=axes))
    denominator = torch.sqrt(torch.sum(squared_target, dim=axes)).clamp_min(1e-12)
    return numerator / denominator


def _evaluate_one(row: SelectedRun, split: str, args: argparse.Namespace) -> float:
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    model, _, _ = load_run_model(run_dir=row.run_dir, checkpoint=row.checkpoint, device=device)
    model = model.to(device).eval()
    dataset = RPBMapDataset(root=args.data_root, dataset=row.task, split=split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    values = []
    torch.manual_seed(args.eval_seed + row.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.eval_seed + row.seed)
    with torch.inference_mode():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            prediction = model_output(model(x)).float()
            values.extend(_sample_relative_l2(prediction, y, x, row.task).cpu().tolist())
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="${RPB_DATA_ROOT}")
    parser.add_argument("--kno-runs", type=Path, default=Path("runs/kno"))
    parser.add_argument("--baseline-runs", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--akorn-runs", type=Path, default=Path("runs/architectural_controls"))
    parser.add_argument("--families", nargs="+", choices=["kno", "baselines", "akorn"], default=["kno", "baselines", "akorn"])
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--splits", nargs="+", default=["test", "test_ood"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=73000)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/final_evaluation"))
    args = parser.parse_args()
    args.data_root = os.path.expandvars(args.data_root)
    selected = []
    if "kno" in args.families:
        selected.extend(select_kno(args.kno_runs))
    if "baselines" in args.families:
        selected.extend(select_baselines(args.baseline_runs))
    if "akorn" in args.families:
        selected.extend(select_akorn(args.akorn_runs))
    tasks = set(args.tasks)
    if tasks:
        selected = [row for row in selected if row.task in tasks]
    if not selected:
        raise RuntimeError("No fully confirmed three-seed architectures were found")

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = [row.as_dict() for row in selected]
    (out / "selected_runs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_yaml(out / "selected_runs.yaml", {"runs": manifest})

    result_rows = []
    for row in selected:
        for split in args.splits:
            print(f"[eval] {row.family}/{row.model}/{row.task}/{row.tag}/seed{row.seed}/{split}", flush=True)
            error = _evaluate_one(row, split, args)
            result_rows.append({**row.as_dict(), "split": split, "relative_l2": error})
            pd.DataFrame(result_rows).to_csv(out / "per_seed_results.csv", index=False)
    frame = pd.DataFrame(result_rows)
    summary = frame.groupby(["family", "model", "task", "tag", "split"], as_index=False).agg(
        mean_relative_l2=("relative_l2", "mean"),
        std_relative_l2=("relative_l2", lambda x: float(np.std(x, ddof=0))),
        n_seeds=("seed", "nunique"),
    )
    summary.to_csv(out / "summary_results.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
