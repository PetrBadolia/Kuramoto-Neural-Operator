#!/usr/bin/env python3
"""Run KNO D_loc export, analysis, figures, and sample maps from YAML."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence

import yaml

HERE = Path(__file__).resolve().parent
EVALUATOR = HERE / "eval_kno_synchronization.py"
ANALYZER = HERE / "analyze_kno_inference_diagnostics.py"
PLOTTER = HERE / "plot_kno_inference_diagnostics.py"
SAMPLE_PLOTTER = HERE / "plot_kno_dloc_sample_maps.py"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from kno_interpretability_tasks import normalize_task_name


def _expand(value: Any) -> str:
    return os.path.expandvars(os.path.expanduser(str(value)))


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def _seed(path: Path) -> int:
    for part in reversed(path.parts):
        match = re.fullmatch(r"seed[=_-]?(\d+)", part.lower())
        if match:
            return int(match.group(1))
    return -1


def _selection_entries(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    path = config.get("selection_manifest")
    if not path:
        return []
    value = json.loads(Path(_expand(path)).read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("runs", [])
    if not isinstance(value, list):
        raise TypeError("selection_manifest must contain a JSON list")
    tasks = {normalize_task_name(task) for task in config.get("tasks", ["disc_translation", "cont_translation"])}
    return [dict(item) for item in value if str(item.get("family", "")).lower() == "kno" and normalize_task_name(item["task"]) in tasks]


def _resolve_runs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    base = _selection_entries(config)
    if base:
        entries = [{"task": item["task"], "run_dir": item["run_dir"], "checkpoint": item["checkpoint"], "model_seed": item["seed"], "run_id": f"{item['task']}_{item['tag']}_seed{item['seed']}"} for item in base]
    else:
        entries = []
        for entry in config.get("runs", []):
            task = normalize_task_name(entry["task"])
            paths = [_expand(path) for path in entry.get("run_dirs", [])]
            if entry.get("run_glob"):
                paths.extend(glob.glob(_expand(entry["run_glob"]), recursive=True))
            for raw in sorted(set(paths)):
                run_dir = Path(raw).resolve()
                seed = _seed(run_dir)
                checkpoint = Path(_expand(entry.get("checkpoint") or run_dir / "checkpoint_best.pt")).resolve()
                entries.append({"task": task, "run_dir": str(run_dir), "checkpoint": str(checkpoint), "model_seed": seed, "run_id": f"{entry.get('run_id_prefix', task)}_seed{seed}"})
    if not entries:
        raise ValueError("No KNO runs resolved")
    splits = list(config.get("splits") or [config.get("split", "test")])
    jobs = []
    for entry in entries:
        if entry["model_seed"] < 0:
            raise ValueError(f"Cannot infer seed from {entry['run_dir']}")
        if not Path(entry["checkpoint"]).is_file():
            raise FileNotFoundError(entry["checkpoint"])
        for split in splits:
            jobs.append({**entry, "split": split, "n_samples": int(config.get("n_samples", 0)), "batch_size": int(config.get("batch_size", 8))})
    return jobs


def _eval_command(run: Mapping[str, Any], config: Mapping[str, Any], device: str, out: Path) -> list[str]:
    return [sys.executable, str(EVALUATOR), "--run-dir", run["run_dir"], "--checkpoint", run["checkpoint"], "--task", run["task"], "--model-seed", str(run["model_seed"]), "--run-id", run["run_id"], "--data-root", _expand(config["data_root"]), "--split", run["split"], "--n-samples", str(run["n_samples"]), "--q0-repeats", str(config.get("q0_repeats", 4)), "--base-seed", str(config.get("base_seed", 42000)), "--batch-size", str(run["batch_size"]), "--num-workers", str(config.get("num_workers", 2)), "--trace-device", str(config.get("trace_device", "model")), "--device", device, "--out-dir", str(out)]


def _run_queue(device: str, runs: Sequence[Mapping[str, Any]], config: Mapping[str, Any], root: Path, force: bool):
    results = []
    for run in runs:
        out = root / run["split"] / run["task"] / run["run_id"]
        if not force and (out / "summary.json").is_file() and (out / "maps_mean.npz").is_file():
            results.append({"run_id": run["run_id"], "split": run["split"], "status": "skipped", "device": device}); continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / "evaluation.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(_eval_command(run, config, device, out), stdout=log, stderr=subprocess.STDOUT, text=True)
        results.append({"run_id": run["run_id"], "split": run["split"], "status": "completed" if result.returncode == 0 else "failed", "device": device})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--devices", nargs="+", default=[])
    args = parser.parse_args()
    config = _load_yaml(Path(args.config).resolve())
    root = Path(_expand(config["output_dir"])).resolve(); root.mkdir(parents=True, exist_ok=True)
    runs = _resolve_runs(config)
    manifest = root / "resolved_runs.json"; manifest.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    if not args.analysis_only:
        devices = args.devices or list(config.get("devices", ["cuda:0"]))
        queues = [runs[i::len(devices)] for i in range(len(devices))]
        results = []
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            for future in [pool.submit(_run_queue, d, q, config, root, args.force) for d, q in zip(devices, queues) if q]: results.extend(future.result())
        (root / "suite_status.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if any(item["status"] == "failed" for item in results): raise SystemExit("At least one inference job failed")
    tasks = [normalize_task_name(task) for task in config.get("tasks", sorted({run["task"] for run in runs}))]
    splits = list(config.get("splits") or sorted({run["split"] for run in runs}))
    analysis = root / "analysis"
    subprocess.run([sys.executable, str(ANALYZER), "--root", str(root), "--out-dir", str(analysis), "--runs-manifest", str(manifest), "--tasks", *tasks], check=True)
    if args.no_plots: return
    env = os.environ.copy(); env.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    subprocess.run([sys.executable, str(PLOTTER), "--root", str(root), "--analysis-dir", str(analysis), "--out-dir", str(analysis / "figures"), "--tasks", *tasks, "--splits", *splits, "--dpi", str((config.get("plot") or {}).get("dpi", 240))], check=True, env=env)
    for request in config.get("sample_maps", []):
        task = normalize_task_name(request["task"])
        request_splits = request.get("splits", splits)
        for split in request_splits:
            subprocess.run([sys.executable, str(SAMPLE_PLOTTER), "--root", str(root / split), "--task", task, "--split", split, "--error-quantile", str(request.get("error_quantile", 0.5)), "--dloc-vmax", str(request.get("dloc_vmax", 1.15)), "--out-dir", str(analysis / "figures" / "sample_maps")], check=True, env=env)


if __name__ == "__main__":
    main()
