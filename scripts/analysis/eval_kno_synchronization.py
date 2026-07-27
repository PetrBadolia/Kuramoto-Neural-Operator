#!/usr/bin/env python3
"""Export only the KNO quantities used by the article interpretability section."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from kno_interpretability_metrics import (
    absolute_error,
    extract_q_trace,
    local_incoherence,
    target_gradient,
)
from kno_interpretability_tasks import get_task_policy, normalize_task_name
from kno_model_loading import load_model, model_output


def _seed_from_path(path: Path) -> int:
    match = re.search(r"seed[_-]?(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().float().cpu().numpy()


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device_name = args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, inferred_task, add_coords, fourier_features, checkpoint = load_model(
        run_dir=str(run_dir), checkpoint=args.checkpoint, task=args.task
    )
    task = normalize_task_name(args.task or inferred_task)
    policy = get_task_policy(task)
    model = model.to(device).eval()
    if not hasattr(model, "n_osc") or not hasattr(model, "osc_dim"):
        raise TypeError("KNO must expose n_osc and osc_dim")
    n_osc, osc_dim = int(model.n_osc), int(model.osc_dim)

    from rpb.data import RPBMapDataset

    if add_coords or fourier_features:
        raise ValueError(
            "Current RPB datasets return physical fields only; coordinate/Fourier "
            "augmentation must be internal to the model."
        )
    dataset = RPBMapDataset(
        root=args.data_root,
        dataset=task,
        split=args.split,
    )
    n_samples = len(dataset) if args.n_samples <= 0 else min(args.n_samples, len(dataset))
    loader = DataLoader(
        Subset(dataset, range(n_samples)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    trajectory_sum: np.ndarray | None = None
    prediction_sum: np.ndarray | None = None
    absolute_error_sum: np.ndarray | None = None
    input_reference: np.ndarray | None = None
    target_reference: np.ndarray | None = None
    gradient_reference: np.ndarray | None = None
    metadata: list[dict[str, Any]] | None = None

    with torch.inference_mode():
        for repeat in range(args.q0_repeats):
            _set_seed(args.base_seed + repeat)
            repeat_predictions: list[np.ndarray] = []
            repeat_errors: list[np.ndarray] = []
            repeat_inputs: list[np.ndarray] = []
            repeat_targets: list[np.ndarray] = []
            repeat_gradients: list[np.ndarray] = []
            repeat_trajectory: dict[int, list[np.ndarray]] = {}

            for batch_index, batch in enumerate(loader):
                x = batch["x"].to(device, non_blocking=True)
                y = batch["y"].to(device, non_blocking=True)
                result = model(
                    x,
                    return_state=True,
                    return_trace=True,
                    trace_to_cpu=args.trace_device == "cpu",
                    trace_max_batch=int(x.shape[0]),
                )
                if not isinstance(result, Mapping) or "trace" not in result:
                    raise RuntimeError("KNO must return a trace mapping")
                prediction = model_output(result).detach().float()
                states = extract_q_trace(result["trace"])
                if any(int(state["q"].shape[0]) != int(x.shape[0]) for state in states):
                    raise RuntimeError("trace_max_batch truncated a batch")

                current_metadata = [
                    {
                        "step_index": index,
                        "state_name": state["name"],
                        "macro_layer": state["macro_layer"],
                        "micro_layer": state["micro_layer"],
                        "inner_step": state["inner_step"],
                    }
                    for index, state in enumerate(states)
                ]
                if metadata is None:
                    metadata = current_metadata
                elif metadata != current_metadata:
                    raise RuntimeError("Trace structure changed between batches")

                latent_size = tuple(int(value) for value in states[0]["q"].shape[-2:])
                repeat_predictions.append(_numpy(prediction))
                repeat_inputs.append(_numpy(x[:, : y.shape[1]]))
                repeat_targets.append(_numpy(y))
                repeat_errors.append(_numpy(absolute_error(prediction, y, latent_size)))
                repeat_gradients.append(_numpy(target_gradient(y, latent_size, policy.boundary_mode)))
                for index, state in enumerate(states):
                    repeat_trajectory.setdefault(index, []).append(
                        _numpy(
                            local_incoherence(
                                state["q"], n_osc, osc_dim, boundary_mode=policy.boundary_mode
                            )
                        )
                    )
                print(
                    f"[{task}] q0 {repeat + 1}/{args.q0_repeats}, "
                    f"batch {batch_index + 1}/{len(loader)}",
                    flush=True,
                )

            prediction = np.concatenate(repeat_predictions, axis=0)
            error = np.concatenate(repeat_errors, axis=0)
            trajectory = np.stack(
                [np.concatenate(repeat_trajectory[index], axis=0) for index in range(len(repeat_trajectory))],
                axis=0,
            )
            if prediction_sum is None:
                prediction_sum = np.zeros_like(prediction, dtype=np.float64)
                absolute_error_sum = np.zeros_like(error, dtype=np.float64)
                trajectory_sum = np.zeros_like(trajectory, dtype=np.float64)
            prediction_sum += prediction
            absolute_error_sum += error
            trajectory_sum += trajectory
            if input_reference is None:
                input_reference = np.concatenate(repeat_inputs, axis=0).astype(np.float32)
                target_reference = np.concatenate(repeat_targets, axis=0).astype(np.float32)
                gradient_reference = np.concatenate(repeat_gradients, axis=0).astype(np.float32)

    assert prediction_sum is not None and absolute_error_sum is not None and trajectory_sum is not None
    assert input_reference is not None and target_reference is not None and gradient_reference is not None
    assert metadata is not None
    divisor = float(args.q0_repeats)
    run_id = args.run_id or f"{task}_seed{_seed_from_path(run_dir)}"
    model_seed = args.model_seed if args.model_seed >= 0 else _seed_from_path(run_dir)

    np.savez_compressed(
        out_dir / "maps_mean.npz",
        sample_index=np.arange(n_samples, dtype=np.int64),
        input=input_reference,
        target=target_reference,
        prediction=(prediction_sum / divisor).astype(np.float32),
        absolute_error_q0_mean=(absolute_error_sum / divisor).astype(np.float32),
        target_gradient=gradient_reference,
        desynchronization_signed_trajectory=(trajectory_sum / divisor).astype(np.float32),
        trajectory_step_index=np.asarray([row["step_index"] for row in metadata], dtype=np.int64),
        trajectory_macro_layer=np.asarray([row["macro_layer"] for row in metadata], dtype=np.int64),
        trajectory_micro_layer=np.asarray([row["micro_layer"] for row in metadata], dtype=np.int64),
        trajectory_inner_step=np.asarray([row["inner_step"] for row in metadata], dtype=np.int64),
    )
    summary = {
        "schema_version": 1,
        "task": task,
        "split": args.split,
        "run_id": run_id,
        "model_seed": model_seed,
        "run_dir": str(run_dir),
        "checkpoint": str(Path(checkpoint).resolve()),
        "n_samples": n_samples,
        "q0_repeats": args.q0_repeats,
        "base_seed": args.base_seed,
        "n_trace_states": len(metadata),
        "boundary_mode": policy.boundary_mode,
        "outputs": ["maps_mean.npz"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--task", default="")
    parser.add_argument("--model-seed", type=int, default=-1)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-samples", type=int, default=0)
    parser.add_argument("--q0-repeats", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=42000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--trace-device", choices=["model", "cpu"], default="model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.q0_repeats < 1:
        raise ValueError("--q0-repeats must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
