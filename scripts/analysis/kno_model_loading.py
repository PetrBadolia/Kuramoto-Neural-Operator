from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpb.model_loading import (  # noqa: E402
    infer_task,
    input_augmentation_from_spec,
    load_run_model,
    model_output,
)


def load_model(*, run_dir: str, checkpoint: str, task: str):
    model, spec, checkpoint_path = load_run_model(
        run_dir=run_dir,
        checkpoint=checkpoint or None,
        device="cpu",
        trace=True,
    )
    add_coords, fourier_features = input_augmentation_from_spec(spec)
    inferred_task = task or infer_task(run_dir)
    return model, inferred_task, add_coords, fourier_features, checkpoint_path


__all__ = ["load_model", "model_output"]
