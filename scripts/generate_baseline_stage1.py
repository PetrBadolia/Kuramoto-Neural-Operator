#!/usr/bin/env python3
"""Generate five-architecture, seed-0 configs for every baseline/task pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

try:
    from .baseline_protocol import (
        MODELS,
        ROOT,
        STAGE1_CONFIG_ROOT,
        TASKS,
        architecture_variants,
        make_config,
    )
except ImportError:
    from baseline_protocol import (
        MODELS,
        ROOT,
        STAGE1_CONFIG_ROOT,
        TASKS,
        architecture_variants,
        make_config,
    )


def generate(out_root: Path = STAGE1_CONFIG_ROOT) -> list[Path]:
    written = []
    for task in TASKS:
        task_dir = out_root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for stale in task_dir.glob("rpb_baselines_s1_*.yaml"):
            stale.unlink()
        for model in MODELS:
            cfg = make_config(
                task=task,
                model=model,
                variants=architecture_variants(task, model),
                stage=1,
                seeds=[0],
            )
            path = task_dir / f"rpb_baselines_s1_{task}_{model}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=STAGE1_CONFIG_ROOT)
    args = parser.parse_args()
    for path in generate(args.out_root):
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    main()
