#!/usr/bin/env python3
"""Select the validation-best two KNO variants per task and generate seeds 1/2."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .kno_protocol import (
        KNO_VARIANTS,
        ROOT,
        RUNS_ROOT,
        STAGE1_MANIFEST,
        STAGE2_CONFIG_ROOT,
        TASKS,
        collect_stage1_runs,
        latest_by_seed,
        make_config,
        variant_from_record,
        write_yaml,
    )
except ImportError:
    from kno_protocol import (
        KNO_VARIANTS,
        ROOT,
        RUNS_ROOT,
        STAGE1_MANIFEST,
        STAGE2_CONFIG_ROOT,
        TASKS,
        collect_stage1_runs,
        latest_by_seed,
        make_config,
        variant_from_record,
        write_yaml,
    )


def generate(
    *,
    runs_root: Path = RUNS_ROOT,
    out_root: Path = STAGE2_CONFIG_ROOT,
    manifest_path: Path = STAGE1_MANIFEST,
    min_epoch: int = 499,
    allow_partial: bool = False,
) -> tuple[list[Path], dict]:
    records = collect_stage1_runs(runs_root, min_epoch=min_epoch)
    grouped = {}
    for record in records:
        grouped.setdefault((record.task, record.tag), []).append(record)

    manifest = {
        "protocol": "stage 1: three predeclared KNO architectures, seed 0; validation-only top-2 selection",
        "selection_metric": "minimum val/l2 over the complete 500-epoch run",
        "required_seed": 0,
        "allow_partial": bool(allow_partial),
        "complete": False,
        "tasks": {},
        "missing": {},
    }
    pending: list[tuple[Path, dict]] = []
    expected_tags = [variant.tag for variant in KNO_VARIANTS]
    for task in TASKS:
        candidates = []
        missing_tags = []
        for tag in expected_tags:
            latest = latest_by_seed(grouped.get((task, tag), []))
            if 0 not in latest:
                missing_tags.append(tag)
            else:
                candidates.append(latest[0])
        if missing_tags:
            manifest["missing"][task] = {
                "reason": "incomplete seed-0 architecture screen",
                "missing_tags": missing_tags,
                "found_tags": sorted({row.tag for row in records if row.task == task and row.seed == 0}),
            }
            continue
        ranked = sorted(candidates, key=lambda row: (row.val_l2, row.tag))
        top2 = ranked[:2]
        absent_checkpoints = [row.checkpoint for row in top2 if not Path(row.checkpoint).is_file()]
        if absent_checkpoints:
            manifest["missing"][task] = {
                "reason": "selected checkpoint_best.pt is missing",
                "checkpoints": absent_checkpoints,
            }
            continue
        manifest["tasks"][task] = {
            "all_stage1_candidates": [row.as_dict() for row in ranked],
            "selected_top2": [row.as_dict() for row in top2],
        }
        path = out_root / f"rpb_kno_s2_{task}.yaml"
        pending.append(
            (
                path,
                make_config(
                    task=task,
                    stage=2,
                    seeds=[1, 2],
                    variants=[variant_from_record(row) for row in top2],
                ),
            )
        )

    manifest["generated_tasks"] = len(pending)
    manifest["expected_tasks"] = len(TASKS)
    manifest["complete"] = len(pending) == len(TASKS)
    if not manifest["complete"] and not allow_partial:
        missing = ", ".join(manifest["missing"])
        raise RuntimeError(f"Stage 1 is incomplete for: {missing}")

    out_root.mkdir(parents=True, exist_ok=True)
    for stale in out_root.glob("rpb_kno_s2_*.yaml"):
        stale.unlink()
    written = []
    for path, config in pending:
        write_yaml(path, config)
        written.append(path)
    write_yaml(manifest_path, manifest)
    return written, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-root", type=Path, default=STAGE2_CONFIG_ROOT)
    parser.add_argument("--manifest", type=Path, default=STAGE1_MANIFEST)
    parser.add_argument("--min-epoch", type=int, default=499)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Generate stage-2 configs only for tasks with all three completed seed-0 runs",
    )
    args = parser.parse_args()
    paths, _ = generate(
        runs_root=args.runs_root,
        out_root=args.out_root,
        manifest_path=args.manifest,
        min_epoch=args.min_epoch,
        allow_partial=args.allow_partial,
    )
    print(args.manifest.relative_to(ROOT) if args.manifest.is_relative_to(ROOT) else args.manifest)
    for path in paths:
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    if args.allow_partial:
        print(f"[partial] generated {len(paths)}/{len(TASKS)} tasks")


if __name__ == "__main__":
    main()
