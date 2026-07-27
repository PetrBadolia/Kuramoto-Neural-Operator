#!/usr/bin/env python3
"""Select stage-1 top two and generate seed-1/2 confirmation configs.

Strict mode preserves the final protocol audit: every task/family pair must
have all five completed seed-0 candidates.  ``--allow-partial`` supports an
incremental pipeline and writes configs only for independently complete pairs;
it never ranks an incomplete set of architecture candidates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

try:
    from .baseline_protocol import (
        MODELS,
        ROOT,
        RUNS_ROOT,
        STAGE2_CONFIG_ROOT,
        TASKS,
        TOP2_MANIFEST,
        architecture_variants,
        collect_runs,
        latest_by_seed,
        make_config,
        variant_from_record,
        write_yaml,
    )
except ImportError:
    from baseline_protocol import (
        MODELS,
        ROOT,
        RUNS_ROOT,
        STAGE2_CONFIG_ROOT,
        TASKS,
        TOP2_MANIFEST,
        architecture_variants,
        collect_runs,
        latest_by_seed,
        make_config,
        variant_from_record,
        write_yaml,
    )


def generate(
    *,
    runs_root: Path,
    out_root: Path = STAGE2_CONFIG_ROOT,
    manifest_path: Path = TOP2_MANIFEST,
    min_epoch: int = 499,
    allow_partial: bool = False,
    tasks: tuple[str, ...] = TASKS,
    models: tuple[str, ...] = MODELS,
) -> tuple[list[Path], dict]:
    records = collect_runs(runs_root, stage=1, min_epoch=min_epoch)
    grouped = {}
    for record in records:
        grouped.setdefault((record.task, record.model, record.tag), []).append(record)

    manifest = {
        "protocol": "stage 1: five predeclared architectures, seed 0, validation-only selection",
        "selection_metric": "minimum val/l2 over the complete 500-epoch run",
        "required_seed": 0,
        "allow_partial": bool(allow_partial),
        "scope": {"tasks": list(tasks), "models": list(models)},
        "expected_pairs": len(tasks) * len(models),
        "generated_pairs": 0,
        "complete": False,
        "tasks": {},
        "incomplete_pairs": {},
    }
    pending: list[tuple[Path, dict]] = []
    missing = []
    for task in tasks:
        task_entries = {}
        incomplete_entries = {}
        task_dir = out_root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for stale in task_dir.glob("rpb_baselines_s2_*.yaml"):
            stale.unlink()
        for model in models:
            expected_tags = [str(row["tag"]) for row in architecture_variants(task, model)]
            candidates = []
            pair_missing = []
            for tag in expected_tags:
                latest = latest_by_seed(grouped.get((task, model, tag), []))
                if 0 not in latest:
                    item = f"{task}/{model}/{tag}/seed0"
                    pair_missing.append(item)
                    missing.append(item)
                    continue
                candidates.append(latest[0])
            if len(candidates) != 5:
                incomplete_entries[model] = {
                    "status": "waiting_for_stage1",
                    "complete_candidates": len(candidates),
                    "required_candidates": 5,
                    "missing": pair_missing,
                }
                continue
            ranked = sorted(candidates, key=lambda row: (row.val_l2, row.tag))
            top2 = ranked[:2]
            missing_checkpoints = [row.checkpoint for row in top2 if not Path(row.checkpoint).exists()]
            if missing_checkpoints:
                checkpoint_items = [f"checkpoint={path}" for path in missing_checkpoints]
                missing.extend(checkpoint_items)
                incomplete_entries[model] = {
                    "status": "missing_top2_checkpoint",
                    "complete_candidates": 5,
                    "required_candidates": 5,
                    "missing": checkpoint_items,
                }
                continue
            task_entries[model] = {
                "all_stage1_candidates": [row.as_dict() for row in ranked],
                "selected_top2": [row.as_dict() for row in top2],
            }
            cfg = make_config(
                task=task,
                model=model,
                variants=[variant_from_record(row) for row in top2],
                stage=2,
                seeds=[1, 2],
            )
            path = task_dir / f"rpb_baselines_s2_{task}_{model}.yaml"
            pending.append((path, cfg))
        if task_entries:
            manifest["tasks"][task] = task_entries
        if incomplete_entries:
            manifest["incomplete_pairs"][task] = incomplete_entries

    expected = len(tasks) * len(models)
    manifest["generated_pairs"] = len(pending)
    manifest["complete"] = len(pending) == expected
    if missing and not allow_partial:
        preview = ", ".join(missing[:12])
        suffix = f" ... (+{len(missing) - 12})" if len(missing) > 12 else ""
        raise RuntimeError(f"Stage 1 is incomplete: {preview}{suffix}")
    if not allow_partial and len(pending) != expected:
        raise RuntimeError(f"Expected {expected} stage-2 configs, prepared {len(pending)}")
    written = []
    for path, cfg in pending:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        written.append(path)
    write_yaml(manifest_path, manifest)
    return written, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-root", type=Path, default=STAGE2_CONFIG_ROOT)
    parser.add_argument("--manifest", type=Path, default=TOP2_MANIFEST)
    parser.add_argument("--min-epoch", type=int, default=499)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Generate complete task/family pairs without waiting for the full stage-1 grid",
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
        print(f"[partial] generated {len(paths)}/{len(TASKS) * len(MODELS)} complete task/family pairs")


if __name__ == "__main__":
    main()
