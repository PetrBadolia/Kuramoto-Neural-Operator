#!/usr/bin/env python3
"""Generate seed-0 configs screening all three KNO variants on every task."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .kno_protocol import ROOT, STAGE1_CONFIG_ROOT, TASKS, make_config, write_yaml
except ImportError:
    from kno_protocol import ROOT, STAGE1_CONFIG_ROOT, TASKS, make_config, write_yaml


def generate(out_root: Path = STAGE1_CONFIG_ROOT) -> list[Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    for stale in out_root.glob("rpb_kno_s1_*.yaml"):
        stale.unlink()
    written = []
    for task in TASKS:
        path = out_root / f"rpb_kno_s1_{task}.yaml"
        write_yaml(path, make_config(task=task, stage=1, seeds=[0]))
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
