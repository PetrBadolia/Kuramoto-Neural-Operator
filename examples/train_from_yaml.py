from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Run from repository root, or from this examples/ directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpb.yaml_config import run_experiment_from_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one or more YAML experiments.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override train.resume for every config. --resume skips completed "
            "runs and continues interrupted ones; --no-resume starts fresh."
        ),
    )
    parser.add_argument("configs", nargs="+", help="YAML config paths")
    args = parser.parse_args()

    for config_path in args.configs:
        print(f"[config] {config_path}")
        run_experiment_from_yaml(config_path, resume=args.resume)


if __name__ == "__main__":
    main()
