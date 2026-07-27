#!/usr/bin/env python3
"""Plot the depthwise D_loc correlations for translation tasks and splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from kno_interpretability_tasks import normalize_task_name

TASK_LABELS = {
    "cont_translation": "Continuous Translation",
    "disc_translation": "Discontinuous Translation",
    "allen_cahn": "Allen–Cahn",
}
SPLIT_LABELS = {"test": "IN", "test_ood": "OOD"}


def _style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--analysis-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--runs-manifest", default="")
    parser.add_argument("--tasks", nargs="+", default=["disc_translation", "cont_translation"])
    parser.add_argument("--splits", nargs="+", default=["test", "test_ood"])
    parser.add_argument("--dloc-vmax", type=float, default=1.0)  # retained for CLI compatibility
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    _style()
    root = Path(args.root).expanduser().resolve()
    analysis = Path(args.analysis_dir).expanduser().resolve() if args.analysis_dir else root / "analysis"
    out = Path(args.out_dir).expanduser().resolve() if args.out_dir else analysis / "figures"
    out.mkdir(parents=True, exist_ok=True)
    depth = pd.read_csv(analysis / "task_depth_metrics.csv")
    tasks = [normalize_task_name(task) for task in args.tasks]
    splits = list(args.splits)

    figure, axes = plt.subplots(len(tasks), len(splits), figsize=(7.15, 2.55 * len(tasks)), squeeze=False, sharey=True)
    metrics = (
        ("rho_gradient", r"$\rho_G$"),
        ("rho_error", r"$\rho_E$"),
        ("rho_error_given_gradient", r"$\rho_{E\mid G}$"),
    )
    for row, task in enumerate(tasks):
        for column, split in enumerate(splits):
            ax = axes[row, column]
            frame = depth[(depth.task == task) & (depth.split == split)].sort_values("step_index")
            if frame.empty:
                raise RuntimeError(f"No rows for {task}/{split}")
            x = frame.step_index.to_numpy()
            for metric, label in metrics:
                mean = frame[f"{metric}_seed_mean"].to_numpy(dtype=float)
                std = frame[f"{metric}_seed_std"].to_numpy(dtype=float)
                line = ax.plot(x, mean, lw=1.7, label=label)[0]
                ax.fill_between(x, mean - std, mean + std, alpha=0.16, color=line.get_color())
            for endpoint in frame[frame.macro_layer >= 0].groupby("macro_layer").step_index.max():
                ax.axvline(endpoint, lw=0.55, alpha=0.35)
            ax.axhline(0.0, lw=0.6, alpha=0.4)
            ax.set_ylim(-0.1, 1.0)
            ax.set_title(f"{TASK_LABELS.get(task, task)} — {SPLIT_LABELS.get(split, split)}")
            ax.set_xlabel("Cumulative Kuramoto update")
            if column == 0:
                ax.set_ylabel("Spatial Spearman correlation")
            if row == 0 and column == 0:
                ax.legend(frameon=False, ncol=3, loc="lower right")
            ax.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(out / "kno_depthwise_correlations.pdf", bbox_inches="tight")
    figure.savefig(out / "kno_depthwise_correlations.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    payload = {"tasks": tasks, "splits": splits, "figures": ["kno_depthwise_correlations.pdf", "kno_depthwise_correlations.png"]}
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
