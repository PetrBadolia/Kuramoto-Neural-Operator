#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd


TASKS = [
    "poisson",
    "wave",
    "allen_cahn",
    "cont_translation",
    "disc_translation",
    "darcy",
    "navier_stokes",
    "airfoil",
    "navier_stokes_128",
]

FAMILY_ORDER = ["KNO", "FNO", "RNO", "ConvFNO", "DeepONet", "UNet", "CNO", "FNO-WT", "FNO-DEQ", "AKOrN", "CNN", "Unknown"]


def _try_import_tensorboard():
    try:
        from tensorboard.backend.event_processing import event_accumulator
        return event_accumulator
    except Exception as e:
        raise RuntimeError(
            "TensorBoard is required to parse event files. Install it with: pip install tensorboard"
        ) from e


def _try_import_yaml():
    try:
        import yaml
        return yaml
    except Exception:
        return None


def _find_event_files(root: Path) -> list[Path]:
    if root.is_file() and root.name.startswith("events.out.tfevents"):
        return [root]
    return sorted(p for p in root.rglob("events.out.tfevents*") if p.is_file())


def _canonical_run_dir(event_file: Path) -> Path:
    p = event_file.parent
    # Common project layout: <run>/tensorboard/events...
    if p.name.lower() in {"tensorboard", "tb", "logs"}:
        return p.parent
    return p


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def _infer_task(text: str) -> Optional[str]:
    low = text.lower()
    # longer names first
    for t in sorted(TASKS, key=len, reverse=True):
        if f"rpb_{t}" in low or re.search(rf"(^|[/_\-=]){re.escape(t)}($|[/_\-=])", low):
            return f"rpb_{t}" if not t.startswith("rpb_") else t
    return None


def _infer_family(text: str) -> str:
    low = text.lower()

    if re.search(r"fno[-_]?deq|fnodeq|deq[-_]?fno", low):
        return "FNO-DEQ"
    if re.search(r"fno[-_]?wt|fnowt|weight[-_]?tied", low):
        return "FNO-WT"
    if re.search(r"akorn|akor[n]?[-_]?op", low):
        return "AKOrN"
    if re.search(r"(^|[/_\-=])cno($|[/_\-=])|cno_", low):
        return "CNO"
    if re.search(r"conv[\-_]?fno|unetfno", low):
        return "ConvFNO"
    if re.search(r"deeponet|deepo", low):
        return "DeepONet"
    if re.search(r"(^|[/_\-=])rno($|[/_\-=])|rno_", low):
        return "RNO"
    if re.search(r"(^|[/_\-=])unet($|[/_\-=])|unet_", low):
        return "UNet"
    if re.search(r"kno|okno|kuramoto", low):
        if "dynamics_backend_cnn" in low or "pure_canonical_cnn" in low or "iterative_cnn" in low:
            return "CNN"
        return "KNO"
    if re.search(r"(^|[/_\-=])fno($|[/_\-=])|fno_", low):
        return "FNO"
    if re.search(r"cnn", low):
        return "CNN"
    return "Unknown"

def _infer_seed(text: str) -> Optional[int]:
    low = text.lower()
    patterns = [
        r"seed[=_\-]?(\d+)",
        r"/seed(\d+)(/|$)",
        r"(^|[/_\-=])s(\d+)([/_\-=]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            for g in reversed(m.groups()):
                if g is not None and str(g).isdigit():
                    return int(g)
    return None


def _looks_like_model_dir(part: str) -> bool:
    low = str(part).lower()
    prefixes = ("kno_", "okno_", "fno_", "fno-wt_", "fno_wt_", "fno-deq_", "fno_deq_", "cno_", "convfno_", "rno_", "deeponet_", "unet_", "akorn_", "cnn_")
    if low.startswith(prefixes):
        return True
    return any(tok in low for tok in ("kno_", "okno_", "fno_wt_", "fno-wt_", "fno_deq_", "fno-deq_", "cno_", "convfno_", "unetfno_", "deeponet_", "akorn_"))


def _infer_model_tag(text: str, family: str = "Unknown") -> str:
    # Prefer explicit "model=..." log/path segment.
    m = re.search(r"model=([^/\s]+)", text)
    if m:
        return m.group(1)

    parts = [p for p in re.split(r"[\\/]", text) if p]

    # Canonical run layout is .../<task>/<model_dir>/seedN/<event-file>.
    # The model directory immediately preceding seedN is more trustworthy than
    # a long experiment directory whose name merely contains e.g. ``kno`` or
    # ``rno``.  The old longest-string heuristic collapsed all coarse variants
    # into one experiment tag and also misclassified FNO/UNet runs inside an
    # RNO-named sweep.
    for i, part in enumerate(parts):
        if re.fullmatch(r"seed[=_\-]?\d+", part.lower()) and i > 0:
            candidate = parts[i - 1]
            if _looks_like_model_dir(candidate):
                return candidate

    # Otherwise take the rightmost model-looking path segment; paths become
    # more specific from experiment root towards the leaf run directory.
    for part in reversed(parts):
        if _looks_like_model_dir(part):
            return part

    # Family-aware fallback for legacy layouts.
    candidates = []
    for part in parts:
        low = part.lower()
        if family.lower() in low or (family == "ConvFNO" and ("convfno" in low or "unetfno" in low)):
            candidates.append(part)
        elif family == "KNO" and ("kno" in low or "okno" in low or "kuramoto" in low):
            candidates.append(part)
    return candidates[-1] if candidates else "unknown_model"


def _infer_train_tag(text: str) -> str:
    parts = re.split(r"[\\/]", text)
    # Sweep exp dirs often look like exp__sweep_name__train_variant.
    for p in parts:
        if "__" in p:
            chunks = [c for c in p.split("__") if c]
            if len(chunks) >= 3:
                return chunks[-1]
    # Otherwise look for lr/wd/wcos/clip.
    candidates = []
    for p in parts:
        low = p.lower()
        if any(tok in low for tok in ("lr", "wd", "wcos", "cos", "step", "clip", "adam", "lp1", "lp2")):
            candidates.append(p)
    if candidates:
        return sorted(candidates, key=len, reverse=True)[0]
    return "default"


def _find_config_near(run_dir: Path, root: Path) -> Optional[Path]:
    candidates = []
    for p in [run_dir, *run_dir.parents]:
        if root in p.parents or p == root:
            for name in ("config.yaml", "config.yml", "cfg.yaml", "cfg.yml"):
                q = p / name
                if q.exists():
                    candidates.append(q)
            # stop at root
            if p == root:
                break
    return candidates[0] if candidates else None


def _load_config_meta(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {}
    yaml = _try_import_yaml()
    if yaml is None:
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return {}

    out: dict[str, Any] = {"config_path": str(path)}
    try:
        out["exp_name_cfg"] = cfg.get("experiment", {}).get("exp_name")
    except Exception:
        pass
    try:
        ds = cfg.get("rpb", {}).get("datasets")
        if isinstance(ds, list) and len(ds) == 1:
            out["task_cfg"] = f"rpb_{ds[0]}" if not str(ds[0]).startswith("rpb_") else str(ds[0])
    except Exception:
        pass
    return out


def _run_meta(run_dir: Path, root: Path, source_file: Path) -> dict[str, Any]:
    text = f"{_rel(run_dir, root)}/{source_file.name}"
    task = _infer_task(text)
    provisional_family = _infer_family(text)
    model_tag = _infer_model_tag(text, provisional_family)
    # Infer the family from the concrete leaf model directory first.  Only use
    # the full path as a fallback; experiment names frequently contain another
    # family's name (for example an RNO optimizer sweep that also runs FNO/UNet).
    model_family = _infer_family(model_tag)
    family = model_family if model_family != "Unknown" else provisional_family
    config_path = _find_config_near(run_dir, root)
    cfg_meta = _load_config_meta(config_path)

    if task is None and cfg_meta.get("task_cfg"):
        task = cfg_meta["task_cfg"]

    meta = {
        "run_dir": str(run_dir),
        "run_rel": _rel(run_dir, root),
        "source_file": str(source_file),
        "task": task or "unknown_task",
        "family": family,
        "model_tag": model_tag,
        "train_tag": _infer_train_tag(text),
        "seed": _infer_seed(text),
    }
    meta.update(cfg_meta)
    return meta


def read_tensorboard_scalars(root: Path) -> pd.DataFrame:
    ea_mod = _try_import_tensorboard()
    rows: list[dict[str, Any]] = []
    files = _find_event_files(root)
    print(f"[tensorboard event files] {len(files)}")

    for i, event_file in enumerate(files, 1):
        run_dir = _canonical_run_dir(event_file)
        meta = _run_meta(run_dir, root, event_file)

        ea = ea_mod.EventAccumulator(
            str(event_file),
            size_guidance={
                ea_mod.SCALARS: 0,
                ea_mod.HISTOGRAMS: 0,
                ea_mod.IMAGES: 0,
                ea_mod.TENSORS: 0,
            },
        )
        try:
            ea.Reload()
        except Exception as e:
            print(f"[warn] cannot load event file {event_file}: {e}")
            continue

        tags = ea.Tags().get("scalars", [])
        for tag in tags:
            try:
                events = ea.Scalars(tag)
            except Exception as e:
                print(f"[warn] cannot read tag={tag} file={event_file}: {e}")
                continue
            for ev in events:
                row = dict(meta)
                row.update(
                    {
                        "source": "tensorboard",
                        "tag": str(tag),
                        "step": int(ev.step),
                        "wall_time": float(ev.wall_time),
                        "value": float(ev.value),
                    }
                )
                rows.append(row)

        if i % 100 == 0:
            print(f"[read] {i}/{len(files)} event files, rows={len(rows)}")

    return pd.DataFrame(rows)


def normalize_tag(tag: str) -> str:
    tag = str(tag)
    # Some trainers prefix split names differently. Keep original tag but normalize common aliases.
    aliases = {
        "eval/val/l2": "val/l2",
        "eval/val/l1": "val/l1",
        "eval/test/l2": "test/l2",
        "eval/test/l1": "test/l1",
        "loss": "train/loss",
    }
    return aliases.get(tag, tag)


def summarize_run_tags(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    group_cols = [
        "run_dir",
        "run_rel",
        "task",
        "family",
        "model_tag",
        "train_tag",
        "seed",
        "tag_norm",
    ]

    for keys, g in df.sort_values("step").groupby(group_cols, dropna=False, sort=False):
        g = g.dropna(subset=["value"]).copy()
        if g.empty:
            continue
        values = g["value"].astype(float)
        best_idx = values.idxmin()
        last_row = g.iloc[-1]
        best_row = g.loc[best_idx]

        row = dict(zip(group_cols, keys))
        row.update(
            {
                "n_points": int(len(g)),
                "first_step": int(g["step"].iloc[0]),
                "last_step": int(last_row["step"]),
                "best_step": int(best_row["step"]),
                "first": float(values.iloc[0]),
                "last": float(last_row["value"]),
                "best": float(best_row["value"]),
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def selected_metrics_table(summary: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    if not metrics:
        return summary

    rows = summary[summary["tag_norm"].isin(metrics)].copy()
    return rows


def aggregate_by_config(selected: pd.DataFrame) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame()

    group_cols = ["task", "family", "model_tag", "train_tag", "tag_norm"]
    rows = []
    for keys, g in selected.groupby(group_cols, dropna=False, sort=False):
        row = dict(zip(group_cols, keys))
        for col in ("best", "last", "min", "max"):
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else math.nan
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0 if len(vals) == 1 else math.nan
            row[f"{col}_n"] = int(len(vals))
        seeds = sorted(str(x) for x in g["seed"].dropna().unique())
        row["seeds"] = ",".join(seeds)
        rows.append(row)
    return pd.DataFrame(rows)


def make_leaderboard(agg: pd.DataFrame, metric: str, value_col: str) -> pd.DataFrame:
    if agg.empty:
        return pd.DataFrame()
    rows = agg[agg["tag_norm"] == metric].copy()
    if rows.empty:
        return rows

    score_col = f"{value_col}_mean"
    if score_col not in rows.columns:
        raise ValueError(f"No column {score_col}; available: {rows.columns.tolist()}")

    rows = rows.dropna(subset=[score_col]).copy()
    rows["rank_in_task"] = rows.groupby("task")[score_col].rank(
        ascending=True,
        method="min",
    )
    rows["rank_in_task_family"] = rows.groupby(["task", "family"])[score_col].rank(
        ascending=True,
        method="min",
    )
    rows = rows.sort_values(["task", "rank_in_task", "family", score_col])
    return rows


def best_by_task_family(leaderboard: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if leaderboard.empty:
        return pd.DataFrame()
    score_col = f"{value_col}_mean"
    idx = leaderboard.groupby(["task", "family"], dropna=False)[score_col].idxmin()
    out = leaderboard.loc[idx].copy()
    out = out.sort_values(["task", "family"])
    return out


def _format_mean_std(mean: float, std: float, n: int, precision: int = 4) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        std = 0.0
    if abs(mean) < 1e-3 or abs(std) < 1e-3 and std != 0:
        s = f"{mean:.{precision}e} ± {std:.{precision}e}"
    else:
        s = f"{mean:.{precision}f} ± {std:.{precision}f}"
    if n <= 1:
        return f"{mean:.{precision}f}"
    return s


def pivot_best_table(best_tf: pd.DataFrame, value_col: str, precision: int = 4) -> pd.DataFrame:
    if best_tf.empty:
        return pd.DataFrame()
    score_col = f"{value_col}_mean"
    std_col = f"{value_col}_std"
    n_col = f"{value_col}_n"

    table: dict[str, dict[str, str]] = defaultdict(dict)
    for _, r in best_tf.iterrows():
        task = r["task"]
        family = r["family"]
        table[task][family] = _format_mean_std(r[score_col], r.get(std_col, 0.0), int(r.get(n_col, 1)), precision)

    out = pd.DataFrame.from_dict(table, orient="index")
    cols = [c for c in FAMILY_ORDER if c in out.columns] + [c for c in out.columns if c not in FAMILY_ORDER]
    out = out[cols]
    out.index.name = "task"
    return out.reset_index()


def write_markdown_table(pivot: pd.DataFrame, best_tf: pd.DataFrame, value_col: str, out_path: Path) -> None:
    if pivot.empty:
        out_path.write_text("", encoding="utf-8")
        return

    score_col = f"{value_col}_mean"
    best_family = {}
    if not best_tf.empty:
        for task, g in best_tf.groupby("task"):
            g = g.dropna(subset=[score_col]).copy()
            if not g.empty:
                best_family[task] = g.loc[g[score_col].idxmin(), "family"]

    lines = []
    cols = list(pivot.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] + ["---:" for _ in cols[1:]]) + "|")
    for _, r in pivot.iterrows():
        task = r["task"]
        vals = [str(task)]
        for c in cols[1:]:
            v = "" if pd.isna(r[c]) else str(r[c])
            if best_family.get(task) == c and v:
                v = f"**{v}**"
            vals.append(v)
        lines.append("| " + " | ".join(vals) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(pivot: pd.DataFrame, best_tf: pd.DataFrame, value_col: str, out_path: Path) -> None:
    if pivot.empty:
        out_path.write_text("", encoding="utf-8")
        return

    score_col = f"{value_col}_mean"
    best_family = {}
    if not best_tf.empty:
        for task, g in best_tf.groupby("task"):
            g = g.dropna(subset=[score_col]).copy()
            if not g.empty:
                best_family[task] = g.loc[g[score_col].idxmin(), "family"]

    cols = list(pivot.columns)
    spec = "l" + "c" * (len(cols) - 1)
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\hline"]
    lines.append(" & ".join(cols).replace("_", "\\_") + r" \\ \hline")
    for _, r in pivot.iterrows():
        task = str(r["task"]).replace("_", "\\_")
        vals = [task]
        for c in cols[1:]:
            v = "" if pd.isna(r[c]) else str(r[c])
            if best_family.get(r["task"]) == c and v:
                v = r"\textbf{" + v + "}"
            vals.append(v)
        lines.append(" & ".join(vals) + r" \\")
    lines += ["\\hline", "\\end{tabular}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_metrics_arg(s: str) -> list[str]:
    if not s.strip():
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize Experiment/RPB runs from TensorBoard scalar event files.")
    p.add_argument("roots", nargs="+", help="Run roots, e.g. runs")
    p.add_argument("--out-dir", default="runs/all_runs_report")
    p.add_argument("--metrics", default="val/l2,test/l2,train/loss")
    p.add_argument("--selection-metric", default="val/l2")
    p.add_argument("--value-col", choices=["best", "last", "min", "max"], default="best")
    p.add_argument("--include-tag-regex", default="")
    p.add_argument("--exclude-tag-regex", default="")
    p.add_argument("--precision", type=int, default=4)
    args = p.parse_args()

    roots = [Path(x).expanduser().resolve() for x in args.roots]
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for root in roots:
        if not root.exists():
            print(f"[warn] root does not exist: {root}")
            continue
        tb = read_tensorboard_scalars(root)
        if not tb.empty:
            tb["root"] = str(root)
            all_rows.append(tb)

    if not all_rows:
        raise RuntimeError("No scalar data found. Check roots or TensorBoard event files.")

    scalars = pd.concat(all_rows, ignore_index=True)
    scalars["tag_norm"] = scalars["tag"].map(normalize_tag)

    if args.include_tag_regex:
        rx = re.compile(args.include_tag_regex)
        scalars = scalars[scalars["tag_norm"].map(lambda x: bool(rx.search(str(x))))].copy()
    if args.exclude_tag_regex:
        rx = re.compile(args.exclude_tag_regex)
        scalars = scalars[~scalars["tag_norm"].map(lambda x: bool(rx.search(str(x))))].copy()

    scalars.to_csv(out_dir / "all_scalars_long.csv", index=False)

    summary = summarize_run_tags(scalars)
    summary.to_csv(out_dir / "run_tag_summary.csv", index=False)

    metrics = parse_metrics_arg(args.metrics)
    selected = selected_metrics_table(summary, metrics)
    selected.to_csv(out_dir / "selected_metrics_long.csv", index=False)

    agg = aggregate_by_config(selected)
    agg.to_csv(out_dir / "aggregate_by_config.csv", index=False)

    leaderboard = make_leaderboard(agg, args.selection_metric, args.value_col)
    leaderboard.to_csv(out_dir / "leaderboard_selection_metric.csv", index=False)

    best_tf = best_by_task_family(leaderboard, args.value_col)
    best_tf.to_csv(out_dir / "best_by_task_family.csv", index=False)

    pivot = pivot_best_table(best_tf, args.value_col, args.precision)
    pivot.to_csv(out_dir / "best_by_task_family_pivot.csv", index=False)
    write_markdown_table(pivot, best_tf, args.value_col, out_dir / "best_by_task_family_table.md")
    write_latex_table(pivot, best_tf, args.value_col, out_dir / "best_by_task_family_table.tex")

    if not leaderboard.empty:
        rank_summary = (
            leaderboard.groupby("family", dropna=False)
            .agg(
                mean_rank=("rank_in_task", "mean"),
                median_rank=("rank_in_task", "median"),
                n=("rank_in_task", "count"),
            )
            .reset_index()
            .sort_values("mean_rank")
        )
        rank_summary.to_csv(out_dir / "family_rank_summary.csv", index=False)

    manifest = {
        "roots": [str(r) for r in roots],
        "out_dir": str(out_dir),
        "n_scalar_rows": int(len(scalars)),
        "n_run_tag_rows": int(len(summary)),
        "metrics": metrics,
        "selection_metric": args.selection_metric,
        "value_col": args.value_col,
        "files": [
            "all_scalars_long.csv",
            "run_tag_summary.csv",
            "selected_metrics_long.csv",
            "aggregate_by_config.csv",
            "leaderboard_selection_metric.csv",
            "best_by_task_family.csv",
            "best_by_task_family_pivot.csv",
            "best_by_task_family_table.md",
            "best_by_task_family_table.tex",
            "family_rank_summary.csv",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[done]", out_dir)
    print(f"[rows] scalars={len(scalars)} run_tags={len(summary)} selected={len(selected)}")


if __name__ == "__main__":
    main()
