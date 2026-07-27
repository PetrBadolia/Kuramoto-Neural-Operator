from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from experiments.experiment import DataBundle
from experiments.specs import TaskSpec

Tensor = torch.Tensor


@dataclass(frozen=True)
class RPBSplit:
    start: int
    length: int


@dataclass(frozen=True)
class RPBSpec:
    train_file: str
    out_file: Optional[str]
    resolution: int
    train: RPBSplit
    val: RPBSplit
    test: RPBSplit
    test_ood: Optional[RPBSplit] = None
    sample_prefix: str = "Sample"
    input_stat_keys: Tuple[str, str] = ()
    output_stat_keys: Tuple[str, str] = ()
    already_normalized: bool = False
    default_time_index: Optional[int] = None


RPB_SPECS: Dict[str, RPBSpec] = {
    "navier_stokes": RPBSpec(
        train_file="NavierStokes_64x64_IN.h5",
        out_file="NavierStokes_128x128_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 750),
        val=RPBSplit(768, 128),
        test=RPBSplit(896, 128),
        test_ood=RPBSplit(0, 128),
        input_stat_keys=("min_inp", "max_inp"),
        output_stat_keys=("min_out", "max_out"),
    ),
    "poisson": RPBSpec(
        train_file="PoissonData_64x64_IN.h5",
        out_file="PoissonData_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 1024),
        val=RPBSplit(1024, 128),
        test=RPBSplit(1152, 256),
        test_ood=RPBSplit(0, 256),
        input_stat_keys=("min_inp", "max_inp"),
        output_stat_keys=("min_out", "max_out"),
    ),
    "wave": RPBSpec(
        train_file="WaveData_64x64_IN.h5",
        out_file="WaveData_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 512),
        val=RPBSplit(1024, 128),
        test=RPBSplit(1152, 256),
        test_ood=RPBSplit(0, 256),
        input_stat_keys=("min_u0", "max_u0"),
        output_stat_keys=("min_u", "max_u"),
        default_time_index=5,
    ),
    "allen_cahn": RPBSpec(
        train_file="AllenCahn_64x64_IN.h5",
        out_file="AllenCahn_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 256),
        val=RPBSplit(256, 128),
        test=RPBSplit(384, 128),
        test_ood=RPBSplit(0, 128),
        input_stat_keys=("min_u0", "max_u0"),
        output_stat_keys=("min_u", "max_u"),
    ),
    "cont_translation": RPBSpec(
        train_file="ContTranslation_64x64_IN.h5",
        out_file="ContTranslation_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 512),
        val=RPBSplit(512, 256),
        test=RPBSplit(768, 256),
        test_ood=RPBSplit(0, 256),
        already_normalized=True,
    ),
    "disc_translation": RPBSpec(
        train_file="DiscTranslation_64x64_IN.h5",
        out_file="DiscTranslation_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 512),
        val=RPBSplit(512, 256),
        test=RPBSplit(768, 256),
        test_ood=RPBSplit(0, 256),
        already_normalized=True,
    ),
    "airfoil": RPBSpec(
        train_file="Airfoil_128x128_IN.h5",
        out_file="Airfoil_128x128_OUT.h5",
        resolution=128,
        train=RPBSplit(0, 512),
        val=RPBSplit(750, 128),
        test=RPBSplit(878, 128),
        test_ood=RPBSplit(0, 128),
        already_normalized=True,
    ),
    "darcy": RPBSpec(
        train_file="Darcy_64x64_IN.h5",
        out_file="Darcy_64x64_OUT.h5",
        resolution=64,
        train=RPBSplit(0, 256),
        val=RPBSplit(256, 128),
        test=RPBSplit(384, 128),
        test_ood=RPBSplit(0, 128),
        sample_prefix="sample",
        input_stat_keys=("min_u0", "max_u0"),
        output_stat_keys=("min_u", "max_u"),
    ),
}

_SAMPLE_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)_(?P<sample>\d+)(?:_t_(?P<time>\d+))?$")


def find_rpb_file(root: Union[str, Path], filename: str) -> Path:
    root = Path(os.path.expandvars(str(root))).expanduser()
    candidates = (
        root / filename,
        root / "data" / filename,
        root / "datasets" / "data" / filename,
        root / "data" / "datasets" / "data" / filename,
    )
    for path in candidates:
        if path.exists():
            return path
    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(f"RPB file {filename!r} was not found. Checked:\n{checked}")


def _read_scalar(file: h5py.File, key: str) -> Optional[float]:
    if key not in file:
        return None
    value = np.asarray(file[key][()])
    return None if value.size == 0 else float(value.reshape(-1)[0])


def _read_stats(path: Path, spec: RPBSpec) -> Dict[str, Optional[Tuple[float, float]]]:
    if spec.already_normalized:
        return {"input": None, "output": None}

    def pair(file: h5py.File, keys: Tuple[str, str]) -> Optional[Tuple[float, float]]:
        if len(keys) != 2:
            return None
        lo, hi = _read_scalar(file, keys[0]), _read_scalar(file, keys[1])
        if lo is None or hi is None or abs(hi - lo) <= 1e-12:
            return None
        return lo, hi

    with h5py.File(path, "r") as file:
        return {
            "input": pair(file, spec.input_stat_keys),
            "output": pair(file, spec.output_stat_keys),
        }


def _normalize(x: Tensor, stats: Optional[Tuple[float, float]]) -> Tensor:
    if stats is None:
        return x
    lo, hi = stats
    return (x - lo) / (hi - lo)


def _as_chw(value: np.ndarray) -> Tensor:
    tensor = torch.as_tensor(np.asarray(value), dtype=torch.float32)
    if tensor.ndim == 2:
        return tensor.unsqueeze(0).contiguous()
    if tensor.ndim == 3 and tensor.shape[0] in {1, 2, 3, 4}:
        return tensor.contiguous()
    if tensor.ndim == 3 and tensor.shape[-1] in {1, 2, 3, 4}:
        return tensor.permute(2, 0, 1).contiguous()
    return tensor.reshape(1, *tensor.shape[-2:]).contiguous()


def _read_field(file: h5py.File, key: str, field: str) -> Tensor:
    node = file[key]
    if isinstance(node, h5py.Group):
        return _as_chw(node[field][:])
    return _as_chw(node[:])


def _split(spec: RPBSpec, split: str, training_samples: Optional[int]) -> RPBSplit:
    split = "val" if split == "validation" else split
    if split == "train":
        base = spec.train
        if training_samples is not None:
            return RPBSplit(base.start, min(int(training_samples), base.length))
        return base
    if split == "val":
        return spec.val
    if split in {"test", "test_id"}:
        return spec.test
    if split in {"test_ood", "ood"}:
        return spec.test_ood or spec.test
    raise ValueError("split must be train, val, test, or test_ood")


class RPBMapDataset(Dataset):
    def __init__(
        self,
        *,
        root: Union[str, Path],
        dataset: str,
        split: str,
        time_index: Optional[int] = None,
        training_samples: Optional[int] = None,
    ):
        if dataset not in RPB_SPECS:
            raise KeyError(f"Unknown RPB dataset {dataset!r}; available: {sorted(RPB_SPECS)}")

        self.spec = RPB_SPECS[dataset]
        selected = _split(self.spec, split, training_samples)
        is_ood = split in {"test_ood", "ood"}
        filename = self.spec.out_file if is_ood else self.spec.train_file
        self.file = find_rpb_file(root, filename or self.spec.train_file)
        self.stats = _read_stats(find_rpb_file(root, self.spec.train_file), self.spec)
        requested_time = self.spec.default_time_index if time_index is None else int(time_index)

        with h5py.File(self.file, "r") as file:
            parsed = []
            for key in file.keys():
                match = _SAMPLE_RE.match(key)
                if match:
                    parsed.append((key, match.group("prefix"), int(match.group("sample")), match.group("time")))
            if not parsed:
                raise KeyError(f"No sample groups found in {self.file}")

            prefixes = {prefix for _, prefix, _, _ in parsed}
            self.prefix = self.spec.sample_prefix if self.spec.sample_prefix in prefixes else parsed[0][1]
            timed = {(sample, int(time)): key for key, prefix, sample, time in parsed if prefix == self.prefix and time is not None}
            static = {sample: key for key, prefix, sample, time in parsed if prefix == self.prefix and time is None}

        if requested_time is not None and any(time == requested_time for _, time in timed):
            keys = {sample: key for (sample, time), key in timed.items() if time == requested_time}
        elif static:
            keys = static
        elif timed:
            selected_time = requested_time
            if selected_time is None or not any(time == selected_time for _, time in timed):
                selected_time = min(time for _, time in timed)
            keys = {sample: key for (sample, time), key in timed.items() if time == selected_time}
        else:
            raise KeyError(f"No usable samples found in {self.file}")

        requested_ids = range(selected.start, selected.start + selected.length)
        self.keys = [keys[sample] for sample in requested_ids if sample in keys]
        if not self.keys:
            raise KeyError(f"No samples for split={split!r} in {self.file}")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        with h5py.File(self.file, "r") as file:
            x = _read_field(file, self.keys[index], "input")
            y = _read_field(file, self.keys[index], "output")
        return {
            "x": _normalize(x, self.stats["input"]),
            "y": _normalize(y, self.stats["output"]),
        }


def make_rpb_loaders(
    *,
    root: Union[str, Path],
    dataset: str,
    batch_size: int = 16,
    num_workers: int = 0,
    training_samples: Optional[int] = None,
    time_index: Optional[int] = None,
    include_test: bool = True,
    include_ood: bool = False,
    pin_memory: bool = True,
    persistent_workers: bool = False,
    drop_last: bool = False,
) -> DataBundle:
    common = {
        "root": root,
        "dataset": dataset,
        "time_index": time_index,
        "training_samples": training_samples,
    }
    train_dataset = RPBMapDataset(split="train", **common)
    validation = {"val": RPBMapDataset(split="val", **common)}
    if include_test:
        validation["test"] = RPBMapDataset(split="test", **common)
    if include_ood:
        validation["test_ood"] = RPBMapDataset(split="test_ood", **common)

    loader_kwargs = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "persistent_workers": bool(persistent_workers) if num_workers > 0 else False,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=drop_last, **loader_kwargs)
    valid_loaders = {
        name: DataLoader(dataset, shuffle=False, drop_last=False, **loader_kwargs)
        for name, dataset in validation.items()
    }
    return DataBundle(
        train_loader=train_loader,
        valid_loaders=valid_loaders,
        data_processor=None,
        metadata={
            "dataset": dataset,
            "root": str(root),
            "resolution": RPB_SPECS[dataset].resolution,
            "in_channels": 1,
            "out_channels": 1,
        },
    )


def make_rpb_task_specs(
    *,
    root: Union[str, Path],
    datasets: Sequence[str] = (
        "poisson",
        "wave",
        "allen_cahn",
        "cont_translation",
        "disc_translation",
        "darcy",
    ),
    batch_size: int = 16,
    num_workers: int = 0,
    training_samples: Optional[Union[int, Mapping[str, int]]] = None,
    time_index: Optional[int] = None,
    include_test: bool = True,
    include_ood: bool = False,
    pin_memory: bool = True,
    persistent_workers: bool = False,
    drop_last: bool = False,
) -> List[TaskSpec]:
    tasks = []
    for name in datasets:
        samples = training_samples.get(name) if isinstance(training_samples, Mapping) else training_samples
        tasks.append(
            TaskSpec(
                name=f"rpb_{name}",
                loader_fn=make_rpb_loaders,
                kwargs={
                    "root": root,
                    "dataset": name,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "training_samples": samples,
                    "time_index": time_index,
                    "include_test": include_test,
                    "include_ood": include_ood,
                    "pin_memory": pin_memory,
                    "persistent_workers": persistent_workers,
                    "drop_last": drop_last,
                },
            )
        )
    return tasks
