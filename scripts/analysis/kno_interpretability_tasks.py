from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BoundaryMode = Literal["periodic", "nonperiodic"]


@dataclass(frozen=True)
class TaskPolicy:
    task: str
    boundary_mode: BoundaryMode
    exclude_border: int


ALIASES = {
    "allen-cahn": "allen_cahn",
    "allencahn": "allen_cahn",
    "continuous_translation": "cont_translation",
    "continuous-translation": "cont_translation",
    "cont-translation": "cont_translation",
    "discontinuous_translation": "disc_translation",
    "discontinuous-translation": "disc_translation",
    "disc-translation": "disc_translation",
}

POLICIES = {
    "allen_cahn": TaskPolicy("allen_cahn", "nonperiodic", 4),
    "cont_translation": TaskPolicy("cont_translation", "nonperiodic", 2),
    "disc_translation": TaskPolicy("disc_translation", "nonperiodic", 2),
}


def normalize_task_name(value: str) -> str:
    task = str(value).strip().lower().replace(" ", "_")
    if task.startswith("rpb_"):
        task = task[4:]
    task = ALIASES.get(task, task)
    if task not in POLICIES:
        raise KeyError(
            f"The article interpretability pipeline supports only {sorted(POLICIES)}, got {value!r}"
        )
    return task


def get_task_policy(task: str) -> TaskPolicy:
    return POLICIES[normalize_task_name(task)]
