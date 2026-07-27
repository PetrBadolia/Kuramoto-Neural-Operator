from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Union


def _save_history_csv(self, history: Dict[str, List[float]], path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(history.keys())
    max_len = max((len(history[k]) for k in keys), default=0)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i in range(max_len):
            row = [i] + [history[k][i] if i < len(history[k]) else "" for k in keys]
            writer.writerow(row)


