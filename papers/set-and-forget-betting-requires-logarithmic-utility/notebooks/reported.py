"""Collect the numbers the paper reports, at full precision, with where each one prints.

Each group is named after a source file of the paper, which is not in this repository;
``_in`` holds that name, so a value counts only there. A value may also carry ``at``:
the words printed just before it, so it counts only where it is reported.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class Reported:
    def __init__(self) -> None:
        self.groups: dict[str, dict] = {}

    def put(self, group: str, name: str, value, at: str | list[str] | None = None) -> None:
        """Record ``value`` (a number or a short list) under ``group``."""
        if isinstance(value, (list, tuple, np.ndarray)):
            v = [float(x) for x in value]
            assert all(math.isfinite(x) for x in v), (group, name, v)
        else:
            v = float(value)
            assert math.isfinite(v), (group, name, v)
        g = self.groups.setdefault(group, {"_in": group})
        assert name not in g, f"{group}.{name} recorded twice"
        g[name] = v if at is None else {"value": v, "at": at}

    def value(self, group: str, name: str):
        entry = self.groups[group][name]
        return entry["value"] if isinstance(entry, dict) else entry

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.groups, indent=1) + "\n")


def ceil_to(x: float, d: int) -> float:
    """``x`` rounded up at ``d`` decimals: the printed form of a bound "below" or "within"."""
    return math.ceil(x * 10 ** d - 1e-9) / 10 ** d


def floor_to(x: float, d: int) -> float:
    """``x`` rounded down at ``d`` decimals: the printed form of "at least"."""
    return math.floor(x * 10 ** d + 1e-9) / 10 ** d
