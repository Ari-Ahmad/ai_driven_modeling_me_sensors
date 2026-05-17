"""Timestamped run directories and JSON writing for every trainer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TIMESTAMP_FMT = "%Y-%m-%d_%H-%M-%S"
COMPACT_TIMESTAMP_FMT = "%Y%m%d_%H%M%S"


def timestamp(fmt: str = DEFAULT_TIMESTAMP_FMT) -> str:
    return datetime.now().strftime(fmt)


def make_run_dir(
    parent: Path,
    *,
    name: str | None = None,
    fmt: str = DEFAULT_TIMESTAMP_FMT,
) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    sub = parent / (name if name else timestamp(fmt))
    sub.mkdir(parents=True, exist_ok=True)
    return sub


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, default=json_default)
