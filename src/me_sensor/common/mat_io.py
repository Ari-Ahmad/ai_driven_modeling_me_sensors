"""Thin scipy.io.loadmat wrapper used by the noise preprocessing chain."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


def _to_builtin(obj: Any) -> Any:
    """Convert scipy matlab structs into Python dict/list containers recursively."""
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            # Keep shape if meaningful; scalar object arrays collapse naturally.
            if obj.ndim == 0:
                return _to_builtin(obj.item())
            return np.array([_to_builtin(v) for v in obj.flat], dtype=object).reshape(obj.shape)
        return obj
    if hasattr(obj, "_fieldnames"):
        return {name: _to_builtin(getattr(obj, name)) for name in obj._fieldnames}
    return obj


def load_mat_dict(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)
    return {k: _to_builtin(v) for k, v in raw.items() if not k.startswith("__")}
