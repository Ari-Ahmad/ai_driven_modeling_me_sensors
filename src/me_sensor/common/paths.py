"""Path utilities for repository-local input and output resolution."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the project root inferred from this module location."""
    return Path(__file__).resolve().parents[3]


def resolve_repo_path(path_like: str | Path) -> Path:
    """Resolve absolute paths directly and relative paths against repo root."""
    p = Path(path_like)
    return p if p.is_absolute() else (repo_root() / p)


def ensure_dir(path_like: str | Path) -> Path:
    """Create a directory (including parents) and return the normalized path."""
    p = resolve_repo_path(path_like)
    p.mkdir(parents=True, exist_ok=True)
    return p
