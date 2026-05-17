"""Reproducibility bundle and seeding helpers shared across surrogates.

Writes a ``pip_freeze.txt`` and ``repro_manifest.json`` (git commit,
CLI args, seed, environment, SHA-256 of input CSV and produced files)
next to each run, plus the seeding helpers used by the trainers. This
module does not import torch or tensorflow at import time -- the
framework-specific bits live inside ``seed_torch`` / ``seed_keras``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def seed_torch(seed: int, deterministic: bool = True) -> None:
    """Seed random, NumPy and PyTorch; optionally pin cuDNN to deterministic."""
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def seed_keras(seed: int) -> None:
    """Seed random, NumPy and TensorFlow. TF is imported lazily so the
    sklearn-fallback path in signal/train keeps working without it."""
    np.random.seed(seed)
    random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonify(value: Any) -> Any:
    """Recursively coerce Paths and numpy scalars to JSON-friendly types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonify(v) for v in value]
    return value


def _run_capture(cmd: Sequence[str], cwd: Path) -> dict[str, str | int]:
    try:
        proc = subprocess.run(
            list(cmd), cwd=str(cwd), capture_output=True, text=True, check=False
        )
        return {
            "returncode": int(proc.returncode),
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "cmd": " ".join(cmd),
        }
    except Exception as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc), "cmd": " ".join(cmd)}


def collect_git_info(cwd: Path) -> dict[str, object]:
    top = _run_capture(["git", "rev-parse", "--show-toplevel"], cwd=cwd)
    if int(top["returncode"]) != 0:
        return {"available": False, "error": str(top["stderr"])}

    repo_root = Path(str(top["stdout"]))
    head = _run_capture(["git", "rev-parse", "HEAD"], cwd=repo_root)
    short_head = _run_capture(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    status = _run_capture(["git", "status", "--porcelain"], cwd=repo_root)
    branch = _run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)

    return {
        "available": True,
        "repo_root": str(repo_root),
        "branch": str(branch["stdout"]) if int(branch["returncode"]) == 0 else "",
        "commit": str(head["stdout"]) if int(head["returncode"]) == 0 else "",
        "commit_short": str(short_head["stdout"]) if int(short_head["returncode"]) == 0 else "",
        "is_dirty": bool(str(status["stdout"]).strip()),
        "status_porcelain": str(status["stdout"]),
    }


def save_pip_freeze(path: Path) -> dict[str, object]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        path.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")
        return {"ok": False, "returncode": -1, "error": str(exc)}

    if proc.returncode == 0:
        text = proc.stdout if proc.stdout.strip() else "# pip freeze returned no packages\n"
    else:
        text = f"# pip freeze failed with return code {proc.returncode}\n# stderr:\n{proc.stderr}\n"
    path.write_text(text, encoding="utf-8")
    return {"ok": bool(proc.returncode == 0), "returncode": int(proc.returncode)}


def collect_environment_info(
    *,
    framework_versions: Mapping[str, str] | None = None,
    device: str | None = None,
) -> dict[str, object]:
    """Interpreter, platform and (caller-supplied) framework versions.

    ``framework_versions`` is e.g. ``{"torch": "2.3.1"}`` or
    ``{"tensorflow": "2.15.0"}``; we don't import either framework here.
    """
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "frameworks": dict(framework_versions or {}),
        "selected_device": str(device) if device is not None else "",
    }


def save_repro_bundle(
    *,
    out_dir: Path,
    input_csv: Path,
    args_namespace: argparse.Namespace,
    seed: int,
    deterministic: bool,
    produced_files: Sequence[Path],
    copy_input_csv: bool = False,
    framework_versions: Mapping[str, str] | None = None,
    device: str | None = None,
    split_files: Mapping[str, str] | None = None,
    script_path: Path | None = None,
) -> dict[str, object]:
    """Write ``pip_freeze.txt`` and ``repro_manifest.json`` into ``out_dir``.

    Every path in ``produced_files`` is SHA-256-hashed into the manifest.
    ``split_files`` is a small filename map carried through verbatim so
    reviewers can locate the train/val/test indices this run wrote out.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    input_csv_sha256 = file_sha256(input_csv)
    copied_input_csv = ""
    if copy_input_csv:
        dst = out_dir / input_csv.name
        if dst.resolve() != input_csv.resolve():
            shutil.copy2(input_csv, dst)
        copied_input_csv = dst.name

    pip_freeze_path = out_dir / "pip_freeze.txt"
    pip_freeze_info = save_pip_freeze(pip_freeze_path)

    if script_path is None:
        script_path = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else Path.cwd()
    script_sha = file_sha256(script_path) if script_path.is_file() else ""
    git_info = collect_git_info(script_path.parent if script_path.is_file() else Path.cwd())

    artifact_hashes: dict[str, str] = {}
    for p in produced_files:
        if p.exists() and p.is_file():
            artifact_hashes[p.name] = file_sha256(p)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "args": jsonify(vars(args_namespace)),
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "script": {"path": str(script_path), "sha256": script_sha},
        "input_csv": {
            "path": str(Path(input_csv).resolve()),
            "sha256": input_csv_sha256,
            "copied_filename": copied_input_csv,
        },
        "split_files": dict(split_files or {}),
        "pip_freeze": {"filename": pip_freeze_path.name, **pip_freeze_info},
        "environment": collect_environment_info(
            framework_versions=framework_versions, device=device
        ),
        "git": git_info,
        "artifact_sha256": artifact_hashes,
    }
    manifest_path = out_dir / "repro_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {
        "enabled": True,
        "dir": str(out_dir),
        "manifest": str(manifest_path),
        "pip_freeze": str(pip_freeze_path),
        "copied_input_csv": copied_input_csv,
    }
