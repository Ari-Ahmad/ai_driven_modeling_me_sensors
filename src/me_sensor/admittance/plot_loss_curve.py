#!/usr/bin/env python3

"""Train+val loss curve (log-y) for the admittance MLP, exported as PNG/SVG/PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from me_sensor.common.plotting import (  # noqa: E402
    apply_illustrator_style,
    save_figure_formats,
)

apply_illustrator_style()

EPS = 1e-12

DEFAULT_OUTPUT_DIR = Path("outputs/admittance")
DEFAULT_OUT_SUBDIR = "loss"


def _default_run_dir(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Pick the most recent checkpoint subdirectory under ``output_dir``.

    Falls back to the surrogate root if no ``checkpoints/`` subtree exists,
    so the caller still gets a meaningful path to print in an error.
    """
    root = Path(output_dir) / "checkpoints"
    if root.exists():
        runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        if runs:
            return runs[-1]
    return root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Combined train+val loss curve for the admittance MLP training output."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root (default: outputs/admittance).",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run dir. Default: latest under <output-dir>/checkpoints/.",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Specific figures session dir. Default: <output-dir>/figures/<new-ts>/.",
    )
    p.add_argument(
        "--history-csv",
        type=Path,
        default=None,
        help="Optional explicit history CSV. Default: <run-dir>/history.csv",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"Optional output directory. Default: <figures-dir>/{DEFAULT_OUT_SUBDIR}",
    )
    p.add_argument("--figsize", type=str, default="2.15,2.0")
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def _parse_figsize(text: str) -> tuple[float, float]:
    seg = [s.strip() for s in str(text).split(",") if s.strip()]
    if len(seg) != 2:
        raise ValueError(f"Invalid --figsize '{text}', expected 'W,H'.")
    w = float(seg[0])
    h = float(seg[1])
    if w <= 0 or h <= 0:
        raise ValueError("--figsize values must be > 0.")
    return (w, h)


def safe_positive(arr: np.ndarray, eps: float = EPS) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    out[~np.isfinite(out)] = np.nan
    mask = np.isfinite(out) & (out <= 0.0)
    out[mask] = eps
    return out


def nice_epoch_ticks_small(n_epochs: int) -> list[int]:
    if n_epochs <= 0:
        return []
    if n_epochs >= 1000:
        return list(range(1000, n_epochs + 1, 1000))
    if n_epochs <= 6:
        return list(range(1, n_epochs + 1))
    if n_epochs <= 12:
        return [1, 4, 8, n_epochs]
    if n_epochs <= 30:
        return [1, 10, 20, n_epochs]
    # Longer runs: let MaxNLocator pick the ticks instead of pinning the endpoint.
    return []


def _format_axes(ax, *, x_ticks: list[int], n_epochs: int, use_log_y: bool) -> None:
    if n_epochs > 1:
        ax.set_xlim(1, n_epochs)
    if x_ticks:
        ax.set_xticks(x_ticks)
    else:
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)

    if use_log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(2.0, 5.0), numticks=12))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in cols:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def load_history_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    if not path.exists():
        raise FileNotFoundError(f"History CSV not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"History CSV is empty: {path}")

    train_col = _pick_col(df, ["loss", "train_loss", "train_mse"])
    val_col = _pick_col(df, ["val_loss", "val_mse"])

    if train_col is None:
        raise ValueError(
            f"Could not find train loss column in {path}. "
            "Expected one of: loss, train_loss, train_mse."
        )

    y_train = pd.to_numeric(df[train_col], errors="coerce").to_numpy(dtype=float)
    y_val = None
    if val_col is not None:
        y_val = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=float)
    return y_train, y_val


def _plot_train_val(
    *,
    y_train: np.ndarray,
    y_val: np.ndarray | None,
    out_base: Path,
    ylabel: str,
    figsize: tuple[float, float],
    dpi: int,
) -> tuple[int, bool]:
    y_train = safe_positive(np.asarray(y_train, dtype=float))
    y_val = None if y_val is None else safe_positive(np.asarray(y_val, dtype=float))

    n = int(len(y_train))
    epochs = np.arange(1, n + 1, dtype=int)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(epochs, y_train, linewidth=1.2, label="train")

    has_val = False
    if y_val is not None and len(y_val) == n and np.isfinite(y_val).any():
        ax.plot(epochs, y_val, linewidth=1.2, label="val")
        has_val = True

    xt = nice_epoch_ticks_small(n)
    _format_axes(ax, x_ticks=xt, n_epochs=n, use_log_y=True)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    ax.legend(frameon=False, loc="best", fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.92, bottom=0.16)
    save_figure_formats(fig, out_base, dpi=dpi)
    plt.close(fig)
    return n, has_val


def _resolve_history_csv(run_dir: Path) -> Path:
    candidates = [
        run_dir / "history.csv",
        run_dir / "training_history.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    if args.run_dir is not None:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = _default_run_dir(output_dir).resolve()
    history_csv = (
        Path(args.history_csv).resolve()
        if args.history_csv is not None
        else _resolve_history_csv(run_dir).resolve()
    )

    if args.out_dir is not None:
        out_dir = Path(args.out_dir).resolve()
    elif args.figures_dir is not None:
        out_dir = Path(args.figures_dir).resolve() / DEFAULT_OUT_SUBDIR
    else:
        ts_now = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_dir = (output_dir / "figures" / ts_now / DEFAULT_OUT_SUBDIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    figsize = _parse_figsize(args.figsize)
    y_train, y_val = load_history_csv(history_csv)

    n_shown, has_val = _plot_train_val(
        y_train=y_train,
        y_val=y_val,
        out_base=out_dir / "loss_curve_train_vs_val_log_all_epochs",
        ylabel="loss",
        figsize=figsize,
        dpi=int(args.dpi),
    )

    print("[INFO] run_dir:", run_dir)
    print("[INFO] history_csv:", history_csv)
    print("[INFO] out_dir:", out_dir)
    print(f"[OK] Saved loss plot (val included: {has_val}, epochs shown: {n_shown})")


if __name__ == "__main__":
    main()
