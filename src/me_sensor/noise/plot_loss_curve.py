#!/usr/bin/env python3

"""Train/val loss curve (log y) for the NSD MLP training history.

Renders a single combined train+val loss plot per run into the
``loss/`` subdirectory under the analyser figures session. Exports the
plot in PNG, SVG, and PDF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import default_run_dir as _default_run_dir

apply_illustrator_style()

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=("Combined train+val loss curve for an NSD MLP training run.")
    )
    p.add_argument("--run-dir", type=Path, default=_default_run_dir())
    p.add_argument(
        "--history-csv",
        type=Path,
        default=None,
        help="Optional explicit history CSV. Default: <run-dir>/training_history.csv",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <run-dir>/analysis_plots_unified_style",
    )
    p.add_argument(
        "--max-epochs-to-plot",
        type=int,
        default=0,
        help="Number of epochs to show; <=0 means full history (default: 0).",
    )
    p.add_argument("--figsize", type=str, default="2.15,2.0")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument(
        "--use-log-y-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use log y-scale for loss plots (default: true).",
    )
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


def add_mirror_ticks(ax, x_ticks: list[int] | None = None) -> None:
    ax_top = ax.secondary_xaxis("top")
    ax_right = ax.secondary_yaxis("right")
    if x_ticks is not None:
        ax_top.set_xticks(x_ticks)
    ax_right.set_yticks(ax.get_yticks())
    ax_top.set_xticklabels([""] * len(ax_top.get_xticks()))
    ax_right.set_yticklabels([""] * len(ax_right.get_yticks()))
    ax_top.tick_params(direction="in", labelsize=0)
    ax_right.tick_params(direction="in", labelsize=0)


def safe_positive(arr: np.ndarray, eps: float = EPS) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    out[~np.isfinite(out)] = np.nan
    mask = np.isfinite(out) & (out <= 0.0)
    out[mask] = eps
    return out


def nice_epoch_ticks_small(n_epochs: int) -> list[int]:
    if n_epochs <= 0:
        return []
    if n_epochs <= 6:
        return list(range(1, n_epochs + 1))
    if n_epochs <= 12:
        return [1, 3, 6, 9, n_epochs]
    if n_epochs <= 30:
        return [1, 5, 10, 15, 20, 25, n_epochs]
    # For long runs use auto-located major ticks (cleaner than forcing endpoints).
    return []


def slice_epochs(arr: np.ndarray, max_epochs: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if max_epochs is None or int(max_epochs) <= 0:
        return arr
    return arr[: min(len(arr), int(max_epochs))]


def _format_axes(ax, *, x_ticks: list[int], n_epochs: int, use_log_y: bool) -> None:
    if n_epochs > 1:
        ax.set_xlim(1, n_epochs)
    if x_ticks:
        ax.set_xticks(x_ticks)
    else:
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))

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


def load_history_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if not path.exists():
        raise FileNotFoundError(f"History CSV not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"History CSV is empty: {path}")

    train_col = _pick_col(df, ["train_mse", "loss", "train_loss"])
    val_col = _pick_col(df, ["val_mse", "val_loss"])
    lr_col = _pick_col(df, ["lr", "learning_rate"])

    if train_col is None:
        raise ValueError(
            f"Could not find train loss column in {path}. "
            "Expected one of: train_mse, loss, train_loss."
        )

    y_train = pd.to_numeric(df[train_col], errors="coerce").to_numpy(dtype=float)
    y_val = None
    if val_col is not None:
        y_val = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=float)
    y_lr = None
    if lr_col is not None:
        y_lr = pd.to_numeric(df[lr_col], errors="coerce").to_numpy(dtype=float)
    return y_train, y_val, y_lr


def _plot_train_val(
    *,
    y_train: np.ndarray,
    y_val: np.ndarray | None,
    out_base: Path,
    ylabel: str,
    use_log_y: bool,
    max_epochs: int,
    figsize: tuple[float, float],
    dpi: int,
) -> tuple[int, bool]:
    y_train = slice_epochs(y_train, max_epochs)
    y_val = None if y_val is None else slice_epochs(y_val, max_epochs)
    y_train = np.asarray(y_train, dtype=float)
    y_val = None if y_val is None else np.asarray(y_val, dtype=float)

    if use_log_y:
        y_train = safe_positive(y_train)
        if y_val is not None:
            y_val = safe_positive(y_val)

    n = int(len(y_train))
    epochs = np.arange(1, n + 1, dtype=int)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(epochs, y_train, linewidth=1.2, label="train")

    has_val = False
    if y_val is not None and len(y_val) == n and np.isfinite(y_val).any():
        ax.plot(epochs, y_val, linewidth=1.2, label="val")
        has_val = True

    xt = nice_epoch_ticks_small(n)
    _format_axes(ax, x_ticks=xt, n_epochs=n, use_log_y=use_log_y)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, loc="best", fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.92, bottom=0.16)
    save_figure_formats(fig, out_base, dpi=dpi)
    plt.close(fig)
    return n, has_val


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    history_csv = (
        Path(args.history_csv).resolve()
        if args.history_csv is not None
        else (run_dir / "training_history.csv").resolve()
    )
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (run_dir / "analysis_plots_unified_style").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    figsize = _parse_figsize(args.figsize)
    max_epochs = int(args.max_epochs_to_plot)
    epoch_tag = "all_epochs" if max_epochs <= 0 else f"first{max_epochs}"
    y_train, y_val, y_lr = load_history_csv(history_csv)

    # Combined train+val loss -- the only plot we keep.
    n_shown, has_val = _plot_train_val(
        y_train=y_train,
        y_val=y_val,
        out_base=out_dir / f"loss_curve_train_vs_val_log_{epoch_tag}",
        ylabel="loss",
        use_log_y=bool(args.use_log_y_loss),
        max_epochs=max_epochs,
        figsize=figsize,
        dpi=int(args.dpi),
    )

    # y_lr is intentionally ignored; LR-vs-epoch plot is no longer produced.
    del y_lr

    print("[INFO] run_dir:", run_dir)
    print("[INFO] history_csv:", history_csv)
    print("[INFO] out_dir:", out_dir)
    print(
        f"[OK] Saved loss plot (val included: {has_val}, epochs shown: {n_shown})"
    )


if __name__ == "__main__":
    main()
