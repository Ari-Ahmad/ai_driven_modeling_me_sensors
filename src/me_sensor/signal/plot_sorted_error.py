#!/usr/bin/env python3
"""Sorted absolute-percent-error plot from the analyzer pointwise table."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from me_sensor.common.plotting import save_figure_formats

DEFAULT_OUTPUT_DIR = Path("outputs/signal")
DEFAULT_TABLE_REL = Path("tables/preds_with_relative_errors_pointwise.csv")
DEFAULT_RESULTS_CSV = None
DEFAULT_OUT_DIRNAME = "sorted_error"

DEFAULT_COL_ABS_ERR = "abs_pct_error"

FIGSIZE_SMALL = (3.15, 2.36)
LABELSIZE = 10
LEGENDSIZE = 9


plt.rcParams.update(
    {
        "text.usetex": False,
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "figure.dpi": 300,
    }
)


def safe_save_csv(df: pd.DataFrame, path: Path, max_tries: int = 5) -> Path:
    """Write CSV; on PermissionError fall back to a numbered, then timestamped, sibling path."""
    path = Path(path)
    base, ext = os.path.splitext(str(path))
    for i in range(max_tries):
        try_path = Path(path) if i == 0 else Path(f"{base}_v{i}{ext}")
        try:
            try_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(try_path, index=False)
            return try_path
        except PermissionError:
            if i == max_tries - 1:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                final_path = Path(f"{base}_{ts}{ext}")
                final_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(final_path, index=False)
                return final_path
    return path


def discover_latest_figures_session(output_dir: Path) -> Path:
    figures_root = Path(output_dir) / "figures"
    if not figures_root.exists():
        raise FileNotFoundError(f"Figures root not found: {figures_root}")
    candidate_table = figures_root / DEFAULT_TABLE_REL
    if candidate_table.exists():
        return figures_root
    sessions = [p for p in figures_root.iterdir() if p.is_dir()]
    good = [rd for rd in sessions if (rd / DEFAULT_TABLE_REL).exists()]
    if not good:
        raise FileNotFoundError(
            f"No figures session containing '{DEFAULT_TABLE_REL}' under: {figures_root}"
        )
    good.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return good[0]


def make_sorted_abs_error_plot(
    df: pd.DataFrame,
    out_dir: Path,
    col_abs_err: str = DEFAULT_COL_ABS_ERR,
    overview_basename: str = "sorted_abs_percent_error_per_point",
    show_90pct: bool = True,
) -> pd.DataFrame:

    if col_abs_err not in df.columns:
        raise KeyError(
            f"Column '{col_abs_err}' is missing in DataFrame. Available: {list(df.columns)}"
        )

    SPLIT_COLORS = {"train": "#4477AA", "val": "#EE6677", "test": "#228833", "all": "#BBBBBB"}
    SPLIT_ORDER = ["train", "val", "test", "all"]

    has_split = "split" in df.columns

    vals = df[col_abs_err].dropna().values
    if vals.size == 0:
        print(f"[WARN] No values available in column {col_abs_err}.")
        return pd.DataFrame(columns=[col_abs_err])

    df_plot = (
        df[[col_abs_err] + (["split"] if has_split else [])].dropna(subset=[col_abs_err]).copy()
    )
    df_plot = df_plot.sort_values(col_abs_err, ascending=True).reset_index(drop=True)
    df_plot["_rank"] = np.arange(len(df_plot))
    n_points = len(df_plot)

    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)

    SPLIT_SIZES = {"train": 42, "val": 42, "test": 65, "all": 42}

    if has_split:
        splits_present = [s for s in SPLIT_ORDER if s in df_plot["split"].unique()]
        for sp in splits_present:
            sub = df_plot[df_plot["split"] == sp]
            is_test = sp == "test"
            ax.scatter(
                sub["_rank"],
                sub[col_abs_err],
                s=SPLIT_SIZES.get(sp, 18),
                alpha=0.9 if is_test else 0.65,
                color=SPLIT_COLORS.get(sp, "#999999"),
                marker="^" if is_test else "o",
                label=sp,
                zorder=4 if is_test else 3,
                linewidths=0.6 if is_test else 0,
                edgecolors="white" if is_test else "none",
            )
    else:
        ax.scatter(
            df_plot["_rank"],
            df_plot[col_abs_err],
            s=18,
            alpha=0.7,
            color="#555555",
            label="all",
            zorder=3,
            linewidths=0,
        )

    if show_90pct and n_points > 0:
        q90 = float(np.nanpercentile(vals, 90.0))
        idx90 = int(np.searchsorted(df_plot[col_abs_err].values, q90, side="left"))
        ax.axvspan(idx90, n_points - 1, alpha=0.10, color="#AAAAAA", label="worst 10%")
        x_text = max(0, int(idx90 - 0.15 * n_points))
        y_text = q90 * 1.05 if q90 != 0 else (float(np.nanmax(vals)) * 0.05 + 1e-6)
        ax.annotate(
            f"90th pct: {q90:.2f}%",
            xy=(idx90, q90),
            xytext=(x_text, y_text),
            arrowprops=dict(arrowstyle="->", lw=0.8),
            fontsize=8,
            ha="right",
        )

    ax.set_xlabel("Data points (sorted by error)", fontsize=LABELSIZE)
    ax.set_ylabel("Absolute relative error (%)", fontsize=LABELSIZE)
    ax.legend(fontsize=LEGENDSIZE, frameon=False, loc="upper left")
    ax.set_xlim(-0.5, n_points - 0.5)
    ax.margins(y=0.05)
    ax.grid(False)

    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.minorticks_on()

    fig.tight_layout(pad=0.2)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure_formats(fig, out_dir / overview_basename)
    plt.close(fig)

    required_cols = ["Biasfield_mT", "Voltage_V", "true_Signal_V", "pred_Signal_V", col_abs_err]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        keep_cols = [c for c in df.columns if c in (["Biasfield_mT", "Voltage_V", col_abs_err])]
        df_sorted = (
            df[keep_cols].dropna(subset=[col_abs_err]).sort_values(col_abs_err, ascending=True)
        )
    else:
        df_sorted = (
            df[required_cols].dropna(subset=[col_abs_err]).sort_values(col_abs_err, ascending=True)
        )

    table_path = safe_save_csv(df_sorted, out_dir / "sorted_abs_relative_errors_all_points.csv")
    print(f"[INFO] Table saved: {table_path}")

    return df_sorted


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Replot sorted absolute percentage error from analyzer pointwise CSV (Illustrator-friendly)."
    )

    ap.add_argument(
        "--results-csv",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help="Path to preds_with_relative_errors_pointwise.csv. If omitted, auto-discover under --output-dir.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root (contains figures/). Default: outputs/signal",
    )
    ap.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Specific figures session dir. Default: latest under <output-dir>/figures/.",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Unused for sorted-error; accepted for plot_all.py compatibility.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"Output directory. Default: <figures-dir>/{DEFAULT_OUT_DIRNAME}",
    )
    ap.add_argument(
        "--col",
        type=str,
        default=DEFAULT_COL_ABS_ERR,
        help=f"Column for absolute percent error (default: {DEFAULT_COL_ABS_ERR}).",
    )
    ap.add_argument(
        "--no-90pct",
        action="store_true",
        help="Disable 90th percentile annotation/shading.",
    )
    ap.add_argument(
        "--basename",
        type=str,
        default="sorted_abs_percent_error_per_point",
        help="Base filename (without extension) for output plot files.",
    )

    return ap.parse_args()


def main():
    args = parse_args()

    if args.results_csv is not None:
        results_csv = Path(args.results_csv).resolve()
        if not results_csv.exists():
            raise FileNotFoundError(f"--results-csv not found: {results_csv}")
        figures_session = (
            results_csv.parents[1] if results_csv.parent.name == "tables" else results_csv.parent
        )
    else:
        if args.figures_dir is not None:
            figures_session = Path(args.figures_dir).resolve()
        else:
            figures_session = discover_latest_figures_session(Path(args.output_dir))
        results_csv = figures_session / DEFAULT_TABLE_REL
        if not results_csv.exists():
            raise FileNotFoundError(f"Expected analyzer table not found: {results_csv}")

    print(f"[INFO] Loading: {results_csv}")
    df = pd.read_csv(results_csv)
    print(f"[INFO] {len(df)} rows loaded.")

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir is not None
        else (figures_session / DEFAULT_OUT_DIRNAME)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    make_sorted_abs_error_plot(
        df,
        out_dir=out_dir,
        col_abs_err=str(args.col),
        overview_basename=str(args.basename),
        show_90pct=not bool(args.no_90pct),
    )

    print("\nDone. Illustrator-compatible plot (4 major ticks and minor ticks) saved to:")
    print(f"   {out_dir.resolve()}")


if __name__ == "__main__":
    main()
