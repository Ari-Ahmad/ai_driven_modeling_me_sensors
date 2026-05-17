#!/usr/bin/env python3
"""Heatmap of absolute relative errors over the Biasfield x Voltage grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from me_sensor.common.plotting import save_figure_formats

DEFAULT_OUTPUT_DIR = Path("outputs/signal")
DEFAULT_TABLE_REL = Path("tables/preds_with_relative_errors_pointwise.csv")
DEFAULT_OUT_SUBDIR = "heatmap"

DEFAULT_FIGSIZE = (7.0, 5.0)
DEFAULT_CMAP = "viridis"
LABELSIZE = 10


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
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.dpi": 300,
    }
)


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


def fmt_bias_with_minus(b: float, decimals: int = 3) -> str:
    return f"-{abs(float(b)):.{decimals}f}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate abs relative error heatmap (Bias x Voltage) from analyzer CSV."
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
        help="Unused for heatmap; accepted for plot_all.py compatibility.",
    )
    ap.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional explicit path to preds_with_relative_errors_pointwise.csv.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"Optional output directory. Default: <figures-dir>/{DEFAULT_OUT_SUBDIR}",
    )

    ap.add_argument(
        "--figsize",
        type=str,
        default="7.0,5.0",
        help="Figure size as 'W,H' in inches (default: 7.0,5.0)",
    )
    ap.add_argument(
        "--cmap", type=str, default=DEFAULT_CMAP, help="Matplotlib colormap (default: viridis)"
    )
    ap.add_argument(
        "--agg",
        type=str,
        default="mean",
        choices=["mean", "median"],
        help="Aggregation for multiple points per cell (default: mean)",
    )
    ap.add_argument("--decimals", type=int, default=3, help="Decimals for tick labels (default: 3)")

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if args.input_csv is not None:
        input_csv = Path(args.input_csv).resolve()
        if not input_csv.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_csv}")
        figures_session = (
            input_csv.parents[1] if input_csv.parent.name == "tables" else input_csv.parent
        )
    else:
        if args.figures_dir is not None:
            figures_session = Path(args.figures_dir).resolve()
        else:
            figures_session = discover_latest_figures_session(Path(args.output_dir))
        input_csv = figures_session / DEFAULT_TABLE_REL
        if not input_csv.exists():
            raise FileNotFoundError(f"Expected analyzer table not found: {input_csv}")

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir is not None
        else (figures_session / DEFAULT_OUT_SUBDIR)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        w_str, h_str = [x.strip() for x in str(args.figsize).split(",")]
        figsize = (float(w_str), float(h_str))
    except Exception:
        figsize = DEFAULT_FIGSIZE

    print("[INFO] Figures session:", figures_session)
    print("[INFO] Reading:", input_csv)
    print("[INFO] Writing to:", out_dir)

    df = pd.read_csv(input_csv)
    required_cols = ["Biasfield_mT", "Voltage_V", "abs_pct_error"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Found: {list(df.columns)}")

    df["Biasfield_mT"] = pd.to_numeric(df["Biasfield_mT"], errors="coerce")
    df["Voltage_V"] = pd.to_numeric(df["Voltage_V"], errors="coerce")
    df["abs_pct_error"] = pd.to_numeric(df["abs_pct_error"], errors="coerce")
    df = df.dropna(subset=required_cols).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid rows left after cleaning required columns.")

    import matplotlib.patches as mpatches

    aggfunc = np.mean if args.agg == "mean" else np.median
    decimals = int(args.decimals)
    has_split = "split" in df.columns

    pivot = df.pivot_table(
        index="Voltage_V",
        columns="Biasfield_mT",
        values="abs_pct_error",
        aggfunc=aggfunc,
    )
    pivot = pivot.sort_index(axis=0, ascending=True).sort_index(axis=1, ascending=False)

    bias_vals = list(pivot.columns)
    volt_vals = list(pivot.index)

    vmin = float(np.nanmin(pivot.values))
    vmax = float(np.nanmax(pivot.values))

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        pivot.values,
        cmap=str(args.cmap),
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        vmin=vmin,
        vmax=vmax,
    )

    bias_labels = [fmt_bias_with_minus(b, decimals=decimals) for b in bias_vals]
    volt_labels = [f"{float(v):.{decimals}f}" for v in volt_vals]
    ax.set_xticks(np.arange(len(bias_labels)))
    ax.set_yticks(np.arange(len(volt_labels)))
    ax.set_xticklabels(bias_labels, rotation=45, ha="right", fontsize=LABELSIZE - 1)
    ax.set_yticklabels(volt_labels, fontsize=LABELSIZE - 1)
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xlabel("Bias field [mT]", fontsize=LABELSIZE)
    ax.set_ylabel("Voltage [V]", fontsize=LABELSIZE)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)

    if has_split and "test" in df["split"].unique():
        test_df = df[df["split"] == "test"]
        bias_to_col = {b: i for i, b in enumerate(bias_vals)}
        volt_to_row = {v: i for i, v in enumerate(volt_vals)}
        test_cells = set()
        for _, row in test_df.iterrows():
            b = float(row["Biasfield_mT"])
            v = float(row["Voltage_V"])
            b_key = min(bias_vals, key=lambda x: abs(x - b))
            v_key = min(volt_vals, key=lambda x: abs(x - v))
            test_cells.add((volt_to_row[v_key], bias_to_col[b_key]))
        for row_i, col_i in test_cells:
            rect = mpatches.Rectangle(
                (col_i - 0.5, row_i - 0.5),
                1,
                1,
                linewidth=1.5,
                edgecolor="white",
                facecolor="none",
                zorder=4,
            )
            ax.add_patch(rect)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("|Relative Error| [%]", fontsize=LABELSIZE)
    cb.ax.tick_params(labelsize=LABELSIZE - 1, width=0.6, direction="in")

    fig.tight_layout(pad=0.3)
    out_base = out_dir / "heatmap_abs_rel_error_matrix_biasX_voltageY"
    save_figure_formats(fig, out_base)
    plt.close(fig)

    print("\nDone! Heatmap saved as:")
    print("   ", str(out_base) + ".svg")
    print("   ", str(out_base) + ".pdf")
    print("   ", str(out_base) + ".png")


if __name__ == "__main__":
    main()
