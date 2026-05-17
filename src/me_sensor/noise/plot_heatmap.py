"""nRMSE heatmap over the measured (B0, u_ex) grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import (
    compute_curve_level_table,
    default_output_root,
    default_run_dir,
    load_split_predictions,
    make_output_dir,
)

apply_illustrator_style()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="nRMSE heatmap (Bias x Voltage) for train_fit_1overf_mlp."
    )
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument(
        "--nrmse-table",
        type=Path,
        default=None,
        help=(
            "Optional path to curve_level_errors__nrmse_and_pct.csv. If not set, uses "
            "plots_noise_fit_1overf/nrmse/curve_level_errors__nrmse_and_pct.csv when available."
        ),
    )
    p.add_argument("--predictions-csv", type=Path, default=None)
    p.add_argument(
        "--split",
        type=str,
        default="test",
        help="Fallback split if nrmse table is missing; use 'test' to evaluate on held-out test data only.",
    )
    p.add_argument("--pred-delimiter", type=str, default=";")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--basename", type=str, default="heatmap_nrmse_matrix_biasX_voltageY")
    p.add_argument("--cmap", type=str, default="viridis")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "heatmap").resolve()
    )
    make_output_dir(out_dir)

    if args.nrmse_table is not None:
        nrmse_table_path = Path(args.nrmse_table).resolve()
    else:
        nrmse_table_path = (
            default_output_root(run_dir) / "nrmse" / "curve_level_errors__nrmse_and_pct.csv"
        ).resolve()

    if nrmse_table_path.exists():
        curve_df = pd.read_csv(nrmse_table_path)
    else:
        # Fallback: compute from split predictions if no curve-level table exists.
        df = load_split_predictions(
            run_dir=run_dir,
            predictions_csv=args.predictions_csv,
            split=args.split,
            delimiter=args.pred_delimiter,
        )
        curve_df = compute_curve_level_table(df)
    if curve_df.empty:
        raise ValueError("Curve table is empty.")

    bias_col = None
    for c in ["Biasfield_mT", "bias_field_mT_mean", "bias_field_mT_abs_mean"]:
        if c in curve_df.columns:
            bias_col = c
            break
    volt_col = None
    for c in ["Voltage_V", "voltage_v_mean"]:
        if c in curve_df.columns:
            volt_col = c
            break
    nrmse_col = None
    for c in ["NRMSE_pct", "nrmse_percent"]:
        if c in curve_df.columns:
            nrmse_col = c
            break
    if bias_col is None or volt_col is None or nrmse_col is None:
        raise ValueError(
            "Could not resolve required columns for heatmap. "
            f"Have columns: {list(curve_df.columns)}"
        )

    curve_df = curve_df.copy()
    curve_df["_bias_plot"] = pd.to_numeric(curve_df[bias_col], errors="coerce").round(6)
    curve_df["_volt_plot"] = pd.to_numeric(curve_df[volt_col], errors="coerce").round(6)

    pivot = curve_df.pivot_table(
        index="_volt_plot",
        columns="_bias_plot",
        values=nrmse_col,
        aggfunc="mean",
    )
    pivot.index = np.round(pivot.index.to_numpy(dtype=float), 6)
    pivot.columns = np.round(pivot.columns.to_numpy(dtype=float), 6)
    # Voltage ascending; bias ordered by descending |bias| to match older workflow visuals.
    pivot = pivot.sort_index(axis=0, ascending=True)
    if len(pivot.columns) > 0:
        cols_sorted = sorted([float(v) for v in pivot.columns], key=lambda x: abs(x), reverse=True)
        pivot = pivot.reindex(columns=cols_sorted)
    if pivot.empty:
        raise ValueError("Heatmap pivot is empty.")

    ylabels = [f"{float(v):.3f}" for v in pivot.index.to_numpy(dtype=float)]

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    im = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap=str(args.cmap),
        aspect="auto",
        interpolation="nearest",
        origin="upper",
    )
    ax.set_xticks([])
    ax.tick_params(
        axis="x",
        which="both",
        bottom=False,
        top=False,
        labelbottom=False,
    )
    ax.set_yticks(np.arange(len(ylabels), dtype=int))
    ax.set_yticklabels(ylabels)
    ax.tick_params(
        axis="y",
        which="both",
        left=True,
        right=False,
        labelleft=True,
    )
    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("Voltage [V]")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("nRMSE [%]")
    cbar.ax.minorticks_off()

    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_dir / args.basename, dpi=600)
    plt.close(fig)

    pivot_csv = out_dir / "nrmse_heatmap_matrix.csv"
    pivot.to_csv(pivot_csv, index=True)
    print(f"Saved: {pivot_csv}")
    print(f"Saved: {out_dir / (args.basename + '.png')}")
    print(f"Saved: {out_dir / (args.basename + '.svg')}")
    print(f"Saved: {out_dir / (args.basename + '.pdf')}")


if __name__ == "__main__":
    main()
