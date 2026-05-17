"""Rank-sorted nRMSE curve with configurable percentile bands."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import (
    compute_curve_level_table,
    default_output_root,
    default_run_dir,
    export_examples_by_band,
    load_split_predictions,
    make_output_dir,
    parse_float_list,
    parse_percentile_bands,
)

apply_illustrator_style()


DEFAULT_BANDS_TEXT = "best:0:10,mid:30:50,worst:90:100"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sorted nRMSE plot and tables for train_fit_1overf_mlp."
    )
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument("--predictions-csv", type=Path, default=None)
    p.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split to use from predictions_all.csv. Use 'all' to match original workflow behavior.",
    )
    p.add_argument("--pred-delimiter", type=str, default=";")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--basename", type=str, default="nrmse_per_curve__sorted_percent")
    p.add_argument("--percentile-bands", type=str, default=DEFAULT_BANDS_TEXT)
    p.add_argument("--n-examples-per-band", type=int, default=12)
    p.add_argument(
        "--mark-percentiles",
        type=str,
        default="5,40,95",
        help="Comma-separated percentile positions to mark on the sorted nRMSE plot.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "nrmse").resolve()
    )
    make_output_dir(out_dir)

    df = load_split_predictions(
        run_dir=run_dir,
        predictions_csv=args.predictions_csv,
        split=args.split,
        delimiter=args.pred_delimiter,
    )
    curve_df = compute_curve_level_table(df)
    if curve_df.empty:
        raise ValueError("Curve table is empty.")

    curve_csv = out_dir / "curve_level_errors__nrmse_and_pct.csv"
    sorted_csv = out_dir / "nrmse_with_percentiles__sorted.csv"
    curve_df.to_csv(curve_csv, index=False)
    curve_df.to_csv(sorted_csv, index=False)

    bands = parse_percentile_bands(args.percentile_bands)
    if not bands:
        bands = parse_percentile_bands(DEFAULT_BANDS_TEXT)
    example_paths = export_examples_by_band(
        curve_df=curve_df,
        bands=bands,
        n_examples_per_band=int(args.n_examples_per_band),
        out_dir=out_dir,
    )

    y = curve_df["nrmse_percent"].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=int)
    pct = curve_df["nrmse_percentile"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    worst_mask = pct >= 90.0
    if np.any(worst_mask) and x.size > 0:
        worst_start = float(x[int(np.argmax(worst_mask))])
        worst_end = float(x[-1])
        ax.axvspan(worst_start, worst_end, alpha=0.12, zorder=0, label="worst 10%")
    ax.plot(x, y, linewidth=1.4, label="sorted nRMSE", zorder=2)
    ax.margins(x=0)

    mark_percentiles = parse_float_list(args.mark_percentiles)
    if mark_percentiles:
        target_colors = ["tab:green", "tab:orange", "tab:red"]
        for i, p_mark in enumerate(mark_percentiles):
            idx = int(np.argmin(np.abs(pct - float(p_mark))))
            xm = int(x[idx])
            ym = float(y[idx])
            ax.scatter(
                [xm],
                [ym],
                marker="o",
                s=55,
                color=target_colors[i % len(target_colors)],
                edgecolors="k",
                linewidths=0.5,
                zorder=6,
                label=f"p~{pct[idx]:.1f}%",
            )
            ax.annotate(
                f"{pct[idx]:.0f}%",
                xy=(xm, ym),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color=target_colors[i % len(target_colors)],
                zorder=7,
            )

    ax.tick_params(which="major", direction="in", top=True, right=True, labelsize=9)
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax.tick_params(which="minor", direction="in", top=True, right=True)
    ax.set_xlabel("Curve index (sorted)")
    ax.set_ylabel("nRMSE [%]")
    ax.set_ylim(bottom=0.0)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_dir / args.basename, dpi=600)
    plt.close(fig)

    print(f"Saved: {curve_csv}")
    print(f"Saved: {sorted_csv}")
    for p in example_paths:
        print(f"Saved: {p}")
    print(f"Saved: {out_dir / (args.basename + '.png')}")
    print(f"Saved: {out_dir / (args.basename + '.svg')}")
    print(f"Saved: {out_dir / (args.basename + '.pdf')}")


if __name__ == "__main__":
    main()
