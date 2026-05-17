#!/usr/bin/env python3
"""Parity plots (true vs predicted Signal) from the analyzer pointwise table."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from me_sensor.common.plotting import save_figure_formats

DEFAULT_OUTPUT_DIR = Path("outputs/signal")
DEFAULT_TABLE_REL = Path("tables/preds_with_relative_errors_pointwise.csv")
DEFAULT_OUT_SUBDIR = "parity"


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
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "figure.dpi": 300,
    }
)

FIGSIZE_SQUARE = (3.15, 3.15)
LABELSIZE = 10
LEGENDSIZE = 9
EPS = 1e-12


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


SPLIT_COLORS = {"train": "#4477AA", "val": "#EE6677", "test": "#228833", "all": "#BBBBBB"}
SPLIT_MARKERS = {"train": "o", "val": "s", "test": "^", "all": "o"}
SPLIT_ORDER = ["train", "val", "test", "all"]


def make_parity_plots(df: pd.DataFrame, out_dir: Path, by_voltage: bool = False) -> None:
    required = ["true_Signal_V", "pred_Signal_V"]
    for c in required:
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' missing. Found: {list(df.columns)}")

    has_split = "split" in df.columns

    df_clean = df.copy()
    df_clean["true_Signal_V"] = pd.to_numeric(df_clean["true_Signal_V"], errors="coerce")
    df_clean["pred_Signal_V"] = pd.to_numeric(df_clean["pred_Signal_V"], errors="coerce")
    df_clean = df_clean.dropna(subset=["true_Signal_V", "pred_Signal_V"])

    if df_clean.empty:
        raise ValueError("No valid numeric data found for true/pred columns after cleaning.")

    y_true = df_clean["true_Signal_V"].to_numpy(dtype=float)
    y_pred = df_clean["pred_Signal_V"].to_numpy(dtype=float)

    scale = max(float(np.nanmax(np.abs(y_true))), float(np.nanmax(np.abs(y_pred))), EPS)
    df_clean["_yt_norm"] = df_clean["true_Signal_V"] / scale
    df_clean["_yp_norm"] = df_clean["pred_Signal_V"] / scale

    # Report R^2 on the test split when available; otherwise fall back to the whole table.
    if has_split and "test" in df_clean["split"].unique():
        df_r2 = df_clean[df_clean["split"] == "test"]
        r2_label = "$R^2$ (test)"
    else:
        df_r2 = df_clean
        r2_label = "$R^2$"
    r2 = float(
        r2_score(
            df_r2["true_Signal_V"].to_numpy(dtype=float),
            df_r2["pred_Signal_V"].to_numpy(dtype=float),
        )
    )

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    if has_split:
        splits_present = [s for s in SPLIT_ORDER if s in df_clean["split"].unique()]
        for sp in splits_present:
            sub = df_clean[df_clean["split"] == sp]
            ax.scatter(
                sub["_yt_norm"],
                sub["_yp_norm"],
                alpha=0.7,
                s=14,
                color=SPLIT_COLORS.get(sp, "#999999"),
                marker=SPLIT_MARKERS.get(sp, "o"),
                label=sp,
                zorder=3,
            )
    else:
        ax.scatter(df_clean["_yt_norm"], df_clean["_yp_norm"], alpha=0.5, s=12)

    mn = float(min(df_clean["_yt_norm"].min(), df_clean["_yp_norm"].min()))
    mx = float(max(df_clean["_yt_norm"].max(), df_clean["_yp_norm"].max()))
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=0.8, label="Perfect parity")

    ax.set_xlabel("True Signal (normalized)", fontsize=LABELSIZE)
    ax.set_ylabel("Predicted Signal (normalized)", fontsize=LABELSIZE)

    ax.text(
        0.97,
        0.97,
        f"{r2_label} = {r2:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.7),
    )

    if has_split:
        ax.legend(fontsize=LEGENDSIZE, frameon=False, loc="upper left")

    ax.set_xlim(mn, mx)
    ax.set_ylim(mn, mx)
    ax.grid(False)
    fig.tight_layout(pad=0.2)

    save_figure_formats(fig, out_dir / "parity_plot__global_normalized")
    plt.close(fig)

    if by_voltage:
        if "Voltage_V" not in df.columns:
            print(
                "[INFO] by_voltage=True, but column Voltage_V not found -> skip per-voltage plots."
            )
            return

        df_local = df.copy()
        df_local["true_Signal_V"] = pd.to_numeric(df_local["true_Signal_V"], errors="coerce")
        df_local["pred_Signal_V"] = pd.to_numeric(df_local["pred_Signal_V"], errors="coerce")
        df_local["Voltage_V"] = pd.to_numeric(df_local["Voltage_V"], errors="coerce")
        df_local = df_local.dropna(subset=["true_Signal_V", "pred_Signal_V", "Voltage_V"])

        volts = np.sort(df_local["Voltage_V"].unique())
        for v in volts:
            sub = df_local[df_local["Voltage_V"] == v]
            if sub.empty:
                continue

            yt = sub["true_Signal_V"].to_numpy(dtype=float)
            yp = sub["pred_Signal_V"].to_numpy(dtype=float)
            if yt.size < 2:
                continue

            r2_v = float(r2_score(yt, yp))

            fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
            ax.scatter(yt, yp, alpha=0.6, s=15)
            mnv = float(min(np.nanmin(yt), np.nanmin(yp)))
            mxv = float(max(np.nanmax(yt), np.nanmax(yp)))
            ax.plot([mnv, mxv], [mnv, mxv], "k--", linewidth=0.8, label="Perfect parity")

            ax.set_xlabel("True Signal [V]", fontsize=LABELSIZE)
            ax.set_ylabel("Predicted Signal [V]", fontsize=LABELSIZE)
            ax.set_title(f"Voltage = {v:.6g} V (n={len(sub)})", fontsize=LABELSIZE)

            ax.text(
                0.97,
                0.97,
                f"$R^2$ = {r2_v:.4f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.7),
            )

            ax.legend(fontsize=LEGENDSIZE, frameon=False, loc="upper left")

            ax.set_xlim(mnv, mxv)
            ax.set_ylim(mnv, mxv)
            ax.grid(False)
            fig.tight_layout(pad=0.2)

            fname = f"parity_plot__voltage_{str(v).replace('.', 'p').replace('-', 'm')}"
            save_figure_formats(fig, out_dir / fname)
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate Illustrator-compatible parity plots (with R^2) from analyzer CSV."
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
        help="Unused for parity plot; accepted for plot_all.py compatibility.",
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
        "--by-voltage",
        action="store_true",
        help="Also create parity plots per Voltage_V (raw scale).",
    )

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

    print("[INFO] Figures session:", figures_session)
    print("[INFO] Reading:", input_csv)
    print("[INFO] Writing to:", out_dir)

    df = pd.read_csv(input_csv)
    make_parity_plots(df, out_dir, by_voltage=bool(args.by_voltage))

    print("\nDone! Illustrator-compatible parity plots saved under:")
    print("   ", out_dir.resolve())


if __name__ == "__main__":
    main()
