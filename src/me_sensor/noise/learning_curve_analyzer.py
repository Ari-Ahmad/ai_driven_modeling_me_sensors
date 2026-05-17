#!/usr/bin/env python3
"""Aggregate noise-surrogate learning-curve runs and emit trend plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from me_sensor.common.learning_curve_analysis import (
    EPS,
    discover_latest_run_dir,
    ensure_fraction_percent,
    load_meta,
    pick_raw_csv,
    plot_metric,
)

plt.rcParams.update(
    {
        "text.usetex": False,
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "figure.dpi": 300,
    }
)

DEFAULT_OUT_ROOT = Path("outputs/learn_study/noise")


def _pick_first_existing(df_raw: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in df_raw.columns:
            return c
    return None


def ensure_repeat(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "repeat" not in df_raw.columns:
        df_raw["repeat"] = 0
    return df_raw


def ensure_n_train_points(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "n_train_points" in df_raw.columns:
        return df_raw
    if "n_train" in df_raw.columns:
        df_raw["n_train_points"] = df_raw["n_train"].astype(float)
        return df_raw
    raise ValueError("Raw CSV missing n_train_points/n_train column.")


def ensure_rmse(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "rmse" in df_raw.columns:
        return df_raw
    src = _pick_first_existing(df_raw, ("test_rmse",))
    if src is not None:
        df_raw["rmse"] = df_raw[src].astype(float)
        return df_raw
    raise ValueError("Raw CSV missing RMSE column (expected rmse or test_rmse).")


def ensure_r2(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "r2" in df_raw.columns:
        return df_raw
    src = _pick_first_existing(df_raw, ("test_r2_linear", "r2_linear"))
    if src is not None:
        df_raw["r2"] = df_raw[src].astype(float)
        return df_raw
    raise ValueError("Raw CSV missing R2 column (expected r2 or test_r2_linear).")


def ensure_mae(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "mae" in df_raw.columns:
        return df_raw
    src = _pick_first_existing(df_raw, ("test_mae",))
    if src is not None:
        df_raw["mae"] = df_raw[src].astype(float)
    return df_raw


def ensure_nrmse_pct(df_raw: pd.DataFrame, meta: dict[str, Any]) -> pd.DataFrame:
    if "nrmse_pct" in df_raw.columns:
        return df_raw

    src = _pick_first_existing(df_raw, ("test_nrmse_percent", "nrmse_percent"))
    if src is not None:
        df_raw["nrmse_pct"] = df_raw[src].astype(float)
        return df_raw

    rms_true_test = None
    if isinstance(meta, dict):
        fixed = meta.get("fixed_test", {})
        if isinstance(fixed, dict):
            rms_true_test = fixed.get("rms_true_test", None)

    if rms_true_test is None and "rms_true_test" in df_raw.columns:
        s = pd.to_numeric(df_raw["rms_true_test"], errors="coerce").dropna()
        if not s.empty:
            rms_true_test = float(s.iloc[0])

    if rms_true_test is None or float(rms_true_test) <= EPS:
        raise ValueError(
            "Cannot compute nRMSE%: missing test_nrmse_percent/nrmse_pct and "
            "missing valid RMS(y_test)."
        )

    if "rmse" not in df_raw.columns:
        raise ValueError("Cannot compute nRMSE%: missing rmse/test_rmse column.")

    df_raw["nrmse_pct"] = 100.0 * (
        pd.to_numeric(df_raw["rmse"], errors="coerce").astype(float) / float(rms_true_test)
    )
    print(f"[INFO] nRMSE% computed from RMSE and RMS(y_test)={float(rms_true_test):g}")
    return df_raw


def maybe_add_r2_log10(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "r2_log10" in df_raw.columns:
        return df_raw
    src = _pick_first_existing(df_raw, ("test_r2_log10",))
    if src is not None:
        df_raw["r2_log10"] = df_raw[src].astype(float)
    return df_raw


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Analyze NSD learning-curve/data-reduction runs.")
    ap.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Root folder containing runs (default: outputs/learn_study/noise)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific run directory. If omitted, uses latest under --out-root.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write outputs. If omitted, writes into run dir.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    run_dir = (
        Path(args.run_dir)
        if args.run_dir is not None
        else discover_latest_run_dir(Path(args.out_root))
    )
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    raw_csv = pick_raw_csv(run_dir)
    meta_json = run_dir / "learning_curve_meta.json"

    out_dir = Path(args.out_dir) if args.out_dir is not None else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "publication_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    report_txt = out_dir / "learning_curve_analysis_report.txt"
    grouped_csv = out_dir / "learning_curve_aggregated_stats.csv"

    print(f"[INFO] Using run dir: {run_dir}")
    print(f"[INFO] Writing outputs to: {out_dir}")

    df_raw = pd.read_csv(raw_csv)
    meta = load_meta(meta_json)

    df_raw = ensure_fraction_percent(df_raw)
    df_raw = ensure_repeat(df_raw)
    df_raw = ensure_n_train_points(df_raw)
    df_raw = ensure_rmse(df_raw)
    df_raw = ensure_r2(df_raw)
    df_raw = ensure_mae(df_raw)
    df_raw = ensure_nrmse_pct(df_raw, meta)
    df_raw = maybe_add_r2_log10(df_raw)

    agg = {
        "n_runs": ("repeat", "count"),
        "n_train_points": ("n_train_points", "first"),
        "rmse_mean": ("rmse", "mean"),
        "rmse_std": ("rmse", "std"),
        "r2_mean": ("r2", "mean"),
        "r2_std": ("r2", "std"),
        "nrmse_pct_mean": ("nrmse_pct", "mean"),
        "nrmse_pct_std": ("nrmse_pct", "std"),
    }
    if "mae" in df_raw.columns:
        agg["mae_mean"] = ("mae", "mean")
        agg["mae_std"] = ("mae", "std")
    if "r2_log10" in df_raw.columns:
        agg["r2_log10_mean"] = ("r2_log10", "mean")
        agg["r2_log10_std"] = ("r2_log10", "std")

    grouped = (
        df_raw.groupby("fraction_percent", as_index=False)
        .agg(**agg)
        .sort_values("fraction_percent")
        .reset_index(drop=True)
    )

    grouped["mse_mean"] = grouped["rmse_mean"] ** 2
    grouped["mse_std"] = 2.0 * grouped["rmse_mean"] * grouped["rmse_std"]
    grouped.to_csv(grouped_csv, index=False)

    n_train = grouped["n_train_points"]
    plot_metric(
        grouped,
        "r2",
        r"$R^2$",
        fig_dir / "learning_curve_r2",
        color="tab:green",
        n_samples=n_train,
    )
    plot_metric(
        grouped,
        "nrmse_pct",
        "nRMSE (%)",
        fig_dir / "learning_curve_nrmse_pct",
        color="tab:blue",
        n_samples=n_train,
    )

    best_r2 = float(grouped["r2_mean"].max()) if not grouped.empty else float("nan")
    min_rmse = float(grouped["rmse_mean"].min()) if not grouped.empty else float("nan")
    min_mse = float(grouped["mse_mean"].min()) if not grouped.empty else float("nan")
    min_nrmse = float(grouped["nrmse_pct_mean"].min()) if not grouped.empty else float("nan")
    min_mae = (
        float(grouped["mae_mean"].min())
        if "mae_mean" in grouped.columns and not grouped.empty
        else float("nan")
    )
    best_r2_log10 = (
        float(grouped["r2_log10_mean"].max())
        if "r2_log10_mean" in grouped.columns and not grouped.empty
        else float("nan")
    )

    with report_txt.open("w", encoding="utf-8") as f:
        f.write("=== NSD Learning Curve Analysis (Data Reduction Study) ===\n\n")
        f.write(f"Date: {pd.Timestamp.now()}\n")
        f.write(f"Source run dir: {run_dir}\n")
        f.write(f"Raw CSV: {raw_csv}\n\n")

        f.write("Meta configuration:\n")
        if isinstance(meta, dict) and meta:
            for k, v in meta.items():
                f.write(f"  {k}: {v}\n")
        else:
            f.write("  (no meta json found)\n")

        f.write("\n=== Summary (means) ===\n")
        f.write(f"Best mean R2: {best_r2:.6f}\n")
        if np.isfinite(best_r2_log10):
            f.write(f"Best mean R2 (log10): {best_r2_log10:.6f}\n")
        if np.isfinite(min_mae):
            f.write(f"Lowest mean MAE: {min_mae:.6e}\n")
        else:
            f.write("Lowest mean MAE: n/a (MAE not available in raw CSV)\n")
        f.write(f"Lowest mean RMSE: {min_rmse:.6e}\n")
        f.write(f"Lowest mean MSE: {min_mse:.6e}\n")
        f.write(f"Lowest mean nRMSE%: {min_nrmse:.6f}\n\n")

        f.write("=== Aggregated Statistics ===\n")
        f.write(grouped.round(8).to_string(index=False))

    print("\nDone!")
    print("Run directory:", run_dir.resolve())
    print("Outputs:", out_dir.resolve())
    print("Aggregated CSV:", grouped_csv.resolve())
    print("Report:", report_txt.resolve())


if __name__ == "__main__":
    main()
