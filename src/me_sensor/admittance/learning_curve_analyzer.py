#!/usr/bin/env python3
"""Aggregate repeated admittance learning-curve runs and emit trend plots."""

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

from me_sensor.common.learning_curve_analysis import ensure_fraction_percent, plot_metric
from me_sensor.common.plotting import apply_illustrator_style

DEFAULT_OUT_ROOT = Path("outputs/learn_study/admittance")

apply_illustrator_style()


def ensure_columns(df: pd.DataFrame, required: list):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in RAW_CSV: {missing}\nAvailable columns: {list(df.columns)}"
        )


def pick_raw_csv(run_dir: Path) -> Path:
    """Pick the supported raw-results CSV inside a run directory."""
    candidates = [
        run_dir / "results_raw.csv",
        run_dir / "learning_curve_raw_results.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No supported raw CSV found in {run_dir}. Tried: " + ", ".join(p.name for p in candidates)
    )


def normalize_learning_curve_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map historical schema variants to the explicit admittance/phase columns this analyzer expects."""
    out = df.copy()

    if "train_fraction_percent" not in out.columns:
        if "train_fraction" in out.columns:
            out["train_fraction_percent"] = 100.0 * out["train_fraction"].astype(float)
        elif "reduction_pct" in out.columns:
            out["train_fraction_percent"] = out["reduction_pct"].astype(float)

    if "n_train_points" not in out.columns and "subset_size" in out.columns:
        out["n_train_points"] = out["subset_size"]

    if "r2_test_adm" not in out.columns:
        if "test_r2_adm" in out.columns:
            out["r2_test_adm"] = out["test_r2_adm"]
        elif "r2_test" in out.columns:
            out["r2_test_adm"] = out["r2_test"]
        elif "r2" in out.columns:
            out["r2_test_adm"] = out["r2"]

    if "nrmse_pct_adm" not in out.columns:
        if "nrmse_pct" in out.columns:
            out["nrmse_pct_adm"] = out["nrmse_pct"]
        elif "test_median_abs_rel_pct_adm" in out.columns:
            out["nrmse_pct_adm"] = out["test_median_abs_rel_pct_adm"]
            print(
                "[WARN] 'nrmse_pct_adm' not found. Using 'test_median_abs_rel_pct_adm' "
                "as percent-error proxy."
            )

    if "r2_test_phase" not in out.columns and "test_r2_phase" in out.columns:
        out["r2_test_phase"] = out["test_r2_phase"]

    if "nrmse_pct_phase" not in out.columns:
        if "test_nrmse_pct_phase" in out.columns:
            out["nrmse_pct_phase"] = out["test_nrmse_pct_phase"]
        elif "test_median_abs_rel_pct_phase" in out.columns:
            out["nrmse_pct_phase"] = out["test_median_abs_rel_pct_phase"]
            print(
                "[WARN] 'nrmse_pct_phase' not found. Using 'test_median_abs_rel_pct_phase' "
                "as percent-error proxy."
            )

    return out


def parse_args():
    ap = argparse.ArgumentParser(
        description="Analyze admittance learning-curve runs (R2 and nRMSE%)."
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Explicit run directory containing results_raw.csv or learning_curve_raw_results.csv.",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Root directory containing learning-curve runs.",
    )
    ap.add_argument(
        "--auto-run",
        type=str,
        default="latest",
        choices=["latest"],
        help="Automatic run selection strategy when --run-dir is omitted.",
    )
    return ap.parse_args()


def pick_run_dir(out_root: Path, run_dir: Path | None, auto_run: str) -> Path:
    if run_dir is not None:
        return run_dir
    candidates = [p for p in out_root.glob("run_*") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run_* directories found under: {out_root}")
    if auto_run == "latest":
        return max(candidates, key=lambda p: p.stat().st_mtime)
    raise ValueError(f"Unsupported auto-run mode: {auto_run}")


def main():
    args = parse_args()
    run_dir = pick_run_dir(args.out_root, args.run_dir, args.auto_run)
    raw_csv = pick_raw_csv(run_dir)
    meta_json = run_dir / "learning_curve_meta.json"
    out_plots = run_dir / "publication_figures"
    out_plots.mkdir(parents=True, exist_ok=True)
    report_txt = out_plots / "learning_curve_analysis_report.txt"

    print("[INFO] Reading:", raw_csv)
    df_raw = pd.read_csv(raw_csv)
    using_error_proxy_adm = (
        ("nrmse_pct_adm" not in df_raw.columns)
        and ("nrmse_pct" not in df_raw.columns)
        and ("test_median_abs_rel_pct_adm" in df_raw.columns)
    )
    using_error_proxy_phase = (
        ("nrmse_pct_phase" not in df_raw.columns)
        and ("test_nrmse_pct_phase" not in df_raw.columns)
        and ("test_median_abs_rel_pct_phase" in df_raw.columns)
    )
    df = normalize_learning_curve_columns(df_raw)

    ensure_columns(df, ["train_fraction_percent", "repeat"])
    ensure_columns(df, ["r2_test_adm", "nrmse_pct_adm", "r2_test_phase", "nrmse_pct_phase"])
    if "n_train_points" not in df.columns:
        df["n_train_points"] = np.nan
    error_axis_label_adm = "nRMSE (%)"
    error_axis_label_phase = "nRMSE (%)"

    meta = {}
    if meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))

    grouped = df.groupby("train_fraction_percent", as_index=False).agg(
        n_runs=("repeat", "count"),
        n_train_points=("n_train_points", "first"),
        r2_adm_mean=("r2_test_adm", "mean"),
        r2_adm_std=("r2_test_adm", "std"),
        nrmse_adm_mean=("nrmse_pct_adm", "mean"),
        nrmse_adm_std=("nrmse_pct_adm", "std"),
        r2_phase_mean=("r2_test_phase", "mean"),
        r2_phase_std=("r2_test_phase", "std"),
        nrmse_phase_mean=("nrmse_pct_phase", "mean"),
        nrmse_phase_std=("nrmse_pct_phase", "std"),
    )

    grouped = grouped.sort_values("train_fraction_percent").reset_index(drop=True)
    grouped = ensure_fraction_percent(grouped)

    n_train = grouped["n_train_points"]

    plot_metric(
        grouped,
        "r2_adm",
        ylabel=r"$R^2$ (admittance)",
        out_base=out_plots / "learning_curve_r2_admittance_meanstd",
        color="tab:green",
        n_samples=n_train,
    )
    plot_metric(
        grouped,
        "nrmse_adm",
        ylabel=error_axis_label_adm,
        out_base=out_plots / "learning_curve_nrmse_pct_admittance_meanstd",
        color="tab:blue",
        n_samples=n_train,
    )
    plot_metric(
        grouped,
        "r2_phase",
        ylabel=r"$R^2$ (phase)",
        out_base=out_plots / "learning_curve_r2_phase_meanstd",
        color="tab:green",
        n_samples=n_train,
    )
    plot_metric(
        grouped,
        "nrmse_phase",
        ylabel=error_axis_label_phase,
        out_base=out_plots / "learning_curve_nrmse_pct_phase_meanstd",
        color="tab:blue",
        n_samples=n_train,
    )

    best_r2_adm = float(grouped["r2_adm_mean"].max())
    min_nrmse_adm = float(grouped["nrmse_adm_mean"].min())
    best_r2_phase = float(grouped["r2_phase_mean"].max())
    min_nrmse_phase = float(grouped["nrmse_phase_mean"].min())

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("=== Learning Curve Analysis: Admittance + Phase vs Amount of Data (%) ===\n\n")
        f.write(f"Source CSV: {raw_csv}\n")
        if meta_json.exists():
            f.write(f"Meta JSON : {meta_json}\n")
        f.write("\n=== Summary: Admittance ===\n")
        f.write(f"Best mean R2 (admittance): {best_r2_adm:.6f}\n")
        if using_error_proxy_adm:
            f.write(
                f"Lowest mean median abs relative error (%), admittance: {min_nrmse_adm:.6f}\n\n"
            )
        else:
            f.write(f"Lowest mean nRMSE (%), admittance: {min_nrmse_adm:.6f}\n\n")

        f.write("=== Summary: Phase ===\n")
        f.write(f"Best mean R2 (phase): {best_r2_phase:.6f}\n")
        if using_error_proxy_phase:
            f.write(f"Lowest mean median abs relative error (%), phase: {min_nrmse_phase:.6f}\n\n")
        else:
            f.write(f"Lowest mean nRMSE (%), phase: {min_nrmse_phase:.6f}\n\n")

        if meta:
            f.write("=== Meta (excerpt) ===\n")
            for k in sorted(meta.keys()):
                if k in (
                    "fixed_test",
                    "splits",
                    "weighting",
                    "model",
                    "preprocessing",
                    "fractions",
                    "n_repeats",
                    "seed",
                ):
                    f.write(f"{k}: {meta[k]}\n")
            f.write("\n")

        f.write("=== Aggregated Statistics ===\n")
        f.write(grouped.round(6).to_string(index=False))

    print("\nDone. Plots saved to:", out_plots)
    print("Report:", report_txt)


if __name__ == "__main__":
    main()
