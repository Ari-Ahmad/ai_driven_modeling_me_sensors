#!/usr/bin/env python3
"""Evaluation tables and summary statistics for a trained signal-surrogate run."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from me_sensor.common.parsing import parse_float_list

warnings.filterwarnings("ignore")

USE_TF = True
try:
    import tensorflow as tf  # noqa: F401
    from tensorflow.keras.models import load_model as keras_load_model
except Exception:
    USE_TF = False


DEFAULT_DATA_PATH = Path("data/signal_training_data.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/signal")

DEFAULT_VOLT_WEIGHT_VALUES = [0.005, 0.01]
DEFAULT_VOLT_WEIGHT_FACTOR = 17.5
DEFAULT_ROUND_DECIMALS = 3

DEFAULT_REPORT_HUBER = True
DEFAULT_HUBER_DELTA = 0.75
DEFAULT_HUBER_COMPARE_DELTAS = [0.1, 0.25, 0.5, 0.75, 1.0]


def safe_save_csv(df: pd.DataFrame, path: Path, max_tries: int = 5) -> Path:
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


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.nanmean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.nanmean(np.abs(y_pred - y_true)))


def r2_score_np(y_true, y_pred) -> float:
    try:
        from sklearn.metrics import r2_score

        return float(r2_score(np.asarray(y_true), np.asarray(y_pred)))
    except Exception:
        return float("nan")


def mape_pct(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def smape_pct(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100.0)


def huber_loss_np(y_true, y_pred, delta=1.0):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_e = np.abs(err)
    quad = 0.5 * np.square(err)
    lin = delta * (abs_e - 0.5 * delta)
    return np.where(abs_e <= delta, quad, lin)


def Huber_compare_deltas_safe(deltas):
    try:
        return sorted(set(float(x) for x in deltas))
    except Exception:
        return [0.75]


def pick_run_dir(output_dir: Path) -> Path:
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No checkpoints/ directory in: {output_dir}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint runs in: {ckpt_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_model_generic(model_run_dir: Path):
    model_keras_path = model_run_dir / "mlp_signal_model.keras"
    model_skl_path = model_run_dir / "mlp_signal_model_sklearn.joblib"

    if model_skl_path.exists():
        try:
            m = joblib.load(str(model_skl_path))
            print("Loaded sklearn model:", model_skl_path)
            return "sklearn", m
        except Exception as e:
            print("Could not load sklearn model:", e)

    if model_keras_path.exists():
        if not USE_TF:
            print("Keras model exists but TensorFlow not available.")
        else:
            try:
                m = keras_load_model(str(model_keras_path))
                print("Loaded Keras model:", model_keras_path)
                return "keras", m
            except Exception as e:
                print("Error loading Keras model:", e)

    return None, None


def predict_with_model(model_type: str, model, X_in: np.ndarray) -> np.ndarray:
    if model_type == "keras":
        return model.predict(X_in.astype(np.float32), verbose=0).ravel()
    return np.array(model.predict(X_in)).ravel()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            payload, f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Analyze Signal@5Hz model run.")

    ap.add_argument(
        "--data-csv",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="CSV with columns Biasfield_mT, Voltage_V, Signal_V (default: data/signal_training_data.csv)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run directory (e.g., outputs/signal/checkpoints/<ts>).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root (contains checkpoints/ and figures/).",
    )
    ap.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Figures session directory; defaults to <output-dir>/figures/<new-ts>/.",
    )

    ap.add_argument(
        "--report-huber", action=argparse.BooleanOptionalAction, default=DEFAULT_REPORT_HUBER
    )
    ap.add_argument("--huber-delta", type=float, default=DEFAULT_HUBER_DELTA)
    ap.add_argument(
        "--huber-compare-deltas",
        type=str,
        default=",".join(str(x) for x in DEFAULT_HUBER_COMPARE_DELTAS),
    )

    ap.add_argument(
        "--volt-weight-values",
        type=str,
        default=",".join(str(v) for v in DEFAULT_VOLT_WEIGHT_VALUES),
        help="Comma-separated voltage values to reconstruct weights (default: 0.005,0.01)",
    )
    ap.add_argument("--volt-weight-factor", type=float, default=DEFAULT_VOLT_WEIGHT_FACTOR)
    ap.add_argument("--round-decimals", type=int, default=DEFAULT_ROUND_DECIMALS)

    ap.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["all", "train", "val", "test"],
        help="Which data split to evaluate (default: test). Requires *_indices.npy in the model run directory.",
    )

    return ap.parse_args()


def main():
    args = parse_args()

    input_csv: Path = Path(args.data_csv)
    output_dir: Path = Path(args.output_dir).resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    if args.run_dir is not None:
        model_run_dir = Path(args.run_dir).resolve()
        if not model_run_dir.exists():
            raise FileNotFoundError(f"run-dir does not exist: {model_run_dir}")
    else:
        model_run_dir = pick_run_dir(output_dir)

    if args.figures_dir is not None:
        fig_root = Path(args.figures_dir).resolve()
    else:
        run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        fig_root = (output_dir / "figures" / run_stamp).resolve()

    subfolders = {
        "tables": fig_root / "tables",
    }
    for p in subfolders.values():
        p.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    print("Loaded CSV:", input_csv, "shape:", df.shape)

    required = ["Biasfield_mT", "Voltage_V", "Signal_V"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Expected column '{c}' in INPUT_CSV. Available: {list(df.columns)}")

    # Preserve original row index for mapping back to saved train/val/test splits.
    df["_row_id"] = np.arange(len(df), dtype=int)

    df["Biasfield_mT"] = pd.to_numeric(df["Biasfield_mT"], errors="coerce")
    df["Voltage_V"] = pd.to_numeric(df["Voltage_V"], errors="coerce")
    df["Signal_V"] = pd.to_numeric(df["Signal_V"], errors="coerce")
    df = df.dropna(subset=required).reset_index(drop=True)

    print("Using model run dir:", model_run_dir)

    model_type, model = load_model_generic(model_run_dir)
    if model is None:
        raise FileNotFoundError(
            f"No model found. Looked for mlp_signal_model.keras or mlp_signal_model_sklearn.joblib under: {model_run_dir}"
        )

    scaler_X_path = model_run_dir / "scaler_X.pkl"
    scaler_y_path = model_run_dir / "scaler_y.pkl"

    scaler_X = joblib.load(str(scaler_X_path)) if scaler_X_path.exists() else None
    scaler_y = joblib.load(str(scaler_y_path)) if scaler_y_path.exists() else None

    if scaler_X is not None:
        print("Loaded scaler_X:", scaler_X_path)
    else:
        print("No scaler_X.pkl found (will use raw features).")

    if scaler_y is not None:
        print("Loaded scaler_y:", scaler_y_path)
    else:
        print("No scaler_y.pkl found (predictions assumed already in linear scale).")

    X_raw = df[["Biasfield_mT", "Voltage_V"]].values.astype(np.float32)
    X_in = scaler_X.transform(X_raw) if scaler_X is not None else X_raw
    preds = predict_with_model(model_type, model, X_in)

    if scaler_y is not None:
        try:
            preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        except Exception:
            try:
                preds = scaler_y.inverse_transform(preds).ravel()
            except Exception:
                pass

    res = (
        df[["Biasfield_mT", "Voltage_V", "Signal_V", "_row_id"]]
        .copy()
        .rename(columns={"Signal_V": "true_Signal_V", "_row_id": "row_id"})
    )
    res["pred_Signal_V"] = np.asarray(preds).ravel()
    res["residual"] = res["pred_Signal_V"] - res["true_Signal_V"]
    res["abs_err"] = res["residual"].abs()

    split = str(args.split).lower()
    res["split"] = "all"
    for split_name in ("train", "val", "test"):
        idx_path = model_run_dir / f"{split_name}_indices.npy"
        if idx_path.exists():
            idxs = np.load(str(idx_path)).astype(int)
            res.loc[res["row_id"].isin(idxs), "split"] = split_name

    if split != "all":
        idx_path = model_run_dir / f"{split}_indices.npy"
        if idx_path.exists():
            indices = np.load(str(idx_path)).astype(int)
            res_metrics = res[res["row_id"].isin(indices)].reset_index(drop=True)
            print(f"Using split '{split}' for metrics: {len(res_metrics)} samples.")
        else:
            print(
                f"Warning: split indices file not found: {idx_path}. Using all samples for metrics."
            )
            res_metrics = res.copy()
    else:
        res_metrics = res.copy()

    for df_part in [res]:
        t = df_part["true_Signal_V"].values.astype(float)
        p = df_part["pred_Signal_V"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            pct_err = 100.0 * (p - t) / t
        mask_bad = ~np.isfinite(pct_err)
        denom_sym = np.abs(t) + np.abs(p)
        sym_pct = np.full_like(t, fill_value=np.nan, dtype=float)
        nonzero = denom_sym != 0
        sym_pct[nonzero] = 200.0 * np.abs(p[nonzero] - t[nonzero]) / denom_sym[nonzero]
        pct_err[mask_bad] = sym_pct[mask_bad]
        df_part["pct_error"] = pct_err
        df_part["abs_pct_error"] = np.abs(pct_err)
        df_part["sym_pct_error"] = sym_pct

    true = res_metrics["true_Signal_V"].values.astype(float)
    pred = res_metrics["pred_Signal_V"].values.astype(float)

    volt_weight_values = parse_float_list(args.volt_weight_values)
    volt_weight_factor = float(args.volt_weight_factor)
    round_decimals = int(args.round_decimals)

    res["sample_weight"] = 1.0
    try:
        volt_series = pd.to_numeric(res["Voltage_V"], errors="coerce").round(round_decimals)
        atol = 10 ** (-round_decimals - 1)
        for v in volt_weight_values:
            mask = np.isclose(volt_series.values, float(v), atol=atol)
            if mask.any():
                res.loc[mask, "sample_weight"] = volt_weight_factor
                print(
                    f"Marked {int(mask.sum())} samples with Voltage~={v} as weight={volt_weight_factor}"
                )
    except Exception as e:
        print("Could not construct sample_weight column:", e)

    report_huber = bool(args.report_huber)
    huber_delta = float(args.huber_delta)
    huber_compare_deltas = parse_float_list(args.huber_compare_deltas)

    if report_huber:
        t_all = res["true_Signal_V"].values.astype(float)
        p_all = res["pred_Signal_V"].values.astype(float)
        res["huber_point"] = huber_loss_np(t_all, p_all, delta=huber_delta)

    out_table_all = safe_save_csv(
        res, subfolders["tables"] / "preds_with_relative_errors_pointwise.csv"
    )
    print("Saved predictions with relative errors:", out_table_all)

    pred_simple = res[["Biasfield_mT", "Voltage_V", "pred_Signal_V"]].copy()
    pred_simple["true_Signal_V"] = res["true_Signal_V"]
    pred_simple["sample_weight"] = res["sample_weight"]
    safe_save_csv(pred_simple, subfolders["tables"] / "predictions_bias_voltage_predsignal.csv")

    table_bv = res[["Biasfield_mT", "Voltage_V", "true_Signal_V", "pred_Signal_V"]].rename(
        columns={"true_Signal_V": "measured_Signal_V", "pred_Signal_V": "predicted_Signal_V"}
    )
    safe_save_csv(table_bv, subfolders["tables"] / "bias_voltage_measured_predicted.csv")

    grp_list = []
    for (b, v), g in res.groupby(["Biasfield_mT", "Voltage_V"]):
        tvals = g["true_Signal_V"].values.astype(float)
        pvals = g["pred_Signal_V"].values.astype(float)
        count = int(len(g))
        true_mean = float(np.mean(tvals)) if count > 0 else float("nan")
        pred_mean = float(np.mean(pvals)) if count > 0 else float("nan")
        rmse_g = rmse(tvals, pvals) if count > 0 else float("nan")
        mae_g = mae(tvals, pvals) if count > 0 else float("nan")
        rmse_pct = (
            (rmse_g / abs(true_mean) * 100.0)
            if (count > 0 and true_mean != 0 and not np.isnan(rmse_g))
            else float("nan")
        )
        mape_g = mape_pct(tvals, pvals)
        smape_g = smape_pct(tvals, pvals)

        w = g["sample_weight"].fillna(1.0).values.astype(float)
        rmse_g_w = (
            float("nan")
            if w.sum() == 0
            else float(np.sqrt(((pvals - tvals) ** 2 * w).sum() / w.sum()))
        )

        grp_list.append(
            (
                float(b),
                float(v),
                true_mean,
                pred_mean,
                count,
                rmse_g,
                mae_g,
                rmse_pct,
                mape_g,
                smape_g,
                rmse_g_w,
            )
        )

    grp_cols = [
        "Biasfield_mT",
        "Voltage_V",
        "true_mean",
        "pred_mean",
        "count",
        "rmse_abs",
        "mae_abs",
        "rmse_pct",
        "mape_pct",
        "smape_pct",
        "rmse_abs_weighted",
    ]
    grp_df = pd.DataFrame(grp_list, columns=grp_cols)
    safe_save_csv(grp_df, subfolders["tables"] / "group_metrics_by_bias_voltage.csv")

    safe_save_csv(
        res.sort_values("abs_err", ascending=False).head(50),
        subfolders["tables"] / "worst_top50_by_abs_err.csv",
    )
    safe_save_csv(
        res.sort_values("abs_pct_error", ascending=False).head(50),
        subfolders["tables"] / "worst_top50_by_abs_pct_error.csv",
    )

    if report_huber and "huber_point" in res.columns:
        safe_save_csv(
            res.sort_values("huber_point", ascending=False).head(50),
            subfolders["tables"] / "worst_top50_by_huber_point.csv",
        )

    safe_save_csv(
        res.sort_values("abs_pct_error", ascending=False).head(10).reset_index(drop=True),
        subfolders["tables"] / "worst_10_by_abs_pct_error.csv",
    )

    overall_metrics = {
        "n_samples": int(len(res)),
        "rmse_abs": rmse(true, pred),
        "mae_abs": mae(true, pred),
        "r2": r2_score_np(true, pred),
        "MAPE_pct": mape_pct(true, pred),
        "sMAPE_pct": smape_pct(true, pred),
        "median_abs_pct": float(np.nanmedian(res["abs_pct_error"].values)),
    }
    safe_save_csv(
        pd.DataFrame([overall_metrics]), subfolders["tables"] / "overall_metrics_pointwise.csv"
    )

    if report_huber:
        curve = []
        for d in Huber_compare_deltas_safe(huber_compare_deltas):
            hvals = huber_loss_np(true, pred, delta=float(d))
            curve.append(
                {
                    "delta": float(d),
                    "huber_mean": float(np.mean(hvals)),
                    "huber_p90": float(np.percentile(hvals, 90)),
                }
            )
        safe_save_csv(pd.DataFrame(curve), subfolders["tables"] / "huber_vs_delta_on_residuals.csv")

    summary = {
        "input_csv": str(input_csv),
        "output_dir": str(output_dir),
        "model_run_dir": str(model_run_dir),
        "figures_session": str(fig_root),
        "split": split,
        "overall_metrics": overall_metrics,
    }
    write_json(fig_root / "summary.json", summary)

    print("\nDone. Outputs saved under:\n", fig_root.resolve())


if __name__ == "__main__":
    main()
