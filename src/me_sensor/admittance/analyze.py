"""Post-training evaluation tables for an admittance+phase checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "nature", "bright", "no-latex"])
except Exception:
    pass

import joblib
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

from me_sensor.common.metrics import mse as _mse
from me_sensor.common.metrics import r2 as _r2

logger = logging.getLogger("ml_model_analyzer")

DEFAULT_DATA_PATH = Path("data/admittance_curves.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/admittance")
DEFAULT_MODE_VALUE = 2

FIGSIZE_SMALL = (3.15, 2.36)
LABELSIZE = 10
LEGENDSIZE = 9
EPS = 1e-15


def safe_save_csv(df: pd.DataFrame, path: Path, max_tries: int = 5) -> Path:
    """Save CSV with PermissionError fallback (file open in spreadsheet software)."""
    path = Path(path)
    base = path.with_suffix("")
    ext = path.suffix or ".csv"

    for i in range(max_tries):
        try_path = path if i == 0 else Path(f"{base}_v{i}{ext}")
        try:
            df.to_csv(try_path, index=False)
            return try_path
        except PermissionError:
            if i == max_tries - 1:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                final_path = Path(f"{base}_{ts}{ext}")
                df.to_csv(final_path, index=False)
                return final_path
    return path


def save_png_svg(fig, path_png: Path, dpi: int = 600) -> None:
    path_png = Path(path_png)
    fig.savefig(path_png, dpi=dpi)
    fig.savefig(path_png.with_suffix(".svg"))


def latest_by_mtime(paths: list[Path]) -> Path | None:
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]


def find_latest_file(run_dir: Path, pattern: str) -> Path | None:
    return latest_by_mtime(list(run_dir.glob(pattern)))


def read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    mse_value = _mse(true, pred)
    return {
        "mse": mse_value,
        "rmse": float(np.sqrt(mse_value)),
        "mae": float(np.mean(np.abs(true - pred))),
        "r2": _r2(true, pred),
    }


def pick_run_dir(output_dir: Path, mode: str = "latest") -> Path:
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No checkpoints/ directory in: {output_dir}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint runs in: {ckpt_root}")

    if mode == "latest":
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    if mode == "best_val_loss":
        best = None
        best_loss = float("inf")
        for rd in candidates:
            hist = find_latest_file(rd, "history_*.json")
            if not hist:
                continue
            try:
                h = read_json(hist)
                meta = h.get("_meta", {})
                v = meta.get("best_val_loss", None)
                if v is not None and float(v) < best_loss:
                    best_loss = float(v)
                    best = rd
            except Exception:
                continue
        if best is None:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
        return best

    raise ValueError("mode must be 'latest' or 'best_val_loss'.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Analyze a trained admittance+phase model run.")
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run directory (e.g., outputs/admittance/checkpoints/<ts>).",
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
        "--auto-run",
        type=str,
        default="latest",
        choices=["latest", "best_val_loss"],
        help="If --run-dir is not provided: selects which run is used from output-dir.",
    )
    ap.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional: source CSV for curve-wise evaluation. "
        "If not provided: resolve from config.json (data_path) or use the default in data/.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fallback seed if config.json is missing and reconstruction is required.",
    )
    ap.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fallback test_size if config.json is missing and reconstruction is required.",
    )
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()

    output_dir = args.output_dir.resolve()
    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"run-dir does not exist: {run_dir}")
    else:
        if not output_dir.exists():
            raise FileNotFoundError(f"output-dir does not exist: {output_dir}")
        run_dir = pick_run_dir(output_dir, mode=args.auto_run)

    logger.info("RUN_DIR    = %s", run_dir)
    logger.info("OUTPUT_DIR = %s", output_dir)

    if args.figures_dir is not None:
        figures_session = args.figures_dir.resolve()
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        figures_session = (output_dir / "figures" / ts).resolve()
    analysis_root = figures_session
    training_dir = analysis_root / "training"
    tables_dir = analysis_root / "tables"
    training_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    logger.info("FIGURES    = %s", analysis_root)

    cfg_path = latest_by_mtime(list(run_dir.glob("config_*.json")) + [run_dir / "config.json"])
    if cfg_path is not None and cfg_path.exists():
        cfg = read_json(cfg_path)
        feature_names = cfg.get("feature_names") or [
            "Biasfeld_mT",
            "u_ex_V",
            "Frequenz_Hz",
            "BendingMode",
        ]
        removed_constant_features = cfg.get("removed_constant_features", [])
        seed_base = int(cfg.get("seed_base", args.seed))
        test_size = float(cfg.get("test_size", args.test_size))
        cfg_data_path = cfg.get("data_path", None)
        logger.info(
            "config.json found: feature_names=%s, removed=%s",
            feature_names,
            removed_constant_features,
        )
    else:
        cfg = {}
        feature_names = ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "BendingMode"]
        removed_constant_features = []
        seed_base = args.seed
        test_size = args.test_size
        cfg_data_path = None
        logger.warning(
            "config.json missing -> fallback feature_names=%s, seed=%s, test_size=%s",
            feature_names,
            seed_base,
            test_size,
        )

    model_path = latest_by_mtime(
        list(run_dir.glob("model_*.keras"))
        + list(run_dir.glob("model_*.h5"))
        + list(run_dir.glob("*.keras"))
        + list(run_dir.glob("*.h5"))
    )
    if model_path is None:
        raise FileNotFoundError(f"No model (.keras/.h5) found in: {run_dir}")

    scaler_x_path = run_dir / "scaler_X.pkl"
    scaler_y_path = run_dir / "scaler_Y.pkl"
    if not scaler_x_path.exists():
        raise FileNotFoundError(f"scaler_X.pkl not found in: {run_dir}")
    if not scaler_y_path.exists():
        raise FileNotFoundError(f"scaler_Y.pkl not found in: {run_dir}")

    history_path = find_latest_file(run_dir, "history_*.json")

    x_test_path = run_dir / "X_test_multi_bm2.npy"
    y_test_path = run_dir / "Y_test_multi_bm2.npy"
    test_idx_path = run_dir / "test_idx_multi_bm2.npy"

    logger.info("MODEL_PATH    = %s", model_path)
    logger.info("SCALER_X_PATH = %s", scaler_x_path)
    logger.info("SCALER_Y_PATH = %s", scaler_y_path)
    logger.info("HISTORY_PATH  = %s", history_path)
    logger.info("XTEST_PATH    = %s", x_test_path if x_test_path.exists() else None)
    logger.info("YTEST_PATH    = %s", y_test_path if y_test_path.exists() else None)
    logger.info("TEST_IDX_PATH = %s", test_idx_path if test_idx_path.exists() else None)

    model = load_model(model_path)
    scaler_X = joblib.load(scaler_x_path)
    scaler_Y = joblib.load(scaler_y_path)

    expected_k = getattr(scaler_X, "mean_", np.array([])).shape[0]
    if expected_k and expected_k != len(feature_names):
        raise ValueError(
            f"Feature mismatch: scaler_X erwartet {expected_k} Features, "
            f"config feature_names hat {len(feature_names)}: {feature_names}"
        )

    X_test = Y_test = None
    if x_test_path.exists() and y_test_path.exists():
        try:
            X_test = np.load(x_test_path)
            Y_test = np.load(y_test_path)
            logger.info("X_test/Y_test loaded.")
        except Exception as e:
            logger.warning("Error loading test NPY files: %s -> reconstructing", e)
            X_test = Y_test = None

    # Resolution order: --data-path > config.json data_path > default.
    if args.data_path is not None:
        csv_raw = args.data_path
    elif cfg_data_path:
        csv_raw = Path(cfg_data_path)
    else:
        csv_raw = DEFAULT_DATA_PATH

    if X_test is None or Y_test is None:
        if not csv_raw.exists():
            raise FileNotFoundError(
                "Test NPY files are missing/corrupt and CSV was not found.\n"
                f"CSV path checked: {csv_raw}\n"
                "Provide --data-path or place data/admittance_curves.csv in data/."
            )

        logger.info("Reconstructing test set from CSV: %s", csv_raw)
        df_all = pd.read_csv(csv_raw)

        for col in ["Ymeas", "Phase_rad"]:
            if col not in df_all.columns:
                raise ValueError(f"Column '{col}' missing in CSV: {csv_raw}")

        if "BendingMode" in feature_names and "BendingMode" not in df_all.columns:
            df_all["BendingMode"] = DEFAULT_MODE_VALUE

        for col in feature_names:
            if col not in df_all.columns:
                raise ValueError(f"Feature '{col}' (from config.json) missing in CSV: {csv_raw}")

        needed = list(feature_names) + ["Ymeas", "Phase_rad"]
        df_all = df_all[needed].dropna().reset_index(drop=True)

        X_all = df_all[feature_names].to_numpy()
        Y_all = df_all[["Ymeas", "Phase_rad"]].to_numpy()

        if test_idx_path.exists():
            test_idx = np.load(test_idx_path)
            X_test = X_all[test_idx]
            Y_test = Y_all[test_idx]
            logger.info("Testset via test_idx_multi_bm2.npy reconstructed.")
        else:
            idx = np.arange(X_all.shape[0])
            _, test_idx = train_test_split(
                idx, test_size=test_size, random_state=seed_base, shuffle=True
            )
            X_test = X_all[test_idx]
            Y_test = Y_all[test_idx]
            logger.info(
                "Testset via train_test_split reconstructed (seed=%s, test_size=%s).",
                seed_base,
                test_size,
            )


    X_test = np.asarray(X_test)
    Y_test = np.asarray(Y_test)
    logger.info("Shapes: X_test=%s, Y_test=%s", X_test.shape, Y_test.shape)

    X_test_scaled = scaler_X.transform(X_test)
    Y_pred_scaled = model.predict(X_test_scaled, verbose=0)

    try:
        Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
    except Exception:
        arr = np.asarray(Y_pred_scaled)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] != 2:
            raise
        col0 = scaler_Y.inverse_transform(np.hstack([arr[:, [0]], np.zeros_like(arr[:, [1]])]))[
            :, 0
        ]
        col1 = scaler_Y.inverse_transform(np.hstack([np.zeros_like(arr[:, [0]]), arr[:, [1]]]))[
            :, 1
        ]
        Y_pred = np.vstack([col0, col1]).T

    Y_test_orig = np.asarray(Y_test).reshape(Y_pred.shape)
    adm_true = Y_test_orig[:, 0].astype(float)
    phase_true = Y_test_orig[:, 1].astype(float)
    adm_pred = Y_pred[:, 0].astype(float)
    phase_pred = Y_pred[:, 1].astype(float)

    logger.info("Test metrics (Admittance): %s", compute_metrics(adm_true, adm_pred))
    logger.info("Test metrics (Phase):      %s", compute_metrics(phase_true, phase_pred))

    if history_path and history_path.exists():
        history = read_json(history_path)

        fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)
        if "loss" in history:
            ax.plot(history["loss"], label="Train loss")
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Validation loss")
        ax.set_xlabel("Epoch", fontsize=LABELSIZE)
        ax.set_ylabel("Loss", fontsize=LABELSIZE)
        ax.set_yscale("log")
        ax.legend(fontsize=LEGENDSIZE, frameon=False)
        ax.grid(False)
        ax.margins(x=0)
        fig.tight_layout(pad=0.1)
        save_png_svg(fig, training_dir / "train_val_loss_log.png")
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=FIGSIZE_SMALL)
        if "loss" in history:
            ax2.plot(history["loss"], label="Train loss")
        if "val_loss" in history:
            ax2.plot(history["val_loss"], label="Validation loss")
        ax2.set_xlabel("Epoch", fontsize=LABELSIZE)
        ax2.set_ylabel("Loss", fontsize=LABELSIZE)
        ax2.legend(fontsize=LEGENDSIZE, frameon=False)
        ax2.grid(False)
        ax2.margins(x=0)
        fig2.tight_layout(pad=0.1)
        save_png_svg(fig2, training_dir / "train_val_loss_linear.png")
        plt.close(fig2)

        logger.info("Loss plots saved under: %s", training_dir)
    else:
        logger.warning("No history_*.json found; loss plots were skipped.")

    if csv_raw.exists():
        df = pd.read_csv(csv_raw)

        # Restrict to test indices so curve-level metrics match pointwise test metrics.
        if test_idx_path.exists():
            try:
                test_idx = np.load(test_idx_path)
                df = df.iloc[test_idx].reset_index(drop=True)
                logger.info("Curve-wise evaluation restricted to test indices (%s).", test_idx_path)
            except Exception as e:
                logger.warning("Could not restrict curve-wise evaluation to test indices: %s", e)

        for col in ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "Ymeas", "Phase_rad"]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in CSV: {csv_raw}")

        if "BendingMode" in feature_names and "BendingMode" not in df.columns:
            df["BendingMode"] = DEFAULT_MODE_VALUE

        needed_cols = list(
            dict.fromkeys(
                feature_names + ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "Ymeas", "Phase_rad"]
            )
        )
        df = df[needed_cols].dropna().reset_index(drop=True)

        if "BendingMode" in df.columns:
            df["BendingMode"] = DEFAULT_MODE_VALUE

        bias_values = np.sort(df["Biasfeld_mT"].unique())
        results_list = []

        for bias in bias_values:
            sel_bias = np.isclose(df["Biasfeld_mT"], bias)
            uex_values = np.sort(df.loc[sel_bias, "u_ex_V"].unique())

            for u_ex in uex_values:
                sel = sel_bias & np.isclose(df["u_ex_V"], u_ex)
                subset = df.loc[sel].sort_values("Frequenz_Hz")
                if subset.empty:
                    continue

                fvec = subset["Frequenz_Hz"].values.astype(float)
                y_true_adm = subset["Ymeas"].values.astype(float)
                y_true_phase = subset["Phase_rad"].values.astype(float)

                X_curve_df = pd.DataFrame(index=np.arange(len(fvec)))
                for fn in feature_names:
                    if fn == "Biasfeld_mT":
                        X_curve_df[fn] = bias
                    elif fn == "u_ex_V":
                        X_curve_df[fn] = u_ex
                    elif fn == "Frequenz_Hz":
                        X_curve_df[fn] = fvec
                    elif fn == "BendingMode":
                        X_curve_df[fn] = DEFAULT_MODE_VALUE
                    else:
                        if fn in subset.columns:
                            X_curve_df[fn] = subset[fn].values
                        else:
                            raise ValueError(
                                f"Feature '{fn}' is missing in CSV (config.json/feature_names)."
                            )

                X_curve = X_curve_df[feature_names].to_numpy()
                X_curve_scaled = scaler_X.transform(X_curve)
                pred_curve_scaled = model.predict(X_curve_scaled, verbose=0)

                try:
                    Y_pred_curve = scaler_Y.inverse_transform(pred_curve_scaled)
                except Exception:
                    arr = np.asarray(pred_curve_scaled)
                    if arr.ndim == 1:
                        arr = arr.reshape(-1, 1)
                    if arr.shape[1] != 2:
                        continue
                    col0 = scaler_Y.inverse_transform(
                        np.hstack([arr[:, [0]], np.zeros_like(arr[:, [1]])])
                    )[:, 0]
                    col1 = scaler_Y.inverse_transform(
                        np.hstack([np.zeros_like(arr[:, [0]]), arr[:, [1]]])
                    )[:, 1]
                    Y_pred_curve = np.vstack([col0, col1]).T

                y_pred_adm = Y_pred_curve[:, 0].astype(float)
                y_pred_phase = Y_pred_curve[:, 1].astype(float)

                mse_adm = _mse(y_true_adm, y_pred_adm)
                rmse_adm = float(np.sqrt(mse_adm))
                rms_true_adm = float(
                    np.sqrt(np.mean(y_true_adm**2)) if np.any(np.abs(y_true_adm) > 0) else EPS
                )
                nrmse_pct_adm = 100.0 * float(rmse_adm / max(rms_true_adm, EPS))
                mae_adm = float(np.mean(np.abs(y_true_adm - y_pred_adm)))

                mse_phase = _mse(y_true_phase, y_pred_phase)
                rmse_phase = float(np.sqrt(mse_phase))
                rms_true_phase = float(
                    np.sqrt(np.mean(y_true_phase**2)) if np.any(np.abs(y_true_phase) > 0) else EPS
                )
                nrmse_pct_phase = 100.0 * float(rmse_phase / max(rms_true_phase, EPS))
                mae_phase = float(np.mean(np.abs(y_true_phase - y_pred_phase)))

                results_list.append(
                    {
                        "BiasField_mT": float(bias),
                        "u_ex_V": float(u_ex),
                        "MAE_adm": mae_adm,
                        "MSE_adm": mse_adm,
                        "RMSE_adm": rmse_adm,
                        "NRMSE_pct_adm": nrmse_pct_adm,
                        "MAE_phase": mae_phase,
                        "MSE_phase": mse_phase,
                        "RMSE_phase": rmse_phase,
                        "NRMSE_pct_phase": nrmse_pct_phase,
                    }
                )

        results_df = pd.DataFrame(results_list)
        curve_csv = tables_dir / "curve_level_errors__nrmse_multi.csv"
        if not results_df.empty:
            saved = safe_save_csv(results_df, curve_csv)
            logger.info("Curve-level errors -> %s", saved)

            gb_adm = (
                results_df.groupby("BiasField_mT", as_index=False)["NRMSE_pct_adm"]
                .mean()
                .sort_values("BiasField_mT")
            )
            gb_phase = (
                results_df.groupby("BiasField_mT", as_index=False)["NRMSE_pct_phase"]
                .mean()
                .sort_values("BiasField_mT")
            )

            safe_save_csv(gb_adm, tables_dir / "nrmse_percent_mean_by_bias_adm.csv")
            safe_save_csv(gb_phase, tables_dir / "nrmse_percent_mean_by_bias_phase.csv")
            logger.info("Mean-by-bias CSVs -> %s", tables_dir)
        else:
            logger.warning("Curve-wise: no curves found (results_list is empty).")
    else:
        logger.warning("CSV not found (%s) -> curve-wise tables were skipped.", csv_raw)

    out_df = pd.DataFrame(X_test, columns=feature_names)
    out_df["Ymeas_true"] = adm_true
    out_df["Ymeas_pred"] = adm_pred
    out_df["Phase_true"] = phase_true
    out_df["Phase_pred"] = phase_pred

    saved_out = safe_save_csv(out_df, tables_dir / "pointwise_predictions_multi.csv")
    logger.info("Pointwise predictions -> %s", saved_out)

    logger.info("Done. Outputs written to: %s", analysis_root)


if __name__ == "__main__":
    main()
