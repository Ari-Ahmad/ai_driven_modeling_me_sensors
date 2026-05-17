#!/usr/bin/env python3
"""Learning-curve experiment for the signal MLP surrogate."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import callbacks, layers, models, regularizers

from me_sensor.common.metrics import mae as _mae
from me_sensor.common.metrics import r2 as _r2
from me_sensor.common.metrics import rmse as _rmse

DEFAULT_INPUT_CSV = Path("data/signal_training_data.csv")
DEFAULT_OUT_ROOT = Path("outputs/learn_study/signal")

DEFAULT_FRACTIONS = [0.05, 0.25, 0.5, 0.75, 1.0]
DEFAULT_N_REPEATS = 10
DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.11
DEFAULT_VAL_SIZE = 0.15
DEFAULT_EPOCHS = 2000
DEFAULT_BATCH_SIZE = 64
DEFAULT_EARLYSTOP_PATIENCE = 15
DEFAULT_START_LR = 1e-3
DEFAULT_HUBER_DELTA = 0.75
EPS = 1e-12


def make_json_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if obj is None:
        return None
    try:
        json.dumps(obj)
        return obj
    except (TypeError, OverflowError):
        return str(obj)


def pick_cols(df: pd.DataFrame) -> tuple[str, str, str]:
    bias_col = next((c for c in df.columns if "bias" in c.lower()), None)
    volt_col = next((c for c in df.columns if "volt" in c.lower()), None)
    target_col = next((c for c in df.columns if "signal" in c.lower()), None)
    if not all([bias_col, volt_col, target_col]):
        raise ValueError(
            "Could not find required columns. "
            f"Found: bias={bias_col}, volt={volt_col}, target={target_col}. "
            f"Columns: {df.columns.tolist()}"
        )
    return str(bias_col), str(volt_col), str(target_col)


def stratified_split_by_voltage(
    indices: np.ndarray, volt: np.ndarray, test_size: float, random_state: int, n_bins: int = 12
):
    bins = np.linspace(np.nanmin(volt), np.nanmax(volt), int(n_bins) + 1)
    volt_bin = np.digitize(volt[indices], bins, right=True)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    try:
        rel_train, rel_test = next(sss.split(indices, volt_bin))
    except Exception:
        rel_train, rel_test = train_test_split(
            np.arange(len(indices)), test_size=test_size, random_state=random_state, shuffle=True
        )
    return indices[rel_train], indices[rel_test]


def build_keras_model(input_dim: int, lr: float, huber_delta: float) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(lr)),
        loss=tf.keras.losses.Huber(delta=float(huber_delta)),
        metrics=[tf.keras.metrics.MeanAbsoluteError()],
    )
    return model


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": _mae(y_true, y_pred),
        "rmse": _rmse(y_true, y_pred),
        "r2": _r2(y_true, y_pred),
    }


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_run_dir(
    out_root: Path, run_dir: Path | None, run_name: str | None, new_run: bool
) -> Path:
    out_root = Path(out_root)
    ensure_dir(out_root)

    if run_dir is not None:
        rd = Path(run_dir)
        ensure_dir(rd)
        return rd

    if run_name is None or str(run_name).strip() == "":
        run_name = "paper_run_signal_default"

    if new_run:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        rd = out_root / f"{run_name}__{stamp}"
        ensure_dir(rd)
        return rd

    rd = out_root / run_name
    ensure_dir(rd)
    return rd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Learning-curve study for the signal MLP surrogate.")
    ap.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Input CSV (default: data/signal_training_data.csv)",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Outputs root folder (default: outputs/learn_study/signal)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Explicit run directory under outputs/ (recommended for paper reproducibility).",
    )
    ap.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under out-root (default: paper_run_signal_default)",
    )
    ap.add_argument(
        "--new-run",
        action="store_true",
        help="If set, creates a timestamped run folder under out-root (run-name__YYYY-mm-dd_HH-MM-SS).",
    )

    ap.add_argument("--fractions", type=float, nargs="+", default=DEFAULT_FRACTIONS)
    ap.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    ap.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    ap.add_argument(
        "--test-indices",
        type=Path,
        default=None,
        help="Path to test_indices.npy from the main training run. If provided, "
        "uses these fixed indices as test set instead of a new random split.",
    )

    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--earlystop-patience", type=int, default=DEFAULT_EARLYSTOP_PATIENCE)
    ap.add_argument("--start-lr", type=float, default=DEFAULT_START_LR)
    ap.add_argument("--huber-delta", type=float, default=DEFAULT_HUBER_DELTA)

    ap.add_argument(
        "--save-per-run-artifacts",
        action="store_true",
        help="If set, saves model/scalers/history per fraction/repeat (bigger output).",
    )
    ap.add_argument(
        "--save-test-predictions",
        action="store_true",
        help="If set, saves y_pred_test.npy per run (useful for later analysis).",
    )

    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config file. Flag values on the CLI win.",
    )
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config key. Repeatable.",
    )

    from me_sensor.common.config import resolve

    return resolve(ap)


def main() -> None:
    args = parse_args()

    np.random.seed(int(args.seed))
    tf.random.set_seed(int(args.seed))

    run_dir = resolve_run_dir(args.out_root, args.run_dir, args.run_name, bool(args.new_run))
    ensure_dir(run_dir)

    raw_csv_path = run_dir / "results_raw.csv"
    raw_csv_legacy_path = run_dir / "learning_curve_raw_results.csv"
    agg_csv_path = run_dir / "learning_curve_aggregated.csv"
    meta_json_path = run_dir / "learning_curve_meta.json"

    print("[INFO] Input CSV:", args.input_csv)
    print("[INFO] Run directory:", run_dir.resolve())

    if not Path(args.input_csv).exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    df = pd.read_csv(args.input_csv)
    bias_col, volt_col, target_col = pick_cols(df)

    df = df[[bias_col, volt_col, target_col]].dropna().reset_index(drop=True)
    X = df[[bias_col, volt_col]].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32).reshape(-1, 1)

    indices = np.arange(len(df))

    if args.test_indices is not None:
        test_indices_path = Path(args.test_indices).resolve()
        if not test_indices_path.exists():
            raise FileNotFoundError(f"--test-indices file not found: {test_indices_path}")
        test_idx = np.load(str(test_indices_path)).astype(int)
        train_idx = np.array([i for i in indices if i not in set(test_idx.tolist())], dtype=int)
        print(f"[INFO] Loaded test indices from: {test_indices_path} ({len(test_idx)} test points)")
    else:
        volt = df[volt_col].values.astype(np.float32)
        train_idx, test_idx = stratified_split_by_voltage(
            indices, volt, test_size=float(args.test_size), random_state=int(args.seed)
        )
        print(
            f"[INFO] Created stratified test split (seed={args.seed}, test_size={args.test_size})"
        )

    X_train_full = X[train_idx]
    y_train_full = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    print(f"[INFO] Train full: {X_train_full.shape}, Test: {X_test.shape}")

    rms_true_test = float(np.sqrt(np.mean(y_test**2)))
    if rms_true_test <= EPS:
        raise ValueError("RMS(y_test) is approximately zero; nRMSE is not meaningful/defined.")
    print(f"[INFO] RMS(y_test) = {rms_true_test:g}")

    np.save(run_dir / "X_test.npy", X_test)
    np.save(run_dir / "y_test.npy", y_test)
    np.save(run_dir / "test_idx.npy", test_idx)
    np.save(run_dir / "train_idx.npy", train_idx)

    results = []

    fractions = [float(f) for f in args.fractions]
    n_repeats = int(args.n_repeats)

    for frac in fractions:
        pct = int(round(frac * 100))
        for rep in range(n_repeats):
            print(f"\n[Frac={frac:.2f} ({pct}%) | Repeat={rep + 1}/{n_repeats}]")

            rep_seed = int(args.seed) + pct * 1000 + rep
            np.random.seed(rep_seed)
            tf.random.set_seed(rep_seed)

            if frac < 1.0:
                raw_sub_size = int(np.floor(frac * len(X_train_full)))
                sub_size = max(2, raw_sub_size)
                if raw_sub_size < 2:
                    print(
                        f"[WARN] requested subset size={raw_sub_size} for frac={frac:.4f}; "
                        "using minimum subset size=2 to keep training enabled."
                    )
                sub_idx = np.random.choice(
                    np.arange(len(X_train_full)), size=sub_size, replace=False
                )
                X_tr_sub = X_train_full[sub_idx]
                y_tr_sub = y_train_full[sub_idx]
            else:
                X_tr_sub, y_tr_sub = X_train_full.copy(), y_train_full.copy()
                sub_idx = np.arange(len(X_train_full))

            # Validation split inside the subset is stratified by voltage (column index 1), matching train.py.
            val_size_eff = min(float(args.val_size), 0.5)
            volt_sub = X_tr_sub[:, 1]
            sub_indices = np.arange(len(X_tr_sub))
            bins = np.linspace(np.nanmin(volt_sub), np.nanmax(volt_sub), 13)
            volt_bin_sub = np.digitize(volt_sub, bins, right=True)
            sss_val = StratifiedShuffleSplit(
                n_splits=1, test_size=val_size_eff, random_state=rep_seed
            )
            try:
                rel_train_val, rel_val = next(sss_val.split(sub_indices, volt_bin_sub))
            except Exception:
                rel_train_val, rel_val = train_test_split(
                    sub_indices, test_size=val_size_eff, random_state=rep_seed, shuffle=True
                )
            X_train, X_val = X_tr_sub[rel_train_val], X_tr_sub[rel_val]
            y_train, y_val = y_tr_sub[rel_train_val], y_tr_sub[rel_val]

            scaler_X = StandardScaler().fit(X_train)
            scaler_y = StandardScaler().fit(y_train)

            X_train_s = scaler_X.transform(X_train)
            X_val_s = scaler_X.transform(X_val)
            X_test_s = scaler_X.transform(X_test)

            y_train_s = scaler_y.transform(y_train)
            y_val_s = scaler_y.transform(y_val)

            tf.keras.backend.clear_session()
            model = build_keras_model(
                input_dim=int(X_train_s.shape[1]),
                lr=float(args.start_lr),
                huber_delta=float(args.huber_delta),
            )

            cb_list = [
                callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=int(args.earlystop_patience),
                    restore_best_weights=True,
                    verbose=0,
                ),
                callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6,
                    verbose=0,
                ),
            ]

            history = model.fit(
                X_train_s,
                y_train_s,
                validation_data=(X_val_s, y_val_s),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                verbose=0,
                callbacks=cb_list,
                shuffle=True,
            )

            y_pred_s = model.predict(X_test_s, verbose=0)
            y_pred = scaler_y.inverse_transform(y_pred_s)

            metrics = evaluate_metrics(y_test, y_pred)
            nrmse_ratio = float(metrics["rmse"] / max(rms_true_test, EPS))
            nrmse_pct = float(100.0 * nrmse_ratio)

            print(
                f"MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} nRMSE%={nrmse_pct:.2f} R2={metrics['r2']:.4f}"
            )

            run_name = f"fraction{pct:03d}_repeat{rep:02d}"
            run_subdir = run_dir / "runs" / f"fraction_{pct}pc" / run_name

            if bool(args.save_per_run_artifacts) or bool(args.save_test_predictions):
                ensure_dir(run_subdir)

            if bool(args.save_per_run_artifacts):
                model.save(run_subdir / "model.keras")
                # Scaler params are written as JSON for portability rather than via joblib.
                scaler_meta = {
                    "scaler_X": {
                        "mean_": scaler_X.mean_.tolist(),
                        "scale_": scaler_X.scale_.tolist(),
                        "var_": scaler_X.var_.tolist(),
                    },
                    "scaler_y": {
                        "mean_": scaler_y.mean_.tolist(),
                        "scale_": scaler_y.scale_.tolist(),
                        "var_": scaler_y.var_.tolist(),
                    },
                }
                with open(run_subdir / "scalers.json", "w", encoding="utf-8") as f:
                    json.dump(make_json_serializable(scaler_meta), f, indent=2)

                with open(run_subdir / "history.json", "w", encoding="utf-8") as f:
                    json.dump(make_json_serializable(history.history), f, indent=2)

                chosen_global_idx = train_idx[sub_idx]
                np.save(run_subdir / "subset_train_idx_global.npy", chosen_global_idx)

            if bool(args.save_test_predictions):
                np.save(run_subdir / "y_pred_test.npy", y_pred)

            results.append(
                {
                    "fraction": float(frac),
                    "fraction_percent": int(pct),
                    "repeat": int(rep),
                    "n_train_points": int(len(X_train)),
                    "mae": float(metrics["mae"]),
                    "rmse": float(metrics["rmse"]),
                    "r2": float(metrics["r2"]),
                    "rms_true_test": float(rms_true_test),
                    "nrmse_ratio": float(nrmse_ratio),
                    "nrmse_pct": float(nrmse_pct),
                }
            )

            # Persist after each run so an interruption keeps partial results; legacy filename is an alias.
            pd.DataFrame(results).to_csv(raw_csv_path, index=False)
            pd.DataFrame(results).to_csv(raw_csv_legacy_path, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(raw_csv_path, index=False)
    results_df.to_csv(raw_csv_legacy_path, index=False)

    if not results_df.empty:
        agg = results_df.groupby("fraction_percent").agg(
            {
                "n_train_points": "first",
                "mae": ["mean", "std"],
                "rmse": ["mean", "std"],
                "r2": ["mean", "std"],
                "nrmse_pct": ["mean", "std"],
            }
        )
        agg.columns = ["_".join(col).strip() for col in agg.columns.values]
        agg = agg.reset_index()
        agg.to_csv(agg_csv_path, index=False)
    else:
        agg = pd.DataFrame()

    meta = {
        "input_csv": str(Path(args.input_csv)),
        "run_dir": str(run_dir),
        "out_root": str(Path(args.out_root)),
        "fractions": fractions,
        "n_repeats": int(args.n_repeats),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "earlystop_patience": int(args.earlystop_patience),
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "val_size": float(args.val_size),
        "start_lr": float(args.start_lr),
        "loss": "Huber",
        "huber_delta": float(args.huber_delta),
        "model_layers": [64, 64, 64],
        "columns_used": {
            "bias_col": bias_col,
            "volt_col": volt_col,
            "target_col": target_col,
        },
        "fixed_test": {
            "n_test_points": int(len(X_test)),
            "rms_true_test": float(rms_true_test),
            "test_idx_file": "test_idx.npy",
            "y_test_file": "y_test.npy",
            "X_test_file": "X_test.npy",
        },
        "artifacts": {
            "raw_results_csv": raw_csv_path.name,
            "raw_results_csv_legacy": raw_csv_legacy_path.name,
            "aggregated_csv": agg_csv_path.name,
        },
        "per_run_artifacts": bool(args.save_per_run_artifacts),
        "save_test_predictions": bool(args.save_test_predictions),
    }

    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(meta), f, indent=2)

    print("\n[DONE]")
    print(f"-> Run directory: {run_dir.resolve()}")
    print(f"-> Raw results: {raw_csv_path}")
    if not agg.empty:
        print(f"-> Aggregated: {agg_csv_path}")
    print(f"-> Metadata: {meta_json_path}")


if __name__ == "__main__":
    main()
