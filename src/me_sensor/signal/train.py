#!/usr/bin/env python3
"""Training pipeline for the Signal@5Hz MLP surrogate."""

from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Fall back to sklearn MLP when TensorFlow is unavailable.
USE_TF = True
try:
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models, regularizers
except Exception:
    USE_TF = False
    from sklearn.neural_network import MLPRegressor

    print(
        "Warning: TensorFlow is not available; using sklearn.neural_network.MLPRegressor as fallback."
    )


DEFAULT_SEED = 42
DEFAULT_DATA_PATH = Path("data/signal_training_data.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/signal")

DEFAULT_TEST_SIZE = 0.11
DEFAULT_VAL_SIZE = 0.15
DEFAULT_POLY_DEGREE = 1
DEFAULT_SCALE_TARGET = True
DEFAULT_ROUND_DECIMALS = 3

DEFAULT_EPOCHS = 5000
DEFAULT_BATCH_SIZE = 64
DEFAULT_EARLYSTOP_PATIENCE = 20
DEFAULT_VERBOSE = 1

DEFAULT_LOSS_FUNCTION = "huber"
DEFAULT_HUBER_DELTA = 0.75

DEFAULT_LR_MODE = "fixed"
DEFAULT_START_LR = 1e-3
DEFAULT_REDUCE_FACTOR = 0.5
DEFAULT_REDUCE_PATIENCE = 8
DEFAULT_REDUCE_MIN_LR = 1e-6
DEFAULT_REDUCE_COOLDOWN = 2
DEFAULT_REDUCE_MIN_DELTA = 1e-6

DEFAULT_VOLT_WEIGHT_VALUES = [0.005, 0.01]
DEFAULT_VOLT_WEIGHT_FACTOR = 17.5


from me_sensor.common.metrics import mae, r2, rmse  # noqa: E402
from me_sensor.common.repro import seed_keras  # noqa: E402
from me_sensor.common.run_io import (  # noqa: E402
    json_default as _json_default,
)
from me_sensor.common.run_io import (  # noqa: E402
    make_run_dir,
    write_json,
)


def evaluate(y_true, y_pred, sample_weight=None) -> dict:
    return {
        "rmse": rmse(y_true, y_pred, sample_weight=sample_weight),
        "mae": mae(y_true, y_pred, sample_weight=sample_weight),
        "r2": r2(y_true, y_pred, sample_weight=sample_weight),
    }


from me_sensor.common.parsing import parse_float_list  # noqa: E402


def build_keras_model(
    input_dim: int, l2: float, dropout_rate: float, lr: float, loss: str, huber_delta: float
):
    # dropout_rate retained for signature compatibility; not used in this architecture.
    model = models.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2)),
            layers.Dense(1),
        ]
    )

    loss_key = (loss or "mse").strip().lower()
    if loss_key == "huber":
        loss_fn = tf.keras.losses.Huber(delta=float(huber_delta))
    else:
        loss_fn = "mse"

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(lr)),
        loss=loss_fn,
        metrics=[tf.keras.metrics.MeanAbsoluteError()],
    )
    return model


if USE_TF:

    class LRAudit(callbacks.Callback):
        def on_train_begin(self, logs=None):
            if hasattr(self.model, "history"):
                self.model.history.history.setdefault("lr", [])

        def on_epoch_end(self, epoch, logs=None):
            lr_val = None
            try:
                lr_val = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
            except Exception:
                try:
                    lr_attr = self.model.optimizer.learning_rate
                    lr_val = float(lr_attr.numpy()) if hasattr(lr_attr, "numpy") else None
                except Exception:
                    lr_val = None
            if hasattr(self.model, "history"):
                self.model.history.history.setdefault("lr", []).append(lr_val)


def prepare_df(df: pd.DataFrame, round_decimals: int = 3, poly_degree: int = 1):
    df = df.copy()
    # Preserve original CSV row numbers for split/index export.
    df["_row_id"] = np.arange(len(df), dtype=int)

    for c in list(df.columns):
        if "frequency" in c.lower() or c.lower() in ("n_runs", "nruns", "runs", "run"):
            df.drop(columns=[c], inplace=True, errors="ignore")

    bias_col = (
        "Biasfield_mT"
        if "Biasfield_mT" in df.columns
        else next((c for c in df.columns if "bias" in c.lower()), None)
    )
    volt_col = (
        "Voltage_V"
        if "Voltage_V" in df.columns
        else next((c for c in df.columns if "volt" in c.lower()), None)
    )
    target_col = (
        "Signal_V"
        if "Signal_V" in df.columns
        else next((c for c in df.columns if "signal" in c.lower()), None)
    )

    if not (bias_col and volt_col and target_col):
        raise ValueError(
            f"Could not find all required columns. Available columns: {list(df.columns)}"
        )

    if round_decimals is not None:
        df[bias_col] = pd.to_numeric(df[bias_col], errors="coerce").round(round_decimals)
        df[volt_col] = pd.to_numeric(df[volt_col], errors="coerce").round(round_decimals)

    df = df.dropna(subset=[bias_col, volt_col, target_col]).reset_index(drop=True)

    X = df[[bias_col, volt_col]].copy()
    y = df[target_col].astype(float).values.reshape(-1, 1)
    row_ids = df["_row_id"].astype(int).to_numpy()

    poly_obj = None
    if poly_degree and poly_degree > 1:
        poly_obj = PolynomialFeatures(degree=int(poly_degree), include_bias=False)
        X = pd.DataFrame(
            poly_obj.fit_transform(X), columns=poly_obj.get_feature_names_out([bias_col, volt_col])
        )

    return X, y.ravel(), row_ids, (bias_col, volt_col, target_col), poly_obj


def save_history_variants(history_dict: dict, outdir: Path, basename: str = "history"):
    out_json = outdir / f"{basename}.json"
    out_pkl = outdir / f"{basename}.pkl"
    out_job = outdir / f"{basename}.joblib"
    out_csv = outdir / f"{basename}.csv"

    try:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(history_dict, f, indent=2, default=_json_default)
    except Exception as e:
        print("Warning: could not save history.json:", e)

    try:
        joblib.dump(history_dict, out_job)
        joblib.dump(history_dict, out_pkl)
    except Exception as e:
        print("Warning: could not save history.pkl/joblib:", e)

    try:
        pd.DataFrame(history_dict).to_csv(out_csv, index=False)
    except Exception:
        pass

    return out_json, out_pkl, out_csv


def make_sample_weights_from_voltage_series(
    volt_series: pd.Series,
    factor: float,
    round_decimals: int,
    volt_weight_values: list[float] | None = None,
):
    n = len(volt_series)
    sw = np.ones(n, dtype=float)
    values = volt_weight_values if volt_weight_values is not None else DEFAULT_VOLT_WEIGHT_VALUES

    atol = 10 ** (-round_decimals - 1)
    for v in values:
        mask = np.isclose(volt_series.values.astype(float), float(v), atol=atol)
        if np.any(mask):
            sw[mask] = float(factor)
    return sw


def stratified_train_val_test_split_by_voltage(
    X_df,
    y,
    row_ids,
    sw_full,
    volt_col_name: str,
    n_bins: int,
    test_size: float,
    val_size: float,
    random_state: int,
):
    if isinstance(X_df, pd.DataFrame):
        X_arr = X_df.values
        volt = X_df[volt_col_name].astype(float).values
        cols = X_df.columns
    else:
        X_arr = np.asarray(X_df)
        volt = X_arr[:, 1].astype(float)
        cols = [f"feat_{i}" for i in range(X_arr.shape[1])]

    n_total = X_arr.shape[0]
    idx = np.arange(n_total)

    # Degenerate case: stratification is undefined when voltage is constant.
    if np.nanmin(volt) == np.nanmax(volt):
        train_rem_idx, test_idx = train_test_split(
            idx, test_size=test_size, random_state=random_state, shuffle=True
        )
        if val_size <= 0:
            train_idx = train_rem_idx
            val_idx = np.array([], dtype=int)
        else:
            val_frac = val_size / (1.0 - test_size)
            train_idx, val_idx = train_test_split(
                train_rem_idx, test_size=val_frac, random_state=random_state, shuffle=True
            )

        X_train = X_arr[train_idx]
        y_train = y[train_idx]
        sw_train = sw_full[train_idx]
        X_val = X_arr[val_idx] if val_idx.size > 0 else np.empty((0, X_arr.shape[1]))
        y_val = y[val_idx] if val_idx.size > 0 else np.array([])
        sw_val = sw_full[val_idx] if val_idx.size > 0 else np.array([])
        X_test = X_arr[test_idx]
        y_test = y[test_idx]
        sw_test = sw_full[test_idx]
        row_train = row_ids[train_idx]
        row_val = row_ids[val_idx] if val_idx.size > 0 else np.array([], dtype=int)
        row_test = row_ids[test_idx]

        return (
            pd.DataFrame(X_train, columns=cols),
            pd.DataFrame(X_val, columns=cols),
            pd.DataFrame(X_test, columns=cols),
            y_train,
            y_val,
            y_test,
            sw_train,
            sw_val,
            sw_test,
            row_train,
            row_val,
            row_test,
        )

    bins = np.linspace(np.nanmin(volt), np.nanmax(volt), int(n_bins) + 1)
    volt_bin = np.digitize(volt, bins, right=True)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    try:
        train_rem_idx, test_idx = next(sss1.split(idx, volt_bin))
    except Exception as e:
        print("Warning: stratified split (test) failed:", e)
        train_rem_idx, test_idx = train_test_split(
            idx, test_size=test_size, random_state=random_state, shuffle=True
        )

    X_test = X_arr[test_idx]
    y_test = y[test_idx]
    sw_test = sw_full[test_idx]

    if val_size <= 0:
        train_idx = train_rem_idx
        val_idx = np.array([], dtype=int)
    else:
        val_frac = val_size / (1.0 - test_size)
        if not (0.0 < val_frac < 1.0):
            raise ValueError(
                f"Invalid VAL_SIZE relative to TEST_SIZE: val_frac_on_remaining={val_frac}"
            )
        volt_bin_rem = volt_bin[train_rem_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=random_state)
        try:
            train_idx_rel, val_idx_rel = next(sss2.split(train_rem_idx, volt_bin_rem))
            train_idx = train_rem_idx[train_idx_rel]
            val_idx = train_rem_idx[val_idx_rel]
        except Exception as e:
            print("Warning: stratified split (validation) failed:", e)
            train_idx, val_idx = train_test_split(
                train_rem_idx, test_size=val_frac, random_state=random_state, shuffle=True
            )

    X_train = X_arr[train_idx]
    y_train = y[train_idx]
    sw_train = sw_full[train_idx]
    X_val = X_arr[val_idx] if val_idx.size > 0 else np.empty((0, X_arr.shape[1]))
    y_val = y[val_idx] if val_idx.size > 0 else np.array([])
    sw_val = sw_full[val_idx] if val_idx.size > 0 else np.array([])
    row_train = row_ids[train_idx]
    row_val = row_ids[val_idx] if val_idx.size > 0 else np.array([], dtype=int)
    row_test = row_ids[test_idx]

    return (
        pd.DataFrame(X_train, columns=cols),
        pd.DataFrame(X_val, columns=cols),
        pd.DataFrame(X_test, columns=cols),
        y_train,
        y_val,
        y_test,
        sw_train,
        sw_val,
        sw_test,
        row_train,
        row_val,
        row_test,
    )


def train_run_for_weights(
    X_df,
    y,
    row_ids,
    sw_full,
    outdir_run: Path,
    run_tag: str,
    volt_col_name: str,
    *,
    test_size: float,
    val_size: float,
    random_state: int,
    poly_degree: int,
    scale_target: bool,
    epochs: int,
    batch_size: int,
    earlystop_patience: int,
    verbose: int,
    loss_function: str,
    huber_delta: float,
    start_lr: float,
    use_reduce_lr: bool,
    reduce_factor: float,
    reduce_patience: int,
    reduce_min_lr: float,
    reduce_cooldown: int,
    reduce_min_delta: float,
):
    outdir_run.mkdir(parents=True, exist_ok=True)

    (
        X_train_df,
        X_val_df,
        X_test_df,
        y_train,
        y_val,
        y_test,
        sw_train,
        sw_val,
        sw_test,
        train_row_ids,
        val_row_ids,
        test_row_ids,
    ) = stratified_train_val_test_split_by_voltage(
        X_df,
        y,
        row_ids,
        sw_full,
        volt_col_name,
        n_bins=12,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    scaler_X = StandardScaler().fit(X_train_df.values)
    X_train = scaler_X.transform(X_train_df.values)
    X_val = (
        scaler_X.transform(X_val_df.values)
        if len(X_val_df) > 0
        else np.empty((0, X_train.shape[1]))
    )
    X_test = scaler_X.transform(X_test_df.values)

    if scale_target:
        scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        y_train_s = scaler_y.transform(y_train.reshape(-1, 1)).ravel()
        y_val_s = (
            scaler_y.transform(y_val.reshape(-1, 1)).ravel() if y_val.size > 0 else np.array([])
        )
        y_test_s = scaler_y.transform(y_test.reshape(-1, 1)).ravel()
    else:
        scaler_y = None
        y_train_s = y_train
        y_val_s = y_val
        y_test_s = y_test

    record: dict[str, Any] = {
        "run_tag": run_tag,
        "outdir": str(outdir_run),
        "n_train": int(len(train_row_ids)),
        "n_val": int(len(val_row_ids)),
        "n_test": int(len(test_row_ids)),
        "model_type": None,
        "best_val_loss": float("inf"),
        "val_rmse": float("nan"),
        "val_mae": float("nan"),
        "val_r2": float("nan"),
        "test_rmse": float("inf"),
        "test_mae": float("nan"),
        "test_r2": float("nan"),
        "train_rmse": float("nan"),
        "train_mae": float("nan"),
        "train_r2": float("nan"),
        "model_path": None,
    }

    t0 = time.perf_counter()

    if USE_TF:
        model = build_keras_model(
            input_dim=X_train.shape[1],
            l2=1e-4,
            dropout_rate=0.12,
            lr=start_lr,
            loss=loss_function,
            huber_delta=huber_delta,
        )

        es = callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(earlystop_patience),
            restore_best_weights=True,
            min_delta=1e-5,
            verbose=1,
        )

        cb_list = [es, LRAudit()]

        if use_reduce_lr:
            rlrop = callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=float(reduce_factor),
                patience=int(reduce_patience),
                min_lr=float(reduce_min_lr),
                cooldown=int(reduce_cooldown),
                min_delta=float(reduce_min_delta),
                verbose=1,
            )
            cb_list.append(rlrop)

        val_data = (
            (X_val, y_val_s, sw_val)
            if (sw_val is not None and len(X_val) > 0)
            else (X_val, y_val_s)
        )

        hist = model.fit(
            X_train,
            y_train_s,
            validation_data=val_data,
            epochs=int(epochs),
            batch_size=int(batch_size),
            callbacks=cb_list,
            verbose=int(verbose),
            sample_weight=sw_train,
            shuffle=True,
        )
        history_dict = hist.history if hasattr(hist, "history") else {}

        y_train_pred_s = model.predict(X_train, verbose=0).ravel()
        y_val_pred_s = model.predict(X_val, verbose=0).ravel() if len(X_val) > 0 else np.array([])
        y_test_pred_s = model.predict(X_test, verbose=0).ravel()

        if scale_target and scaler_y is not None:
            y_train_pred = scaler_y.inverse_transform(y_train_pred_s.reshape(-1, 1)).ravel()
            y_val_pred = (
                scaler_y.inverse_transform(y_val_pred_s.reshape(-1, 1)).ravel()
                if y_val.size > 0
                else np.array([])
            )
            y_test_pred = scaler_y.inverse_transform(y_test_pred_s.reshape(-1, 1)).ravel()

            y_train_true = scaler_y.inverse_transform(y_train_s.reshape(-1, 1)).ravel()
            y_val_true = (
                scaler_y.inverse_transform(y_val_s.reshape(-1, 1)).ravel()
                if y_val.size > 0
                else np.array([])
            )
            y_test_true = scaler_y.inverse_transform(y_test_s.reshape(-1, 1)).ravel()
        else:
            y_train_pred, y_val_pred, y_test_pred = y_train_pred_s, y_val_pred_s, y_test_pred_s
            y_train_true, y_val_true, y_test_true = y_train_s, y_val_s, y_test_s

        model_path = outdir_run / "mlp_signal_model.keras"
        model.save(str(model_path))

        save_history_variants(
            {k: np.array(v).tolist() for k, v in (history_dict or {}).items()},
            outdir_run,
            basename="history",
        )

        val_loss_arr = np.array(history_dict.get("val_loss", []), dtype=float)
        best_val_loss = float(np.nanmin(val_loss_arr)) if val_loss_arr.size > 0 else float("inf")

        record.update(
            {
                "model_type": "keras",
                "best_val_loss": best_val_loss,
                "val_rmse": float(evaluate(y_val_true, y_val_pred)["rmse"])
                if y_val.size > 0
                else float("nan"),
                "val_mae": float(evaluate(y_val_true, y_val_pred)["mae"])
                if y_val.size > 0
                else float("nan"),
                "val_r2": float(evaluate(y_val_true, y_val_pred)["r2"])
                if y_val.size > 0
                else float("nan"),
                "test_rmse": float(evaluate(y_test_true, y_test_pred)["rmse"]),
                "test_mae": float(evaluate(y_test_true, y_test_pred)["mae"]),
                "test_r2": float(evaluate(y_test_true, y_test_pred)["r2"]),
                "train_rmse": float(evaluate(y_train_true, y_train_pred)["rmse"]),
                "train_mae": float(evaluate(y_train_true, y_train_pred)["mae"]),
                "train_r2": float(evaluate(y_train_true, y_train_pred)["r2"]),
                "model_path": str(model_path),
            }
        )

    else:
        mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=float(start_lr),
            max_iter=5000,
            random_state=int(random_state),
        )
        try:
            mlp.fit(X_train, y_train_s, sample_weight=sw_train)
        except TypeError:
            print(
                f"[{run_tag}] Note: sklearn MLP does not support sample_weight; proceeding without sample weights."
            )
            mlp.fit(X_train, y_train_s)

        history_dict = {"loss": getattr(mlp, "loss_curve_", [])}

        y_train_pred_s = mlp.predict(X_train)
        y_val_pred_s = mlp.predict(X_val) if len(X_val) > 0 else np.array([])
        y_test_pred_s = mlp.predict(X_test)

        if scale_target and scaler_y is not None:
            y_train_pred = scaler_y.inverse_transform(y_train_pred_s.reshape(-1, 1)).ravel()
            y_val_pred = (
                scaler_y.inverse_transform(y_val_pred_s.reshape(-1, 1)).ravel()
                if y_val.size > 0
                else np.array([])
            )
            y_test_pred = scaler_y.inverse_transform(y_test_pred_s.reshape(-1, 1)).ravel()

            y_train_true = scaler_y.inverse_transform(y_train_s.reshape(-1, 1)).ravel()
            y_val_true = (
                scaler_y.inverse_transform(y_val_s.reshape(-1, 1)).ravel()
                if y_val.size > 0
                else np.array([])
            )
            y_test_true = scaler_y.inverse_transform(y_test_s.reshape(-1, 1)).ravel()
        else:
            y_train_pred, y_val_pred, y_test_pred = y_train_pred_s, y_val_pred_s, y_test_pred_s
            y_train_true, y_val_true, y_test_true = y_train_s, y_val_s, y_test_s

        model_path = outdir_run / "mlp_signal_model_sklearn.joblib"
        joblib.dump(mlp, model_path)

        save_history_variants(
            {"loss": list(history_dict.get("loss", []))}, outdir_run, basename="history"
        )

        record.update(
            {
                "model_type": "sklearn",
                "best_val_loss": float("nan"),
                "val_rmse": float(evaluate(y_val_true, y_val_pred)["rmse"])
                if y_val.size > 0
                else float("nan"),
                "val_mae": float(evaluate(y_val_true, y_val_pred)["mae"])
                if y_val.size > 0
                else float("nan"),
                "val_r2": float(evaluate(y_val_true, y_val_pred)["r2"])
                if y_val.size > 0
                else float("nan"),
                "test_rmse": float(evaluate(y_test_true, y_test_pred)["rmse"]),
                "test_mae": float(evaluate(y_test_true, y_test_pred)["mae"]),
                "test_r2": float(evaluate(y_test_true, y_test_pred)["r2"]),
                "train_rmse": float(evaluate(y_train_true, y_train_pred)["rmse"]),
                "train_mae": float(evaluate(y_train_true, y_train_pred)["mae"]),
                "train_r2": float(evaluate(y_train_true, y_train_pred)["r2"]),
                "model_path": str(model_path),
            }
        )

    run_time = time.perf_counter() - t0
    record["run_time_s"] = float(run_time)
    record["run_time_hms"] = str(timedelta(seconds=int(run_time)))

    joblib.dump(scaler_X, outdir_run / "scaler_X.pkl")
    if scale_target and scaler_y is not None:
        joblib.dump(scaler_y, outdir_run / "scaler_y.pkl")

    feat_cols = list(X_df.columns) if isinstance(X_df, pd.DataFrame) else ["bias", "volt"]

    train_df = pd.DataFrame(X_train_df.values, columns=feat_cols)
    train_df.insert(0, "True_Signal_V", y_train_true)
    train_df.insert(1, "Pred_Signal_V", y_train_pred)
    train_df.insert(2, "Signal_V_truth", y_train_true)
    train_df.insert(3, "Signal_V_pred", y_train_pred)
    train_df["row_id"] = train_row_ids.astype(int)
    train_df.to_csv(outdir_run / "train_predictions.csv", index=False)

    if len(X_val_df) > 0:
        val_df = pd.DataFrame(X_val_df.values, columns=feat_cols)
        val_df.insert(0, "True_Signal_V", y_val_true)
        val_df.insert(1, "Pred_Signal_V", y_val_pred)
        val_df.insert(2, "Signal_V_truth", y_val_true)
        val_df.insert(3, "Signal_V_pred", y_val_pred)
        val_df["row_id"] = val_row_ids.astype(int)
        val_df.to_csv(outdir_run / "val_predictions.csv", index=False)
    else:
        pd.DataFrame(
            columns=["True_Signal_V", "Pred_Signal_V", "Signal_V_truth", "Signal_V_pred"]
            + feat_cols
            + ["row_id"]
        ).to_csv(outdir_run / "val_predictions.csv", index=False)

    test_df = pd.DataFrame(X_test_df.values, columns=feat_cols)
    test_df.insert(0, "True_Signal_V", y_test_true)
    test_df.insert(1, "Pred_Signal_V", y_test_pred)
    test_df.insert(2, "Signal_V_truth", y_test_true)
    test_df.insert(3, "Signal_V_pred", y_test_pred)
    test_df["row_id"] = test_row_ids.astype(int)
    test_df.to_csv(outdir_run / "test_predictions.csv", index=False)

    np.save(outdir_run / "sample_weights_train.npy", sw_train)
    np.save(outdir_run / "sample_weights_val.npy", sw_val)
    np.save(outdir_run / "sample_weights_test.npy", sw_test)
    np.save(outdir_run / "train_indices.npy", train_row_ids.astype(np.int64))
    np.save(outdir_run / "val_indices.npy", val_row_ids.astype(np.int64))
    np.save(outdir_run / "test_indices.npy", test_row_ids.astype(np.int64))

    metrics_summary = pd.DataFrame(
        {
            "set": ["train", "val", "test"],
            "rmse": [record["train_rmse"], record["val_rmse"], record["test_rmse"]],
            "mae": [record["train_mae"], record["val_mae"], record["test_mae"]],
            "r2": [record["train_r2"], record["val_r2"], record["test_r2"]],
        }
    )
    metrics_summary.to_csv(outdir_run / "metrics_summary.csv", index=False)

    write_json(outdir_run / "run_record.json", record)

    # The loss curve is rendered by ``me_sensor.signal.plot_loss_curve``
    # from history.csv saved above; this trainer no longer emits plots.

    return record


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Signal@5Hz MLP.")

    ap.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to training CSV (default: data/signal_training_data.csv)",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root; checkpoints/<ts>/ created underneath (default: outputs/signal)",
    )

    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    ap.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    ap.add_argument("--round-decimals", type=int, default=DEFAULT_ROUND_DECIMALS)
    ap.add_argument("--poly-degree", type=int, default=DEFAULT_POLY_DEGREE)
    ap.add_argument(
        "--scale-target", action=argparse.BooleanOptionalAction, default=DEFAULT_SCALE_TARGET
    )

    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--earlystop-patience", type=int, default=DEFAULT_EARLYSTOP_PATIENCE)
    ap.add_argument("--verbose", type=int, default=DEFAULT_VERBOSE)

    ap.add_argument("--loss", type=str, default=DEFAULT_LOSS_FUNCTION, choices=["mse", "huber"])
    ap.add_argument("--huber-delta", type=float, default=DEFAULT_HUBER_DELTA)

    ap.add_argument("--start-lr", type=float, default=DEFAULT_START_LR)

    ap.add_argument(
        "--lr-mode",
        type=str,
        default=DEFAULT_LR_MODE,
        choices=["fixed", "reduce"],
        help='Use "reduce" to enable ReduceLROnPlateau, "fixed" to disable.',
    )
    ap.add_argument("--reduce-factor", type=float, default=DEFAULT_REDUCE_FACTOR)
    ap.add_argument("--reduce-patience", type=int, default=DEFAULT_REDUCE_PATIENCE)
    ap.add_argument("--reduce-min-lr", type=float, default=DEFAULT_REDUCE_MIN_LR)
    ap.add_argument("--reduce-cooldown", type=int, default=DEFAULT_REDUCE_COOLDOWN)
    ap.add_argument("--reduce-min-delta", type=float, default=DEFAULT_REDUCE_MIN_DELTA)

    ap.add_argument(
        "--volt-weight-values",
        type=str,
        default=",".join(str(v) for v in DEFAULT_VOLT_WEIGHT_VALUES),
        help="Comma-separated voltage values to up-weight, e.g. '0.005,0.01'",
    )
    ap.add_argument("--volt-weight-factor", type=float, default=DEFAULT_VOLT_WEIGHT_FACTOR)

    ap.add_argument(
        "--save-repro-bundle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write pip_freeze.txt + repro_manifest.json into the checkpoint dir.",
    )
    ap.add_argument(
        "--copy-input-csv-into-repro",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Copy the input CSV into the checkpoint dir for a self-contained bundle.",
    )
    ap.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TensorFlow deterministic ops where supported.",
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


def _build_config_dict(
    *,
    args,
    seed: int,
    data_path: Path,
    output_dir: Path,
    run_dir: Path,
    bias_col: str,
    volt_col: str,
    target_col: str,
    lr_mode: str,
    use_reduce_lr: bool,
    volt_weight_values: list[float],
) -> dict:
    return {
        "seed": seed,
        "data_path": str(data_path),
        "output_dir": str(output_dir),
        "run_dir": str(run_dir),
        "model_backend": "tensorflow" if USE_TF else "sklearn_fallback",
        "columns": {"bias": bias_col, "volt": volt_col, "target": target_col},
        "test_size": float(args.test_size),
        "val_size": float(args.val_size),
        "round_decimals": int(args.round_decimals),
        "poly_degree": int(args.poly_degree),
        "scale_target": bool(args.scale_target),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "earlystop_patience": int(args.earlystop_patience),
        "loss": str(args.loss),
        "huber_delta": float(args.huber_delta),
        "start_lr": float(args.start_lr),
        "lr_mode": lr_mode,
        "reduce_lr": {
            "enabled": bool(use_reduce_lr),
            "factor": float(args.reduce_factor),
            "patience": int(args.reduce_patience),
            "min_lr": float(args.reduce_min_lr),
            "cooldown": int(args.reduce_cooldown),
            "min_delta": float(args.reduce_min_delta),
        },
        "volt_weighting": {
            "values": volt_weight_values,
            "factor": float(args.volt_weight_factor),
        },
    }


def _save_signal_repro_bundle_if_enabled(*, args, run_dir: Path, seed: int) -> None:
    if not bool(getattr(args, "save_repro_bundle", True)):
        return
    from me_sensor.common.repro import save_repro_bundle as _save_repro_bundle

    try:
        tf_version = tf.__version__  # type: ignore[name-defined]
        device = "gpu" if tf.config.list_physical_devices("GPU") else "cpu"  # type: ignore[name-defined]
    except NameError:
        tf_version = ""
        device = "cpu"

    produced = sorted(p for p in run_dir.rglob("*") if p.is_file())
    info = _save_repro_bundle(
        out_dir=run_dir,
        input_csv=Path(args.data_path),
        args_namespace=args,
        seed=seed,
        deterministic=bool(getattr(args, "deterministic", False)),
        produced_files=produced,
        copy_input_csv=bool(getattr(args, "copy_input_csv_into_repro", False)),
        framework_versions={"tensorflow": tf_version} if tf_version else {},
        device=device,
        split_files={
            "train_indices_npy": "train_indices.npy",
            "val_indices_npy": "val_indices.npy",
            "test_indices_npy": "test_indices.npy",
        },
        script_path=Path(__file__).resolve(),
    )
    print("Repro bundle written to", info["manifest"])


def main() -> None:
    args = parse_args()

    seed = int(args.seed)
    seed_keras(seed)

    output_dir = Path(args.output_dir)
    checkpoints_root = output_dir / "checkpoints"
    run_dir = make_run_dir(checkpoints_root)

    data_path = Path(args.data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {data_path}")

    df = pd.read_csv(data_path)
    X_df, y, row_ids, colnames, poly_obj = prepare_df(
        df,
        round_decimals=int(args.round_decimals),
        poly_degree=int(args.poly_degree),
    )
    bias_col, volt_col, target_col = colnames

    if volt_col in X_df.columns:
        volt_series = X_df[volt_col].astype(float)
    else:
        volt_series = X_df.iloc[:, 1].astype(float)

    volt_weight_values = parse_float_list(args.volt_weight_values)
    sw = make_sample_weights_from_voltage_series(
        volt_series=volt_series,
        factor=float(args.volt_weight_factor),
        round_decimals=int(args.round_decimals),
        volt_weight_values=volt_weight_values,
    )

    lr_mode = (args.lr_mode or "fixed").strip().lower()
    use_reduce_lr = True if lr_mode.startswith("reduce") else False

    config = _build_config_dict(
        args=args,
        seed=seed,
        data_path=data_path,
        output_dir=output_dir,
        run_dir=run_dir,
        bias_col=bias_col,
        volt_col=volt_col,
        target_col=target_col,
        lr_mode=lr_mode,
        use_reduce_lr=use_reduce_lr,
        volt_weight_values=volt_weight_values,
    )
    write_json(run_dir / "config.json", config)

    print("Output directory:", run_dir)
    print("CSV loaded. Shape:", df.shape)
    print("Features shape:", X_df.shape, "Target shape:", y.shape, "Columns:", colnames)
    print(
        "VOLT_WEIGHT_FACTOR =",
        float(args.volt_weight_factor),
        "VOLT_WEIGHT_VALUES =",
        volt_weight_values,
    )
    print("Backend:", "TensorFlow" if USE_TF else "sklearn fallback")

    rec = train_run_for_weights(
        X_df=X_df,
        y=y,
        row_ids=row_ids,
        sw_full=sw,
        outdir_run=run_dir,
        run_tag=f"voltFactor_{float(args.volt_weight_factor)}",
        volt_col_name=volt_col,
        test_size=float(args.test_size),
        val_size=float(args.val_size),
        random_state=seed,
        poly_degree=int(args.poly_degree),
        scale_target=bool(args.scale_target),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        earlystop_patience=int(args.earlystop_patience),
        verbose=int(args.verbose),
        loss_function=str(args.loss),
        huber_delta=float(args.huber_delta),
        start_lr=float(args.start_lr),
        use_reduce_lr=bool(use_reduce_lr),
        reduce_factor=float(args.reduce_factor),
        reduce_patience=int(args.reduce_patience),
        reduce_min_lr=float(args.reduce_min_lr),
        reduce_cooldown=int(args.reduce_cooldown),
        reduce_min_delta=float(args.reduce_min_delta),
    )

    print("Single run completed. Result:")
    print(json.dumps(rec, indent=2, default=_json_default))

    _save_signal_repro_bundle_if_enabled(args=args, run_dir=run_dir, seed=seed)


if __name__ == "__main__":
    main()
