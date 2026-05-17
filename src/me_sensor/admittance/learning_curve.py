"""Learning-curve experiment for the admittance multi-output surrogate."""

import argparse
import json
import platform
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model

from me_sensor.common.metrics import mae as _mae
from me_sensor.common.metrics import mse as _mse
from me_sensor.common.metrics import r2 as _r2
from me_sensor.common.metrics import rmse as _rmse
from me_sensor.common.parsing import parse_float_list as parse_fractions
from me_sensor.common.repro import seed_keras

DEFAULT_DATA_PATH = Path("data/admittance_curves.csv")
DEFAULT_OUT_DIR = Path("outputs/learn_study/admittance")


def parse_top_combos(s: str) -> list[tuple[int, int]]:
    """Parse ``3x32`` or ``3x32,4x64`` into ``[(depth, width), ...]``."""
    combos: list[tuple[int, int]] = []
    for part in s.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if "x" not in part:
            raise ValueError(f"Invalid format for --top-combos: '{part}'. Expected e.g. 3x32")
        d, w = part.split("x", 1)
        combos.append((int(d), int(w)))
    if not combos:
        raise ValueError("No valid --top-combos were provided.")
    return combos


def build_model_multi_output(
    input_dim: int, depth: int, width: int, activation: str = "tanh"
) -> Model:
    """MLP with ``depth`` hidden layers of width ``width`` and a 2D linear output."""
    inp = Input(shape=(input_dim,), name="input")
    x = inp
    for i in range(depth):
        x = Dense(width, activation=activation, name=f"dense_{i + 1}")(x)
    out = Dense(2, name="out")(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="mse", metrics=["mse", "mae"])
    return model


def compute_metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    try:
        r2_value = _r2(true, pred)
    except Exception:
        r2_value = float("nan")
    return {
        "mse": _mse(true, pred),
        "rmse": _rmse(true, pred),
        "mae": _mae(true, pred),
        "r2": r2_value,
    }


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


def write_versions_json(path: Path) -> None:
    info = {
        "python": platform.python_version(),
        "tensorflow": getattr(tf, "__version__", "unknown"),
        "numpy": getattr(np, "__version__", "unknown"),
        "pandas": getattr(pd, "__version__", "unknown"),
        "sklearn": "unknown",
    }
    try:
        import sklearn  # noqa

        info["sklearn"] = getattr(sklearn, "__version__", "unknown")
    except Exception:
        pass
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


class OrigScaleMetricsCallback(Callback):
    """End-of-epoch RMSE/MAE in original units (after inverse-scaling).

    Slower than the default scaled metrics -- only enable when the original-unit
    learning curve is actually needed for diagnostics.
    """

    def __init__(self, X_train, Y_train, X_val, Y_val, scaler_Y, batch_size=128, verbose=0):
        super().__init__()
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_val = X_val
        self.Y_val = Y_val
        self.scaler_Y = scaler_Y
        self.batch_size = batch_size
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        Y_pred_train_scaled = self.model.predict(
            self.X_train, batch_size=self.batch_size, verbose=0
        )
        Y_pred_val_scaled = self.model.predict(self.X_val, batch_size=self.batch_size, verbose=0)

        Y_pred_train = self.scaler_Y.inverse_transform(Y_pred_train_scaled)
        Y_pred_val = self.scaler_Y.inverse_transform(Y_pred_val_scaled)
        Y_true_train = self.scaler_Y.inverse_transform(self.Y_train)
        Y_true_val = self.scaler_Y.inverse_transform(self.Y_val)

        rmse_train = _rmse(Y_true_train, Y_pred_train)
        mae_train = _mae(Y_true_train, Y_pred_train)
        rmse_val = _rmse(Y_true_val, Y_pred_val)
        mae_val = _mae(Y_true_val, Y_pred_val)

        if logs is not None:
            logs["train_rmse_orig"] = rmse_train
            logs["train_mae_orig"] = mae_train
            logs["val_rmse_orig"] = rmse_val
            logs["val_mae_orig"] = mae_val

        if self.verbose:
            print(
                f"Epoch {epoch + 1}: train_rmse_orig={rmse_train:.6g}, val_rmse_orig={rmse_val:.6g}"
            )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Learning-curve / data reduction study for the admittance+phase multi-output model."
    )

    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Input CSV path (default: data/admittance_curves.csv)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Base output directory (default: outputs/learn_study/admittance)",
    )

    p.add_argument("--top-combos", type=str, default="3x32", help='e.g. "3x32" or "3x32,4x64"')
    p.add_argument(
        "--fractions", type=str, default="0.05,0.25,0.50,0.75,1.0", help="e.g. 0.05,0.25,..."
    )
    p.add_argument("--repeats", type=int, default=10)

    p.add_argument("--max-epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)

    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--val-size", type=float, default=0.25)

    p.add_argument("--activation", type=str, default="tanh")

    p.add_argument(
        "--bending-mode",
        type=str,
        default="all",
        help='Filter BendingMode, e.g. "2" or "all" (default: all)',
    )

    p.add_argument(
        "--orig-metrics-each-epoch",
        action="store_true",
        help="Compute original-scale RMSE/MAE at end of each epoch (slower).",
    )

    p.add_argument(
        "--print-paths",
        action="store_true",
        help="Print resolved data/out paths at startup.",
    )

    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config file. Flag values on the CLI win.",
    )
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config key. Repeatable.",
    )

    return p


def main() -> None:
    from me_sensor.common.config import resolve

    args = resolve(build_argparser())

    data_path = Path(args.data).resolve()
    out_base = Path(args.out).resolve()

    if args.print_paths:
        print("[INFO] CWD:", Path.cwd().resolve())
        print("[INFO] Using data:", data_path)
        print("[INFO] Using out :", out_base)

    SEED = int(args.seed)
    seed_keras(SEED)

    TOP_COMBOS = parse_top_combos(args.top_combos)
    REDUCTION_FRACS = parse_fractions(args.fractions)

    MAX_EPOCHS = int(args.max_epochs)
    PATIENCE = int(args.patience)
    BATCH_SIZE = int(args.batch_size)

    TEST_SIZE = float(args.test_size)
    VALIDATION_SPLIT = float(args.val_size)
    N_REPEATS = int(args.repeats)

    EPS = 1e-12

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_root = out_base / f"run_{timestamp}_seed{SEED}"
    split_dir = run_root / "split"
    reductions_dir = run_root / "reductions"

    run_root.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    reductions_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "seed": SEED,
        "data_path": str(data_path),
        "out_dir": str(run_root),
        "top_combos": TOP_COMBOS,
        "reduction_fracs": REDUCTION_FRACS,
        "repeats": N_REPEATS,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "test_size": TEST_SIZE,
        "val_size": VALIDATION_SPLIT,
        "activation": args.activation,
        "bending_mode": args.bending_mode,
        "orig_metrics_each_epoch": bool(args.orig_metrics_each_epoch),
    }
    (run_root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_versions_json(run_root / "versions.json")

    results_raw_csv = run_root / "results_raw.csv"

    print("Loading CSV and creating a deterministic fixed train/test split ...")
    if not data_path.exists():
        raise FileNotFoundError(f"CSV not found: {data_path}")

    required = ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "Ymeas", "Phase_rad", "BendingMode"]
    df = pd.read_csv(data_path, usecols=required).dropna().reset_index(drop=True)

    if str(args.bending_mode).lower() != "all":
        try:
            bm = int(args.bending_mode)
        except ValueError as err:
            raise ValueError('--bending-mode must be "all" or an integer (e.g., 2).') from err
        df = df[df["BendingMode"] == bm].reset_index(drop=True)
        print(f"Applied filter: BendingMode == {bm}  ->  n={len(df)}")

    feature_cols = ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "BendingMode"]
    X_full = df[feature_cols].copy()
    Y_full = df[["Ymeas", "Phase_rad"]].to_numpy()

    const_cols = [
        col for col in X_full.columns
        if X_full[col].nunique() <= 1 or np.isclose(X_full[col].var(), 0.0)
    ]
    if const_cols:
        print("Detected constant feature columns; dropping:", const_cols)
        X_full = X_full.drop(columns=const_cols)

    X = X_full.to_numpy(dtype=np.float32)
    Y = Y_full.astype(np.float32)

    indices = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=SEED, shuffle=True
    )

    X_train_full = X[train_idx]
    Y_train_full = Y[train_idx]
    X_test = X[test_idx]
    Y_test = Y[test_idx]

    np.save(split_dir / "train_idx.npy", train_idx)
    np.save(split_dir / "test_idx.npy", test_idx)
    (split_dir / "features_used.json").write_text(
        json.dumps({"features": list(X_full.columns)}, indent=2),
        encoding="utf-8",
    )

    print(f"Fixed split saved to: {split_dir}")
    print(f"Train size: {len(train_idx)} | Test size: {len(test_idx)}")

    all_results = []

    for frac in REDUCTION_FRACS:
        pct = int(round(frac * 100))

        reduction_dir = reductions_dir / f"reduction_{pct}pc"
        subsets_dir = reduction_dir / "subsets"
        runs_dir = reduction_dir / "runs"

        reduction_dir.mkdir(parents=True, exist_ok=True)
        subsets_dir.mkdir(parents=True, exist_ok=True)
        runs_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Starting reduction level: {pct}% ({reduction_dir}) ---")

        n_train_full = X_train_full.shape[0]
        n_subset = int(np.floor(frac * n_train_full))
        if n_subset < 2:
            print(f"Warning: subset size {n_subset} too small to train. Skipping {pct}%.")
            continue

        print(
            f"Subset size per repeat: {n_subset} | Repeats: {N_REPEATS} | val_size={VALIDATION_SPLIT}"
        )

        for repeat in range(N_REPEATS):
            print(f"\n>>> Repeat {repeat + 1}/{N_REPEATS} for reduction {pct}%")

            rng = np.random.RandomState(SEED + pct * 1000 + repeat)
            chosen_pos = rng.choice(np.arange(n_train_full), size=n_subset, replace=False)

            chosen_global_idx = train_idx[chosen_pos]
            np.save(
                subsets_dir / f"subset_train_idx_{pct}pc_repeat{repeat:02d}.npy", chosen_global_idx
            )

            X_subset = X_train_full[chosen_pos]
            Y_subset = Y_train_full[chosen_pos]

            results_this_repeat = []

            for run_i, (depth, width) in enumerate(TOP_COMBOS, start=1):
                print(
                    f"\n-> Training: reduction {pct}% | repeat={repeat} | depth={depth}, width={width}"
                )

                tf.keras.backend.clear_session()
                seed_keras(SEED + pct + repeat + run_i)

                run_name = f"depth{depth:02d}_width{width:03d}_repeat{repeat:02d}"
                run_dir = runs_dir / run_name
                run_dir.mkdir(parents=True, exist_ok=True)

                if X_subset.shape[0] < 2:
                    print("Subset too small for train/val split. Skipping.")
                    continue

                X_tr_raw, X_val_raw, Y_tr_raw, Y_val_raw = train_test_split(
                    X_subset,
                    Y_subset,
                    test_size=VALIDATION_SPLIT,
                    random_state=SEED + pct + repeat + run_i,
                    shuffle=True,
                )

                scaler_X = StandardScaler().fit(X_tr_raw)
                scaler_Y = StandardScaler().fit(Y_tr_raw)

                X_tr = scaler_X.transform(X_tr_raw)
                X_val = scaler_X.transform(X_val_raw)
                X_test_scaled_local = scaler_X.transform(X_test)

                Y_tr = scaler_Y.transform(Y_tr_raw)
                Y_val = scaler_Y.transform(Y_val_raw)
                Y_test_scaled_local = scaler_Y.transform(Y_test)

                model = build_model_multi_output(
                    input_dim=X_tr.shape[1],
                    depth=depth,
                    width=width,
                    activation=args.activation,
                )

                early_stop = EarlyStopping(
                    monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=1
                )
                rlr = ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=10, verbose=1, min_lr=1e-8
                )

                callbacks = [early_stop, rlr]
                if args.orig_metrics_each_epoch:
                    callbacks.append(
                        OrigScaleMetricsCallback(
                            X_tr, Y_tr, X_val, Y_val, scaler_Y, batch_size=BATCH_SIZE, verbose=0
                        )
                    )

                t0 = time.perf_counter()
                history = model.fit(
                    X_tr,
                    Y_tr,
                    validation_data=(X_val, Y_val),
                    epochs=MAX_EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=callbacks,
                    verbose=2,
                    shuffle=True,
                )
                run_time = time.perf_counter() - t0
                run_time_hms = str(timedelta(seconds=int(run_time)))

                best_val_loss = float(min(history.history.get("val_loss", [float("nan")])))

                full_test_eval_scaled = model.evaluate(
                    X_test_scaled_local, Y_test_scaled_local, verbose=0
                )

                Y_pred_scaled = model.predict(X_test_scaled_local, verbose=0)
                Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)

                adm_pred = Y_pred[:, 0]
                phase_pred = Y_pred[:, 1]
                adm_true = Y_test[:, 0]
                phase_true = Y_test[:, 1]

                metrics_adm = compute_metrics(adm_true, adm_pred)
                metrics_phase = compute_metrics(phase_true, phase_pred)

                abs_err_adm = np.abs(adm_pred - adm_true)
                median_abs_adm = float(np.median(abs_err_adm))
                p90_abs_adm = float(np.percentile(abs_err_adm, 90.0))
                p100_abs_adm = float(np.percentile(abs_err_adm, 100.0))

                abs_rel_pct_adm = 100.0 * np.abs(
                    (adm_pred - adm_true) / np.maximum(np.abs(adm_true), EPS)
                )
                median_abs_rel_pct_adm = float(np.median(abs_rel_pct_adm))
                p90_abs_rel_pct_adm = float(np.percentile(abs_rel_pct_adm, 90.0))
                p100_abs_rel_pct_adm = float(np.percentile(abs_rel_pct_adm, 100.0))

                abs_err_phase = np.abs(phase_pred - phase_true)
                median_abs_phase = float(np.median(abs_err_phase))
                p90_abs_phase = float(np.percentile(abs_err_phase, 90.0))
                p100_abs_phase = float(np.percentile(abs_err_phase, 100.0))

                abs_rel_pct_phase = 100.0 * np.abs(
                    (phase_pred - phase_true) / np.maximum(np.abs(phase_true), EPS)
                )
                median_abs_rel_pct_phase = float(np.median(abs_rel_pct_phase))
                p90_abs_rel_pct_phase = float(np.percentile(abs_rel_pct_phase, 90.0))
                p100_abs_rel_pct_phase = float(np.percentile(abs_rel_pct_phase, 100.0))
                rms_true_adm = float(np.sqrt(np.mean(np.square(adm_true))))
                rms_true_phase = float(np.sqrt(np.mean(np.square(phase_true))))
                nrmse_pct_adm = float(100.0 * metrics_adm["rmse"] / max(rms_true_adm, EPS))
                nrmse_pct_phase = float(100.0 * metrics_phase["rmse"] / max(rms_true_phase, EPS))

                model_path = run_dir / f"model_{run_name}_reduction{pct}pc.keras"
                history_path = run_dir / f"history_{run_name}_reduction{pct}pc.json"
                metrics_path = run_dir / f"metrics_{run_name}_reduction{pct}pc.json"
                scaler_X_path = run_dir / "scaler_X.pkl"
                scaler_Y_path = run_dir / "scaler_Y.pkl"

                try:
                    model.save(model_path)
                    model_path_saved = str(model_path)
                except Exception as exc:
                    print("Warning: model.save failed:", exc)
                    model_path_saved = None

                joblib.dump(scaler_X, scaler_X_path)
                joblib.dump(scaler_Y, scaler_Y_path)

                hist_dict = history.history.copy()
                hist_dict["_meta"] = {
                    "depth": depth,
                    "width": width,
                    "reduction_pct": pct,
                    "subset_size": int(n_subset),
                    "best_val_loss": best_val_loss,
                    "epochs_trained": int(len(history.history.get("loss", []))),
                    "run_time_s": float(run_time),
                    "run_time_hms": run_time_hms,
                    "repeat": int(repeat),
                }
                with open(history_path, "w", encoding="utf-8") as f:
                    json.dump(make_json_serializable(hist_dict), f, indent=2)

                metrics_all = {
                    "admittance": {
                        **metrics_adm,
                        "nrmse_pct": nrmse_pct_adm,
                        "median_abs_error": median_abs_adm,
                        "p90_abs_error": p90_abs_adm,
                        "p100_abs_error": p100_abs_adm,
                        "median_abs_rel_pct": median_abs_rel_pct_adm,
                        "p90_abs_rel_pct": p90_abs_rel_pct_adm,
                        "p100_abs_rel_pct": p100_abs_rel_pct_adm,
                    },
                    "phase": {
                        **metrics_phase,
                        "nrmse_pct": nrmse_pct_phase,
                        "median_abs_error": median_abs_phase,
                        "p90_abs_error": p90_abs_phase,
                        "p100_abs_error": p100_abs_phase,
                        "median_abs_rel_pct": median_abs_rel_pct_phase,
                        "p90_abs_rel_pct": p90_abs_rel_pct_phase,
                        "p100_abs_rel_pct": p100_abs_rel_pct_phase,
                    },
                    "_meta": hist_dict["_meta"],
                    "test_loss_mse_scaled": float(full_test_eval_scaled[0])
                    if len(full_test_eval_scaled) > 0
                    else None,
                    "test_rmse_scaled": float(np.sqrt(full_test_eval_scaled[0]))
                    if len(full_test_eval_scaled) > 0
                    else None,
                }
                with open(metrics_path, "w", encoding="utf-8") as f:
                    json.dump(make_json_serializable(metrics_all), f, indent=2)

                # Plots are produced by me_sensor.admittance.learning_curve_analyzer.

                trainable_params = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
                row = {
                    "train_fraction": float(frac),
                    "train_fraction_percent": float(pct),
                    "reduction_pct": int(pct),
                    "repeat": int(repeat),
                    "depth": int(depth),
                    "width": int(width),
                    "model_path": model_path_saved,
                    "history_path": str(history_path),
                    "metrics_path": str(metrics_path),
                    "best_val_loss": float(best_val_loss),
                    "epochs_trained": int(hist_dict["_meta"]["epochs_trained"]),
                    "run_time_s": float(run_time),
                    "run_time_hms": run_time_hms,
                    "subset_size": int(n_subset),
                    "n_train_points": int(X_tr_raw.shape[0]),
                    "test_loss_mse_scaled": float(full_test_eval_scaled[0])
                    if len(full_test_eval_scaled) > 0
                    else None,
                    "test_rmse_scaled": float(np.sqrt(full_test_eval_scaled[0]))
                    if len(full_test_eval_scaled) > 0
                    else None,
                    "rms_true_adm": rms_true_adm,
                    "rms_true_phase": rms_true_phase,
                    "r2_test": metrics_adm["r2"],
                    "nrmse_pct": nrmse_pct_adm,
                    "r2_test_adm": metrics_adm["r2"],
                    "nrmse_pct_adm": nrmse_pct_adm,
                    "r2_test_phase": metrics_phase["r2"],
                    "nrmse_pct_phase": nrmse_pct_phase,
                    "test_rmse_adm": metrics_adm["rmse"],
                    "test_mae_adm": metrics_adm["mae"],
                    "test_r2_adm": metrics_adm["r2"],
                    "test_median_abs_adm": median_abs_adm,
                    "test_p90_abs_adm": p90_abs_adm,
                    "test_p100_abs_adm": p100_abs_adm,
                    "test_median_abs_rel_pct_adm": median_abs_rel_pct_adm,
                    "test_p90_abs_rel_pct_adm": p90_abs_rel_pct_adm,
                    "test_p100_abs_rel_pct_adm": p100_abs_rel_pct_adm,
                    "test_rmse_phase": metrics_phase["rmse"],
                    "test_mae_phase": metrics_phase["mae"],
                    "test_r2_phase": metrics_phase["r2"],
                    "test_median_abs_phase": median_abs_phase,
                    "test_p90_abs_phase": p90_abs_phase,
                    "test_p100_abs_phase": p100_abs_phase,
                    "test_median_abs_rel_pct_phase": median_abs_rel_pct_phase,
                    "test_p90_abs_rel_pct_phase": p90_abs_rel_pct_phase,
                    "test_p100_abs_rel_pct_phase": p100_abs_rel_pct_phase,
                    "trainable_params": trainable_params,
                    "run_dir": str(run_dir),
                }

                results_this_repeat.append(row)
                all_results.append(row)

                pd.DataFrame(results_this_repeat).to_csv(
                    reduction_dir / f"summary_reduction_{pct}pc_repeats.csv",
                    index=False,
                )

                print(
                    f"-> Finished {run_name} | reduction={pct}% | best_val_loss={best_val_loss:.6g} "
                    f"| epochs={row['epochs_trained']} | time={run_time_hms}"
                )

            print(f"\n--- Completed repeat {repeat} for reduction {pct}% ---")

    if all_results:
        pd.DataFrame(all_results).to_csv(results_raw_csv, index=False)
        print("\nAll runs completed. Global summary saved to:", results_raw_csv)
    else:
        print("No results were produced (all_results is empty).")


if __name__ == "__main__":
    main()
