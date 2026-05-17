"""Training pipeline for the admittance + phase ANN surrogate."""

import argparse
import logging
import time
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model

from me_sensor.common.metrics import mae, mse, r2, rmse

DEFAULT_SEED = 42

TOP_COMBOS = [
    (3, 32),
]

DEFAULT_MAX_EPOCHS = 2000
DEFAULT_PATIENCE = 20
DEFAULT_BATCH_SIZE = 128
DEFAULT_TEST_SIZE = 0.25
DEFAULT_VALIDATION_SPLIT = 0.25

DEFAULT_DATA_PATH = Path("data/admittance_curves.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/admittance")

SUMMARY_CSV_NAME = "results_summary.csv"

REQUIRED_COLUMNS = [
    "Biasfeld_mT",
    "u_ex_V",
    "Frequenz_Hz",
    "Ymeas",
    "Phase_rad",
    "BendingMode",
]

logger = logging.getLogger(__name__)


def build_model_single_output(
    input_dim: int, depth: int, width: int, activation: str = "tanh"
) -> tf.keras.Model:
    inp = Input(shape=(input_dim,), name="input")
    x = inp
    for i in range(depth):
        x = Dense(width, activation=activation, name=f"dense_{i + 1}")(x)
    out = Dense(2, name="out")(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="mse", metrics=["mse", "mae"])
    return model


def compute_metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "mse": mse(true, pred),
        "rmse": rmse(true, pred),
        "mae": mae(true, pred),
        "r2": r2(true, pred),
    }


from me_sensor.common.repro import seed_keras  # noqa: E402
from me_sensor.common.run_io import make_run_dir  # noqa: E402
from me_sensor.common.run_io import write_json as _write_json  # noqa: E402


class OrigScaleMetricsCallback(Callback):
    """Per-epoch RMSE/MAE on train+val in original (unscaled) units; logged into history."""

    def __init__(
        self,
        X_train,
        Y_train,
        X_val,
        Y_val,
        scaler_Y: StandardScaler,
        batch_size: int = 128,
        verbose: int = 0,
    ):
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

        rmse_train = rmse(Y_true_train, Y_pred_train)
        mae_train = mae(Y_true_train, Y_pred_train)
        rmse_val = rmse(Y_true_val, Y_pred_val)
        mae_val = mae(Y_true_val, Y_pred_val)

        if logs is not None:
            logs["train_rmse_orig"] = rmse_train
            logs["train_mae_orig"] = mae_train
            logs["val_rmse_orig"] = rmse_val
            logs["val_mae_orig"] = mae_val

        if self.verbose:
            logger.info(
                "Epoch %d: train_rmse_orig=%.6g, val_rmse_orig=%.6g",
                epoch + 1,
                rmse_train,
                rmse_val,
            )


def load_and_preprocess_data(
    csv_path: Path,
    output_dir: Path,
    test_size: float,
    seed: int,
):
    logger.info("Loading CSV from %s", csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "BendingMode" not in df.columns:
        logger.warning("Column 'BendingMode' not found in CSV. Creating it with default value 2.")
        df["BendingMode"] = 2

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    df = df[REQUIRED_COLUMNS].dropna().reset_index(drop=True)
    logger.info("Data shape after selecting required columns and dropna: %s", df.shape)

    feature_cols = ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "BendingMode"]
    X_full = df[feature_cols].copy()
    Y_full = df[["Ymeas", "Phase_rad"]].to_numpy()

    const_cols = [
        c for c in X_full.columns
        if X_full[c].nunique() <= 1 or np.isclose(X_full[c].var(), 0.0)
    ]
    if const_cols:
        logger.info("Constant feature columns detected and removed: %s", const_cols)
        X_full = X_full.drop(columns=const_cols)

    X = X_full.to_numpy()
    Y = Y_full

    indices = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, shuffle=True
    )

    X_train = X[train_idx]
    X_test = X[test_idx]
    Y_train = Y[train_idx]
    Y_test = Y[test_idx]

    scaler_X = StandardScaler().fit(X_train)
    scaler_Y = StandardScaler().fit(Y_train)

    sx = getattr(scaler_X, "scale_", None)
    sy = getattr(scaler_Y, "scale_", None)
    logger.info("scaler_X.scale_: %s", sx)
    logger.info("scaler_Y.scale_: %s", sy)
    if sx is not None and np.any(np.isclose(sx, 0.0)):
        logger.warning(
            "scaler_X has zero scale for some features; these should be removed beforehand."
        )
    if sy is not None and np.any(np.isclose(sy, 0.0)):
        logger.warning("scaler_Y has zero scale for some targets; check Y variability.")

    X_train_scaled = scaler_X.transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    Y_train_scaled = scaler_Y.transform(Y_train)
    Y_test_scaled = scaler_Y.transform(Y_test)

    # Scalers and test arrays live in output_dir; per-run artifacts are written by train_one_model.
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler_X, output_dir / "scaler_X.pkl")
    joblib.dump(scaler_Y, output_dir / "scaler_Y.pkl")
    np.save(output_dir / "X_test_multi_bm2.npy", X_test)
    np.save(output_dir / "Y_test_multi_bm2.npy", Y_test)
    np.save(output_dir / "test_idx_multi_bm2.npy", test_idx)
    np.save(output_dir / "X_test_scaled_multi_bm2.npy", X_test_scaled)
    np.save(output_dir / "Y_test_scaled_multi_bm2.npy", Y_test_scaled)
    logger.info("Saved scalers and test sets to %s", output_dir)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "Y_train": Y_train,
        "Y_test": Y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "Y_train_scaled": Y_train_scaled,
        "Y_test_scaled": Y_test_scaled,
        "scaler_X": scaler_X,
        "scaler_Y": scaler_Y,
        "test_idx": test_idx,
        "feature_names": list(X_full.columns),
        "removed_constant_features": const_cols,
    }


def train_one_model(
    run_index: int,
    depth: int,
    width: int,
    data: dict,
    output_dir: Path,
    max_epochs: int,
    patience: int,
    batch_size: int,
    val_split: float,
    base_seed: int,
    test_size: float,
):
    run_seed = base_seed + run_index

    logger.info(
        "--- Run %d: depth=%d, width=%d, seed=%d ---",
        run_index,
        depth,
        width,
        run_seed,
    )

    tf.keras.backend.clear_session()
    seed_keras(run_seed)

    input_dim = data["X_train_scaled"].shape[1]
    model = build_model_single_output(
        input_dim=input_dim,
        depth=depth,
        width=width,
        activation="tanh",
    )
    model.summary(print_fn=lambda s: logger.info(s))

    run_name = f"depth{depth:02d}_width{width:03d}"
    run_dir = output_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    X_tr_sub, X_val_sub, Y_tr_sub, Y_val_sub = train_test_split(
        data["X_train_scaled"],
        data["Y_train_scaled"],
        test_size=val_split,
        random_state=run_seed,
        shuffle=True,
    )

    early_stop = EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
    )
    rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, verbose=1, min_lr=1e-8)
    orig_metrics_cb = OrigScaleMetricsCallback(
        X_tr_sub,
        Y_tr_sub,
        X_val_sub,
        Y_val_sub,
        scaler_Y=data["scaler_Y"],
        batch_size=batch_size,
        verbose=0,
    )
    callbacks = [early_stop, rlr, orig_metrics_cb]

    t0 = time.perf_counter()
    history = model.fit(
        X_tr_sub,
        Y_tr_sub,
        validation_data=(X_val_sub, Y_val_sub),
        epochs=max_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
        shuffle=True,
    )
    run_time = time.perf_counter() - t0
    run_time_hms = str(timedelta(seconds=int(run_time)))

    best_val_loss = float(np.min(history.history.get("val_loss", [np.inf])))

    full_train_eval = model.evaluate(data["X_train_scaled"], data["Y_train_scaled"], verbose=0)
    full_val_eval = model.evaluate(X_val_sub, Y_val_sub, verbose=0)

    Y_pred_scaled = model.predict(data["X_test_scaled"], verbose=0)
    Y_pred = data["scaler_Y"].inverse_transform(Y_pred_scaled)
    adm_pred = Y_pred[:, 0]
    phase_pred = Y_pred[:, 1]
    adm_true = data["Y_test"][:, 0]
    phase_true = data["Y_test"][:, 1]

    metrics_adm = compute_metrics(adm_true, adm_pred)
    metrics_phase = compute_metrics(phase_true, phase_pred)

    model_path = run_dir / f"model_{run_name}.keras"
    history_path = run_dir / f"history_{run_name}.json"
    metrics_path = run_dir / f"metrics_{run_name}.json"
    config_path = run_dir / f"config_{run_name}.json"

    try:
        model.save(model_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("model.save failed: %s", exc)
        model_path = None

    config = {
        "depth": depth,
        "width": width,
        "activation": "tanh",
        "max_epochs": max_epochs,
        "patience": patience,
        "batch_size": batch_size,
        "test_size": test_size,
        "validation_split": val_split,
        "seed_base": base_seed,
        "seed_run": run_seed,
        "removed_constant_features": data.get("removed_constant_features", []),
        "feature_names": data.get("feature_names", []),
        "output_dir": str(config_path.parent),
    }
    _write_json(config_path, config, indent=2)

    hist_dict = history.history.copy()
    hist_dict["_meta"] = {
        "depth": depth,
        "width": width,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history.history.get("loss", [])),
        "run_time_s": run_time,
        "run_time_hms": run_time_hms,
        "full_train_eval_scaled": full_train_eval,
        "full_val_eval_scaled": full_val_eval,
    }
    _write_json(history_path, hist_dict, indent=2)

    # Also persist a flat CSV of the per-epoch metrics; this is what
    # ``me_sensor.admittance.plot_loss_curve`` consumes, mirroring the
    # signal-trainer convention.
    try:
        history_csv = run_dir / "history.csv"
        pd.DataFrame(
            {k: v for k, v in history.history.items() if isinstance(v, list)}
        ).to_csv(history_csv, index=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not write history.csv: %s", exc)

    metrics_all = {
        "admittance": metrics_adm,
        "phase": metrics_phase,
        "_meta": hist_dict["_meta"],
    }
    _write_json(metrics_path, metrics_all, indent=2)

    # Loss / RMSE curves are produced by
    # ``me_sensor.admittance.plot_loss_curve`` from history.csv above;
    # this trainer no longer emits plots.

    trainable_params = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
    row = {
        "depth": depth,
        "width": width,
        "model_path": str(model_path) if model_path is not None else None,
        "history_path": str(history_path),
        "metrics_path": str(metrics_path),
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history.history.get("loss", [])),
        "run_time_s": run_time,
        "run_time_hms": run_time_hms,
        "test_rmse_adm": metrics_adm["rmse"],
        "test_mae_adm": metrics_adm["mae"],
        "test_r2_adm": metrics_adm["r2"],
        "test_rmse_phase": metrics_phase["rmse"],
        "test_mae_phase": metrics_phase["mae"],
        "test_r2_phase": metrics_phase["r2"],
        "trainable_params": trainable_params,
    }

    logger.info(
        "Finished %s | best_val_loss=%.6g | epochs=%d | time=%s",
        run_name,
        best_val_loss,
        row["epochs_trained"],
        run_time_hms,
    )
    logger.info("Test metrics (admittance): %s", metrics_adm)
    logger.info("Test metrics (phase): %s", metrics_phase)

    return row


def parse_args():
    parser = argparse.ArgumentParser(description="Train admittance + phase ANN model.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to CSV file containing the training data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where models, scalers and results are stored.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base random seed for reproducibility.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=DEFAULT_MAX_EPOCHS,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help="Early stopping patience (in epochs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size used during training.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of data used as test set.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=DEFAULT_VALIDATION_SPLIT,
        help="Fraction of the training data reserved for validation.",
    )

    parser.add_argument(
        "--save-repro-bundle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write pip_freeze.txt + repro_manifest.json into the checkpoint dir.",
    )
    parser.add_argument(
        "--copy-input-csv-into-repro",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Copy the input CSV into the checkpoint dir for a self-contained bundle.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TensorFlow deterministic ops where supported.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config file. Flag values on the CLI win.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config key. Repeatable.",
    )

    from me_sensor.common.config import resolve

    return resolve(parser)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )

    args = parse_args()

    seed_keras(args.seed)

    output_dir = args.output_dir
    ckpt_root = make_run_dir(output_dir / "checkpoints")
    summary_csv_path = ckpt_root / SUMMARY_CSV_NAME

    logger.info("Starting training with settings: %s", vars(args))
    logger.info("Checkpoint root: %s", ckpt_root)

    data = load_and_preprocess_data(
        csv_path=args.data_path,
        output_dir=ckpt_root,
        test_size=args.test_size,
        seed=args.seed,
    )

    results = []
    for run_index, (depth, width) in enumerate(TOP_COMBOS, start=1):
        row = train_one_model(
            run_index=run_index,
            depth=depth,
            width=width,
            data=data,
            output_dir=ckpt_root,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            val_split=args.val_split,
            base_seed=args.seed,
            test_size=args.test_size,
        )
        results.append(row)

    if results:
        df_res = pd.DataFrame(results)
        df_res.to_csv(summary_csv_path, index=False)
        logger.info("Summary saved to %s", summary_csv_path)
    else:
        logger.warning("No runs executed, summary CSV not written.")

    if args.save_repro_bundle:
        from me_sensor.common.repro import save_repro_bundle as _save_repro_bundle

        produced = sorted(p for p in ckpt_root.rglob("*") if p.is_file())
        info = _save_repro_bundle(
            out_dir=ckpt_root,
            input_csv=Path(args.data_path),
            args_namespace=args,
            seed=int(args.seed),
            deterministic=bool(args.deterministic),
            produced_files=produced,
            copy_input_csv=bool(args.copy_input_csv_into_repro),
            framework_versions={"tensorflow": tf.__version__},
            device=("gpu" if tf.config.list_physical_devices("GPU") else "cpu"),
            script_path=Path(__file__).resolve(),
        )
        logger.info("Repro bundle written to %s", info["manifest"])


if __name__ == "__main__":
    main()
