"""Training pipeline for the NSD MLP surrogate (PyTorch)."""

import argparse
import copy
import csv
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from me_sensor.common.parsing import (
    parse_csv_list,
    parse_int_list,
)
from me_sensor.common.parsing import (
    parse_operating_points as _parse_operating_points,
)
from me_sensor.common.repro import save_repro_bundle as _save_repro_bundle
from me_sensor.common.repro import seed_torch
from me_sensor.common.run_io import make_run_dir, write_json
from me_sensor.noise.dataset import (
    Dataset,
    build_forced_test_mask_from_operating_points,
    exclude_variants_from_dataset,
    load_dataset,
)
from me_sensor.noise.model import MLP
from me_sensor.noise.splitting import make_splits
from me_sensor.noise.splitting import split_counts_two as split_counts_two

DEFAULT_NRMSE_PERCENTILE_BANDS: list[tuple[str, float, float]] = [
    ("best 0-10%", 0.0, 10.0),
    ("mid 30-50%", 30.0, 50.0),
    ("worst 90-100%", 90.0, 100.0),
]
DEFAULT_REQUIRED_TEST_OPERATING_POINTS: list[tuple[float, float]] = [
    (0.075, 0.005),
    (0.075, 0.075),
    (0.075, 0.25),
    (0.075, 0.35),
    (0.1, 0.4),
    (0.125, 0.1),
    (0.175, 0.01),
    (0.175, 0.05),
    (0.175, 0.2),
]
DEFAULT_REQUIRED_TEST_OPERATING_POINTS_TEXT = ",".join(
    f"{bias:.12g}:{voltage:.12g}" for bias, voltage in DEFAULT_REQUIRED_TEST_OPERATING_POINTS
)
DEFAULT_REQUIRED_TEST_FREQ_HZ = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an ANN/MLP on fit_1overf_curves.csv to predict fitted noise from "
            "(variant, voltage_v, freq_hz)."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/fit_1overf_curves.csv"),
        help="Input CSV with the fitted 1/f curves. The shipped product "
        "lives at data/fit_1overf_curves.csv and is tracked in the "
        "repository; pass --input-csv to override.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/noise"),
        help="Directory for model outputs and metrics. Each run "
        "creates a timestamped subdirectory inside this root.",
    )
    parser.add_argument("--delimiter", type=str, default=";", help="CSV delimiter.")
    parser.add_argument(
        "--target-column",
        type=str,
        default="fit_selected_v_per_sqrt_hz",
        help="Target column to predict.",
    )

    parser.add_argument(
        "--split-mode",
        type=str,
        choices=["group", "row"],
        default="row",
        help="Split by groups (variant,voltage_idx) or by individual rows.",
    )
    parser.add_argument(
        "--group-cols",
        type=str,
        default="variant,voltage_idx",
        help="Comma-separated columns used for grouped split if --split-mode=group.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio.")
    parser.add_argument(
        "--exclude-variants",
        nargs="*",
        default=None,
        help=("Variants to remove entirely before splitting, e.g. --exclude-variants exp_data_015"),
    )
    parser.add_argument(
        "--test-only-variants",
        nargs="*",
        default=None,
        help=(
            "Variants that must appear only in test (never in train/val), "
            "e.g. --test-only-variants exp_data_015"
        ),
    )
    parser.add_argument(
        "--required-test-operating-points",
        type=str,
        default=DEFAULT_REQUIRED_TEST_OPERATING_POINTS_TEXT,
        help=(
            "Comma-separated bias_mT:voltage_V pairs forced into test (absolute bias matching), "
            "e.g. 0.075:0.005,0.175:0.2. Use empty string to disable."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    parser.add_argument(
        "--hidden-layers", type=str, default="256,256,256", help="MLP hidden sizes."
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=5000, help="Maximum training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--lr-reduce-factor",
        type=float,
        default=0.5,
        help="Factor for ReduceLROnPlateau (new_lr = lr * factor).",
    )
    parser.add_argument(
        "--lr-reduce-patience",
        type=int,
        default=10,
        help="Epochs without val improvement before reducing LR.",
    )
    parser.add_argument(
        "--lr-reduce-min-lr",
        type=float,
        default=1e-6,
        help="Minimum learning rate for scheduler.",
    )
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience.")
    parser.add_argument(
        "--min-delta", type=float, default=1e-6, help="Early stopping min improvement."
    )
    parser.add_argument("--log-every", type=int, default=10, help="Print every N epochs.")

    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Training device.",
    )
    parser.add_argument(
        "--nrmse-examples-per-band",
        type=int,
        default=12,
        help="Number of examples exported per nRMSE percentile band.",
    )
    parser.add_argument(
        "--nrmse-percentile-bands",
        type=str,
        default="best:0:10,mid:30:50,worst:90:100",
        help='Bands like "best:0:10,mid:30:50,worst:90:100".',
    )

    parser.add_argument(
        "--log-target",
        dest="log_target",
        action="store_true",
        help="Train on log10(target).",
    )
    parser.add_argument(
        "--no-log-target",
        dest="log_target",
        action="store_false",
        help="Train on linear target.",
    )
    parser.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Enable deterministic behavior for reproducible runs.",
    )
    parser.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable deterministic behavior.",
    )
    parser.add_argument(
        "--save-repro-bundle",
        dest="save_repro_bundle",
        action="store_true",
        help="Save extra files to reproduce this run on another device.",
    )
    parser.add_argument(
        "--no-save-repro-bundle",
        dest="save_repro_bundle",
        action="store_false",
        help="Skip saving reproducibility bundle files.",
    )
    parser.add_argument(
        "--copy-input-csv-into-repro",
        dest="copy_input_csv_into_repro",
        action="store_true",
        help="Copy input CSV into reproducibility bundle.",
    )
    parser.add_argument(
        "--no-copy-input-csv-into-repro",
        dest="copy_input_csv_into_repro",
        action="store_false",
        help="Do not copy input CSV into reproducibility bundle.",
    )
    parser.set_defaults(
        log_target=True,
        deterministic=True,
        save_repro_bundle=True,
        copy_input_csv_into_repro=True,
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


def parse_hidden_layers(text: str) -> list[int]:
    layers = parse_int_list(text)
    if not layers:
        raise ValueError("--hidden-layers must contain at least one integer.")
    if any(x <= 0 for x in layers):
        raise ValueError("Hidden sizes must be > 0.")
    return layers


def parse_group_cols(text: str) -> list[str]:
    cols = parse_csv_list(text)
    if not cols:
        raise ValueError("--group-cols must contain at least one column.")
    return cols


def parse_operating_points(text: str) -> list[tuple[float, float]]:
    try:
        return _parse_operating_points(text)
    except ValueError as exc:
        raise ValueError(
            str(exc).replace(
                "operating-point entries",
                "--required-test-operating-points",
            )
        ) from None


def parse_percentile_bands(text: str) -> list[tuple[str, float, float]]:
    if not text or not text.strip():
        return []
    out: list[tuple[str, float, float]] = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        seg = [x.strip() for x in part.split(":")]
        if len(seg) != 3:
            continue
        label, lo_s, hi_s = seg
        lo = float(lo_s)
        hi = float(hi_s)
        if hi < lo:
            lo, hi = hi, lo
        out.append((label, lo, hi))
    return out


def save_split_indices_csv(
    path: Path,
    ds: Dataset,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    delimiter: str,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(
            [
                "split",
                "index_in_split",
                "global_row_index",
                "variant",
                "bias_field_mT",
                "voltage_idx",
                "voltage_v",
                "freq_hz",
            ]
        )
        for split, idxs in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
            for k, i in enumerate(idxs.tolist()):
                j = int(i)
                w.writerow(
                    [
                        split,
                        int(k),
                        j,
                        ds.variant[j],
                        f"{ds.bias_field_mt[j]:.12g}",
                        ds.voltage_idx[j],
                        f"{ds.voltage_v[j]:.12g}",
                        f"{ds.freq_hz[j]:.12g}",
                    ]
                )


def save_repro_bundle(
    out_dir: Path,
    args: argparse.Namespace,
    ds: Dataset,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    device: torch.device,
    produced_files: Sequence[Path],
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    split_csv = out_dir / "split_indices.csv"
    save_split_indices_csv(
        path=split_csv,
        ds=ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        delimiter=args.delimiter,
    )
    np.save(out_dir / "idx_train.npy", idx_train.astype(np.int64))
    np.save(out_dir / "idx_val.npy", idx_val.astype(np.int64))
    np.save(out_dir / "idx_test.npy", idx_test.astype(np.int64))

    framework_versions = {
        "torch": torch.__version__,
        "cuda_version_torch": str(torch.version.cuda or ""),
    }
    info = _save_repro_bundle(
        out_dir=out_dir,
        input_csv=args.input_csv,
        args_namespace=args,
        seed=int(args.seed),
        deterministic=bool(args.deterministic),
        produced_files=[*produced_files, split_csv],
        copy_input_csv=bool(args.copy_input_csv_into_repro),
        framework_versions=framework_versions,
        device=str(device),
        split_files={
            "csv": split_csv.name,
            "idx_train_npy": "idx_train.npy",
            "idx_val_npy": "idx_val.npy",
            "idx_test_npy": "idx_test.npy",
        },
        script_path=Path(__file__).resolve(),
    )
    info["split_csv"] = str(split_csv)
    return info


def build_features(
    ds: Dataset,
    idx_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_num_raw = np.column_stack([ds.bias_field_mt, ds.voltage_v, ds.freq_hz.copy()])

    mean = x_num_raw[idx_train].mean(axis=0)
    std = x_num_raw[idx_train].std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)

    x = ((x_num_raw - mean) / std).astype(np.float32)
    return x, mean, std


def build_targets(
    y_linear: np.ndarray, idx_train: np.ndarray, log_target: bool
) -> tuple[np.ndarray, float, float]:
    if log_target:
        if np.any(y_linear <= 0.0):
            raise ValueError("Target contains non-positive values; cannot apply log10 transform.")
        y = np.log10(y_linear)
    else:
        y = y_linear.copy()

    y_mean = float(y[idx_train].mean())
    y_std = float(y[idx_train].std())
    if y_std < 1e-12:
        y_std = 1.0
    y_norm = ((y - y_mean) / y_std).astype(np.float32)
    return y_norm, y_mean, y_std


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device=cuda requested but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_mse(
    model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int
) -> float:
    model.eval()
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    se_sum = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            se_sum += float(torch.sum((pred - yb) ** 2).item())
            n += int(yb.numel())
    return se_sum / max(n, 1)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    in_dim: int,
    hidden_layers: Sequence[int],
    batch_size: int,
    epochs: int,
    lr: float,
    lr_reduce_factor: float,
    lr_reduce_patience: int,
    lr_reduce_min_lr: float,
    patience: int,
    min_delta: float,
    log_every: int,
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, dict[str, list[float]], int]:
    model = MLP(in_dim=in_dim, hidden=hidden_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=lr_reduce_factor,
        patience=lr_reduce_patience,
        min_lr=lr_reduce_min_lr,
    )
    loss_fn = nn.MSELoss()

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_gen = torch.Generator()
    train_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=train_gen)

    history = {"epoch": [], "train_mse": [], "val_mse": [], "lr": []}
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        se_sum = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

            se_sum += float(torch.sum((pred - yb) ** 2).item())
            n += int(yb.numel())

        train_mse = se_sum / max(n, 1)
        val_mse = evaluate_mse(model, x_val, y_val, device=device, batch_size=batch_size)

        history["epoch"].append(float(epoch))
        history["train_mse"].append(float(train_mse))
        history["val_mse"].append(float(val_mse))
        history["lr"].append(float(opt.param_groups[0]["lr"]))

        scheduler.step(val_mse)

        if val_mse < best_val - min_delta:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if log_every > 0 and (epoch == 1 or epoch % log_every == 0):
            print(
                f"Epoch {epoch:4d} | train_mse={train_mse:.6e} | "
                f"val_mse={val_mse:.6e} | lr={opt.param_groups[0]['lr']:.3e} | "
                f"best_epoch={best_epoch:4d}"
            )

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (patience={patience}).")
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict_linear(
    model: nn.Module,
    x: np.ndarray,
    y_mean: float,
    y_std: float,
    log_target: bool,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = model(xb).detach().cpu().numpy()
            preds.append(out)
    y_norm_pred = np.concatenate(preds, axis=0)
    y_pred = y_norm_pred * y_std + y_mean
    if log_target:
        y_pred = np.power(10.0, y_pred)
    return y_pred.astype(np.float64)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    err = y_pred - y_true
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")

    eps = 1e-30
    y_pred_pos = np.clip(y_pred, eps, None)
    y_true_pos = np.clip(y_true, eps, None)
    res_log10 = np.log10(y_true_pos) - np.log10(y_pred_pos)
    y_true_log10 = np.log10(y_true_pos)
    y_pred_log10 = np.log10(y_pred_pos)
    sst_log10 = float(np.sum((y_true_log10 - np.mean(y_true_log10)) ** 2))
    sse_log10 = float(np.sum((y_true_log10 - y_pred_log10) ** 2))
    r2_log10 = float(1.0 - sse_log10 / sst_log10) if sst_log10 > 0 else float("nan")

    rel_signed = (y_pred - y_true) / np.maximum(np.abs(y_true), eps)
    abs_rel_pct = np.abs(rel_signed) * 100.0
    rms_true = float(np.sqrt(np.mean(y_true**2)))
    nrmse_ratio = float(rmse / max(rms_true, eps))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "nrmse_ratio": nrmse_ratio,
        "nrmse_percent": 100.0 * nrmse_ratio,
        "median_abs_rel_percent": float(np.median(abs_rel_pct)),
        "p90_abs_rel_percent": float(np.percentile(abs_rel_pct, 90.0)),
        "p100_abs_rel_percent": float(np.percentile(abs_rel_pct, 100.0)),
        "rmse_log10": float(np.sqrt(np.mean(res_log10**2))),
        "mae_log10": float(np.mean(np.abs(res_log10))),
        "bias_log10": float(np.mean(res_log10)),
        "r2_log10": r2_log10,
    }


def worst_test_sample_stats(
    ds: Dataset,
    idx_test: np.ndarray,
    y_pred_test: np.ndarray,
) -> dict[str, float | int | str | list[int]]:
    if len(idx_test) == 0:
        return {}

    y_true = ds.target_linear[idx_test]
    eps = 1e-30
    rel_signed = (y_pred_test - y_true) / np.maximum(np.abs(y_true), eps)
    abs_rel_pct = np.abs(rel_signed) * 100.0
    p100 = float(np.percentile(abs_rel_pct, 100.0))
    idx_all = np.flatnonzero(np.isclose(abs_rel_pct, p100)).tolist()
    idx_local = int(idx_all[0]) if idx_all else int(np.argmax(abs_rel_pct))
    idx_global = int(idx_test[idx_local])

    return {
        "worst_sample_index_in_test": idx_local,
        "worst_sample_index_global": idx_global,
        "indices_with_p100_in_test": [int(i) for i in idx_all],
        "worst_sample_variant": str(ds.variant[idx_global]),
        "worst_sample_voltage_idx": str(ds.voltage_idx[idx_global]),
        "worst_sample_voltage_v": float(ds.voltage_v[idx_global]),
        "worst_sample_freq_hz": float(ds.freq_hz[idx_global]),
        "worst_sample_y_true": float(y_true[idx_local]),
        "worst_sample_y_pred": float(y_pred_test[idx_local]),
        "worst_sample_rel_signed_percent": float(rel_signed[idx_local] * 100.0),
        "worst_sample_abs_rel_percent": float(abs_rel_pct[idx_local]),
    }


def save_history_csv(path: Path, history: dict[str, list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=",")
        w.writerow(["epoch", "train_mse", "val_mse", "lr"])
        for e, tr, va, lr in zip(
            history["epoch"], history["train_mse"], history["val_mse"], history["lr"]
        ):
            w.writerow([f"{e:.0f}", f"{tr:.12g}", f"{va:.12g}", f"{lr:.12g}"])


def save_predictions_csv(
    path: Path,
    ds: Dataset,
    split_labels: np.ndarray,
    y_pred_linear: np.ndarray,
    delimiter: str,
) -> None:
    eps = 1e-30
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(
            [
                "split",
                "variant",
                "bias_field_mT",
                "voltage_idx",
                "voltage_v",
                "freq_hz",
                "y_true_v_per_sqrt_hz",
                "y_pred_v_per_sqrt_hz",
                "abs_error",
                "residual_log10",
            ]
        )
        for i in range(len(split_labels)):
            y_t = ds.target_linear[i]
            y_p = y_pred_linear[i]
            res_log10 = math.log10(max(y_t, eps)) - math.log10(max(y_p, eps))
            w.writerow(
                [
                    split_labels[i],
                    ds.variant[i],
                    f"{ds.bias_field_mt[i]:.12g}",
                    ds.voltage_idx[i],
                    f"{ds.voltage_v[i]:.12g}",
                    f"{ds.freq_hz[i]:.12g}",
                    f"{y_t:.12g}",
                    f"{y_p:.12g}",
                    f"{abs(y_p - y_t):.12g}",
                    f"{res_log10:.12g}",
                ]
            )


def save_test_rows_at_5hz_csv(
    path: Path,
    ds: Dataset,
    idx_test: np.ndarray,
    y_pred_all: np.ndarray,
    delimiter: str,
) -> int:
    eps = 1e-30
    selected = [
        int(i)
        for i in idx_test.tolist()
        if np.isclose(float(ds.freq_hz[i]), 5.0, rtol=1e-9, atol=1e-12)
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(
            [
                "global_row_index",
                "variant",
                "bias_field_mT",
                "voltage_idx",
                "voltage_v",
                "freq_hz",
                "y_true_v_per_sqrt_hz",
                "y_pred_v_per_sqrt_hz",
                "abs_error",
                "residual_log10",
            ]
        )
        for i in selected:
            y_t = ds.target_linear[i]
            y_p = y_pred_all[i]
            res_log10 = math.log10(max(y_t, eps)) - math.log10(max(y_p, eps))
            w.writerow(
                [
                    i,
                    ds.variant[i],
                    f"{ds.bias_field_mt[i]:.12g}",
                    ds.voltage_idx[i],
                    f"{ds.voltage_v[i]:.12g}",
                    f"{ds.freq_hz[i]:.12g}",
                    f"{y_t:.12g}",
                    f"{y_p:.12g}",
                    f"{abs(y_p - y_t):.12g}",
                    f"{res_log10:.12g}",
                ]
            )
    return len(selected)


def compute_curve_level_nrmse_table(
    ds: Dataset,
    idx_split: np.ndarray,
    y_pred_all: np.ndarray,
) -> list[dict[str, float | int | str]]:
    combo_to_idx: dict[tuple[str, str], list[int]] = {}
    for i in idx_split.tolist():
        key = (str(ds.variant[i]), str(ds.voltage_idx[i]))
        combo_to_idx.setdefault(key, []).append(i)

    eps = 1e-30
    rows: list[dict[str, float | int | str]] = []
    for variant, voltage_idx in sorted(combo_to_idx.keys()):
        idxs = combo_to_idx[(variant, voltage_idx)]
        y_true = ds.target_linear[idxs]
        y_pred = y_pred_all[idxs]
        err = y_pred - y_true

        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        rms_true = float(np.sqrt(np.mean(y_true**2)))
        nrmse_ratio = float(rmse / max(rms_true, eps))
        nrmse_percent = float(100.0 * nrmse_ratio)
        abs_rel_pct = np.abs(err) / np.maximum(np.abs(y_true), eps) * 100.0
        rows.append(
            {
                "curve_id": f"{variant}|{voltage_idx}",
                "variant": variant,
                "voltage_idx": voltage_idx,
                "voltage_v_mean": float(np.mean(ds.voltage_v[idxs])),
                "n_points": int(len(idxs)),
                "rmse": rmse,
                "mae": mae,
                "nrmse_ratio": nrmse_ratio,
                "nrmse_percent": nrmse_percent,
                "median_abs_rel_percent": float(np.median(abs_rel_pct)),
                "p90_abs_rel_percent": float(np.percentile(abs_rel_pct, 90.0)),
                "p100_abs_rel_percent": float(np.percentile(abs_rel_pct, 100.0)),
            }
        )

    rows.sort(key=lambda r: float(r["nrmse_percent"]))
    n_curves = len(rows)
    for rank, row in enumerate(rows):
        row["nrmse_percentile"] = 100.0 if n_curves <= 1 else float(100.0 * rank / (n_curves - 1))
    return rows


def save_curve_level_nrmse_csv(
    path: Path,
    rows: Sequence[dict[str, float | int | str]],
    delimiter: str,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(
            [
                "curve_id",
                "variant",
                "voltage_idx",
                "voltage_v_mean",
                "n_points",
                "rmse",
                "mae",
                "nrmse_ratio",
                "nrmse_percent",
                "nrmse_percentile",
                "median_abs_rel_percent",
                "p90_abs_rel_percent",
                "p100_abs_rel_percent",
            ]
        )
        for row in rows:
            w.writerow(
                [
                    row["curve_id"],
                    row["variant"],
                    row["voltage_idx"],
                    f"{float(row['voltage_v_mean']):.12g}",
                    int(row["n_points"]),
                    f"{float(row['rmse']):.12g}",
                    f"{float(row['mae']):.12g}",
                    f"{float(row['nrmse_ratio']):.12g}",
                    f"{float(row['nrmse_percent']):.12g}",
                    f"{float(row['nrmse_percentile']):.12g}",
                    f"{float(row['median_abs_rel_percent']):.12g}",
                    f"{float(row['p90_abs_rel_percent']):.12g}",
                    f"{float(row['p100_abs_rel_percent']):.12g}",
                ]
            )


def save_nrmse_examples_by_band(
    curve_rows: Sequence[dict[str, float | int | str]],
    bands: Sequence[tuple[str, float, float]],
    n_examples_per_band: int,
    out_dir: Path,
    delimiter: str,
) -> None:
    if not curve_rows:
        return

    for label, p_lo, p_hi in bands:
        lo = min(float(p_lo), float(p_hi))
        hi = max(float(p_lo), float(p_hi))
        sel = [row for row in curve_rows if lo <= float(row["nrmse_percentile"]) <= hi]
        if not sel:
            print(f"[nRMSE] No rows for band '{label}' ({lo:.1f}-{hi:.1f}).")
            continue

        k = min(max(1, int(n_examples_per_band)), len(sel))
        idxs = np.linspace(0, len(sel) - 1, k).round().astype(int).tolist()
        examples = [sel[i] for i in idxs]

        print(f"\n[nRMSE] Examples for band '{label}' ({lo:.1f}-{hi:.1f}), n={len(examples)}")
        for row in examples:
            print(
                "  "
                f"{row['curve_id']}: nRMSE={float(row['nrmse_percent']):.4g} %, "
                f"pct={float(row['nrmse_percentile']):.2f}, "
                f"median|rel|={float(row['median_abs_rel_percent']):.4g} %"
            )

        name = f"examples__{label.replace(' ', '_').replace('%', 'pct').replace('/', '_')}.csv"
        save_curve_level_nrmse_csv(
            path=out_dir / name,
            rows=examples,
            delimiter=delimiter,
        )


def _save_csv_artifacts(
    *,
    out_dir: Path,
    ds: Dataset,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    history: dict,
    y_pred_all: np.ndarray,
    curve_nrmse_test: list,
    nrmse_bands: list[tuple[str, float, float]],
    nrmse_examples_per_band: int,
    delimiter: str,
) -> int:
    split_labels = np.full(len(ds.variant), "", dtype=object)
    split_labels[idx_train] = "train"
    split_labels[idx_val] = "val"
    split_labels[idx_test] = "test"

    save_history_csv(out_dir / "training_history.csv", history)
    save_predictions_csv(
        path=out_dir / "predictions_all.csv",
        ds=ds,
        split_labels=split_labels,
        y_pred_linear=y_pred_all,
        delimiter=delimiter,
    )
    n_test_rows_at_5hz = save_test_rows_at_5hz_csv(
        path=out_dir / "test_rows_freq_5hz.csv",
        ds=ds,
        idx_test=idx_test,
        y_pred_all=y_pred_all,
        delimiter=delimiter,
    )

    save_curve_level_nrmse_csv(
        path=out_dir / "curve_level_errors__nrmse_and_pct.csv",
        rows=curve_nrmse_test,
        delimiter=delimiter,
    )
    save_curve_level_nrmse_csv(
        path=out_dir / "nrmse_with_percentiles__sorted.csv",
        rows=curve_nrmse_test,
        delimiter=delimiter,
    )
    save_nrmse_examples_by_band(
        curve_rows=curve_nrmse_test,
        bands=nrmse_bands,
        n_examples_per_band=nrmse_examples_per_band,
        out_dir=out_dir,
        delimiter=delimiter,
    )
    return n_test_rows_at_5hz


def _save_repro_bundle_if_enabled(
    *,
    args: argparse.Namespace,
    ds: Dataset,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    if not args.save_repro_bundle:
        return {"enabled": False}
    produced_files = [
        args.output_dir / "mlp_model.pt",
        args.output_dir / "training_history.csv",
        args.output_dir / "predictions_all.csv",
        args.output_dir / "test_rows_freq_5hz.csv",
        args.output_dir / "curve_level_errors__nrmse_and_pct.csv",
        args.output_dir / "nrmse_with_percentiles__sorted.csv",
    ]
    return save_repro_bundle(
        out_dir=args.output_dir,
        args=args,
        ds=ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        device=device,
        produced_files=produced_files,
    )


def _assemble_run_info(
    *,
    args: argparse.Namespace,
    output_root: Path,
    run_dir: Path,
    group_cols: list[str],
    missing_excluded: list[str],
    required_test_ops: list[tuple[float, float]],
    n_forced_rows_ops: int,
    ds: Dataset,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    hidden_layers: list[int],
    best_epoch: int,
    device: torch.device,
    curve_nrmse_test: list,
    nrmse_bands: list[tuple[str, float, float]],
    n_test_rows_at_5hz: int,
    repro_info: dict,
    metrics: dict,
    test_worst: dict,
) -> dict:
    return {
        "input_csv": str(args.input_csv),
        "output_root": str(output_root),
        "run_dir": str(run_dir),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "target_column": args.target_column,
        "split_mode": args.split_mode,
        "group_cols": group_cols,
        "exclude_variants": args.exclude_variants,
        "exclude_variants_not_found": missing_excluded,
        "test_only_variants": args.test_only_variants,
        "required_test_operating_points_abs_bias_mt_voltage_v": [
            f"{b:.12g}:{v:.12g}" for b, v in required_test_ops
        ],
        "required_test_frequency_hz": float(DEFAULT_REQUIRED_TEST_FREQ_HZ),
        "rows_forced_to_test_by_operating_points": n_forced_rows_ops,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "rows": {
            "total": int(len(ds.variant)),
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
        },
        "model": {
            "hidden_layers": hidden_layers,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "lr_reduce_factor": args.lr_reduce_factor,
            "lr_reduce_patience": args.lr_reduce_patience,
            "lr_reduce_min_lr": args.lr_reduce_min_lr,
            "patience": args.patience,
            "best_epoch": int(best_epoch),
            "device": str(device),
            "log_target": args.log_target,
        },
        "nrmse_overview": {
            "n_curves_test": int(len(curve_nrmse_test)),
            "n_examples_per_band": int(args.nrmse_examples_per_band),
            "curve_plot_percentiles": [5.0, 40.0, 95.0],
            "percentile_bands": [
                {"label": str(lbl), "lo": float(lo), "hi": float(hi)} for lbl, lo, hi in nrmse_bands
            ],
        },
        "test_rows_freq_5hz": {
            "csv": "test_rows_freq_5hz.csv",
            "n_rows": int(n_test_rows_at_5hz),
        },
        "repro_bundle": repro_info,
        "metrics": metrics,
        "test_worst_sample": test_worst,
        "feature_schema": {
            "categorical": [],
            "numeric": ["bias_field_mT", "voltage_v", "freq_hz"],
            "variant_parsing": "bias_field_mT parsed from 'variant' pattern exp_data_<digits> as negative decimal (e.g. exp_data_0075 -> -0.075).",
            "target": args.target_column,
        },
    }


def _print_test_summary(
    *,
    args: argparse.Namespace,
    metrics: dict,
    test_worst: dict,
    n_test_rows_at_5hz: int,
) -> None:
    print("Saved:", args.output_dir / "mlp_model.pt")
    print("Saved:", args.output_dir / "training_history.csv")
    print("Saved:", args.output_dir / "predictions_all.csv")
    print("Saved:", args.output_dir / "test_rows_freq_5hz.csv", f"(rows={n_test_rows_at_5hz})")
    print("Saved:", args.output_dir / "metrics_and_config.json")
    if args.save_repro_bundle:
        print("Saved:", args.output_dir / "repro_manifest.json")
    print("Saved:", args.output_dir / "curve_level_errors__nrmse_and_pct.csv")
    print("Saved:", args.output_dir / "nrmse_with_percentiles__sorted.csv")

    print("Test metrics:")
    print(f"  MAE (lin):  {metrics['test']['mae']:.6e}")
    print(f"  RMSE (lin): {metrics['test']['rmse']:.6e}")
    print(f"  R2 (lin):   {metrics['test']['r2']:.6g}")
    print(
        "  NRMSE:      "
        f"{metrics['test']['nrmse_ratio']:.6g} "
        f"({metrics['test']['nrmse_percent']:.2f} %)"
    )
    print(
        "  |rel| [%]:  "
        f"median={metrics['test']['median_abs_rel_percent']:.3g}, "
        f"P90={metrics['test']['p90_abs_rel_percent']:.3g}, "
        f"P100={metrics['test']['p100_abs_rel_percent']:.3g}"
    )
    print(
        "  log10:      "
        f"MAE={metrics['test']['mae_log10']:.6g}, "
        f"RMSE={metrics['test']['rmse_log10']:.6g}, "
        f"R2={metrics['test']['r2_log10']:.6g}, "
        f"Bias={metrics['test']['bias_log10']:.6g}"
    )
    if test_worst:
        print(
            "  Worst sample:",
            (
                f"test_idx={test_worst['worst_sample_index_in_test']}, "
                f"variant={test_worst['worst_sample_variant']}, "
                f"voltage_idx={test_worst['worst_sample_voltage_idx']}, "
                f"voltage_v={test_worst['worst_sample_voltage_v']:.6g}, "
                f"freq_hz={test_worst['worst_sample_freq_hz']:.6g}, "
                f"y_true={test_worst['worst_sample_y_true']:.6e}, "
                f"y_pred={test_worst['worst_sample_y_pred']:.6e}, "
                f"signed_rel={test_worst['worst_sample_rel_signed_percent']:.3g} %, "
                f"abs_rel={test_worst['worst_sample_abs_rel_percent']:.3g} %"
            ),
        )


def main() -> None:
    args = parse_args()
    seed_torch(args.seed, deterministic=args.deterministic)
    hidden_layers = parse_hidden_layers(args.hidden_layers)
    group_cols = parse_group_cols(args.group_cols)
    required_test_ops = parse_operating_points(args.required_test_operating_points)
    nrmse_bands = parse_percentile_bands(args.nrmse_percentile_bands)
    if not nrmse_bands:
        nrmse_bands = DEFAULT_NRMSE_PERCENTILE_BANDS

    ds = load_dataset(
        csv_path=args.input_csv,
        delimiter=args.delimiter,
        target_col=args.target_column,
        group_cols=group_cols,
    )
    ds, missing_excluded = exclude_variants_from_dataset(ds, args.exclude_variants)

    exclude_set = set(str(v) for v in (args.exclude_variants or []))
    test_only_set = set(str(v) for v in (args.test_only_variants or []))
    overlap = sorted(exclude_set.intersection(test_only_set))
    if overlap:
        raise ValueError(f"--exclude-variants and --test-only-variants overlap: {overlap}")
    if required_test_ops and args.split_mode != "row":
        raise ValueError(
            "--required-test-operating-points currently enforce row-level test rows. "
            "Please use --split-mode row."
        )
    forced_test_mask_ops, missing_required_ops = build_forced_test_mask_from_operating_points(
        ds=ds,
        required_ops=required_test_ops,
        required_freq_hz=DEFAULT_REQUIRED_TEST_FREQ_HZ,
    )
    if missing_required_ops:
        missing_text = ", ".join(f"{b:.12g}:{v:.12g}" for b, v in missing_required_ops)
        raise ValueError(
            "Required test operating points were not found at "
            f"{DEFAULT_REQUIRED_TEST_FREQ_HZ:.12g} Hz in dataset "
            "(abs bias mT:voltage V): "
            f"{missing_text}"
        )
    n_forced_rows_ops = int(np.count_nonzero(forced_test_mask_ops))

    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    idx_train, idx_val, idx_test = make_splits(
        n_rows=len(ds.variant),
        variants=ds.variant.tolist(),
        group_keys=ds.group_keys,
        split_mode=args.split_mode,
        ratios=ratios,
        seed=args.seed,
        test_only_variants=args.test_only_variants,
        forced_test_mask_extra=forced_test_mask_ops,
    )

    x_all, x_mean, x_std = build_features(ds=ds, idx_train=idx_train)
    y_all_norm, y_mean, y_std = build_targets(
        y_linear=ds.target_linear,
        idx_train=idx_train,
        log_target=args.log_target,
    )

    x_train = x_all[idx_train]
    y_train = y_all_norm[idx_train]
    x_val = x_all[idx_val]
    y_val = y_all_norm[idx_val]
    y_test_linear = ds.target_linear[idx_test]

    device = choose_device(args.device)
    print("Device:", device)
    print("Rows (train/val/test):", f"{len(idx_train)}/{len(idx_val)}/{len(idx_test)}")
    print("Features:", x_all.shape[1], "(numeric: bias_field_mT, voltage_v, freq_hz)")
    print("Deterministic:", args.deterministic, f"(seed={args.seed})")
    if args.exclude_variants:
        print("Excluded variants:", ", ".join(args.exclude_variants))
    if missing_excluded:
        print("Exclude variants not found:", ", ".join(missing_excluded))
    if args.test_only_variants:
        print("Test-only variants:", ", ".join(args.test_only_variants))
    if required_test_ops:
        ops_text = ", ".join(f"{b:.12g}:{v:.12g}" for b, v in required_test_ops)
        print(
            "Required test operating points at "
            f"{DEFAULT_REQUIRED_TEST_FREQ_HZ:.12g} Hz (abs bias mT:voltage V):",
            ops_text,
        )
        print("Rows forced to test by operating points:", n_forced_rows_ops)

    model, history, best_epoch = train_model(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        in_dim=x_all.shape[1],
        hidden_layers=hidden_layers,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        lr_reduce_factor=args.lr_reduce_factor,
        lr_reduce_patience=args.lr_reduce_patience,
        lr_reduce_min_lr=args.lr_reduce_min_lr,
        patience=args.patience,
        min_delta=args.min_delta,
        log_every=args.log_every,
        device=device,
        seed=args.seed,
    )

    y_pred_all = predict_linear(
        model=model,
        x=x_all,
        y_mean=y_mean,
        y_std=y_std,
        log_target=args.log_target,
        device=device,
        batch_size=args.batch_size,
    )

    y_pred_train = y_pred_all[idx_train]
    y_pred_val = y_pred_all[idx_val]
    y_pred_test = y_pred_all[idx_test]

    metrics = {
        "train": regression_metrics(ds.target_linear[idx_train], y_pred_train),
        "val": regression_metrics(ds.target_linear[idx_val], y_pred_val),
        "test": regression_metrics(y_test_linear, y_pred_test),
    }
    test_worst = worst_test_sample_stats(ds=ds, idx_test=idx_test, y_pred_test=y_pred_test)
    curve_nrmse_test = compute_curve_level_nrmse_table(
        ds=ds, idx_split=idx_test, y_pred_all=y_pred_all
    )

    output_root = Path(args.output_dir)
    run_dir = make_run_dir(output_root / "checkpoints")
    args.output_dir = run_dir

    torch.save(
        {
            "state_dict": model.state_dict(),
            "variant_to_idx": {},
            "feature_columns": ["bias_field_mT", "voltage_v", "freq_hz"],
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "y_mean": y_mean,
            "y_std": y_std,
            "hidden_layers": hidden_layers,
            "log_target": args.log_target,
        },
        args.output_dir / "mlp_model.pt",
    )

    n_test_rows_at_5hz = _save_csv_artifacts(
        out_dir=args.output_dir,
        ds=ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        history=history,
        y_pred_all=y_pred_all,
        curve_nrmse_test=curve_nrmse_test,
        nrmse_bands=nrmse_bands,
        nrmse_examples_per_band=args.nrmse_examples_per_band,
        delimiter=args.delimiter,
    )

    repro_info = _save_repro_bundle_if_enabled(
        args=args,
        ds=ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        device=device,
    )

    run_info = _assemble_run_info(
        args=args,
        output_root=output_root,
        run_dir=run_dir,
        group_cols=group_cols,
        missing_excluded=missing_excluded,
        required_test_ops=required_test_ops,
        n_forced_rows_ops=n_forced_rows_ops,
        ds=ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        hidden_layers=hidden_layers,
        best_epoch=best_epoch,
        device=device,
        curve_nrmse_test=curve_nrmse_test,
        nrmse_bands=nrmse_bands,
        n_test_rows_at_5hz=n_test_rows_at_5hz,
        repro_info=repro_info,
        metrics=metrics,
        test_worst=test_worst,
    )

    write_json(args.output_dir / "metrics_and_config.json", run_info)

    _print_test_summary(
        args=args,
        metrics=metrics,
        test_worst=test_worst,
        n_test_rows_at_5hz=n_test_rows_at_5hz,
    )


if __name__ == "__main__":
    main()
