"""Shared loaders and aggregators for noise-surrogate plot scripts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from me_sensor.common.parsing import parse_float_list as _parse_float_list

EPS = np.finfo(float).tiny

DEFAULT_OUTPUT_DIR = Path("outputs/noise")


def default_output_dir() -> Path:
    return DEFAULT_OUTPUT_DIR


def pick_run_dir(output_dir: Path) -> Path:
    ckpt_root = Path(output_dir) / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No checkpoints/ directory in: {output_dir}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint runs in: {ckpt_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def default_run_dir() -> Path:
    # Falling back to the output root keeps `--help` resolvable when no checkpoints exist yet;
    # downstream code raises the actual missing-run error at execution time.
    try:
        return pick_run_dir(DEFAULT_OUTPUT_DIR)
    except FileNotFoundError:
        return DEFAULT_OUTPUT_DIR


def resolve_figures_session(
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> Path:
    if figures_dir is not None:
        return Path(figures_dir).resolve()
    base = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return (base / "figures" / ts).resolve()


def default_output_root(run_dir: Path) -> Path:
    """Resolve a fresh figures session under the surrogate root inferred from `run_dir`."""
    rd = Path(run_dir).resolve()
    if rd.parent.name == "checkpoints":
        surrogate_root = rd.parent.parent
    else:
        surrogate_root = rd
    return resolve_figures_session(output_dir=surrogate_root)


def load_split_predictions(
    *,
    run_dir: Path,
    predictions_csv: Path | None,
    split: str,
    delimiter: str = ";",
) -> pd.DataFrame:
    pred_path = (
        Path(predictions_csv)
        if predictions_csv is not None
        else (Path(run_dir) / "predictions_all.csv")
    )
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {pred_path}")

    df = pd.read_csv(pred_path, sep=delimiter)
    required = {
        "split",
        "variant",
        "bias_field_mT",
        "voltage_idx",
        "voltage_v",
        "freq_hz",
        "y_true_v_per_sqrt_hz",
        "y_pred_v_per_sqrt_hz",
    }
    missing = sorted(list(required.difference(set(df.columns))))
    if missing:
        raise ValueError(f"Missing required columns in {pred_path}: {missing}")

    split_key = str(split).strip().lower()
    if split_key in {"all", "*", ""}:
        out = df.copy()
    else:
        out = df.loc[df["split"].astype(str) == str(split)].copy()
        if out.empty:
            raise ValueError(f"No rows found for split='{split}' in {pred_path}")
    out = out.sort_values(["variant", "voltage_idx", "freq_hz"]).reset_index(drop=True)
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)

    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(abs_err))
    rms_true = float(np.sqrt(np.mean(y_true**2))) if np.any(np.abs(y_true) > 0) else EPS
    nrmse_ratio = rmse / max(rms_true, EPS)

    y_mean = float(np.mean(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    r2 = float("nan") if ss_tot <= EPS else 1.0 - ss_res / ss_tot

    abs_rel_percent = 100.0 * abs_err / np.maximum(np.abs(y_true), EPS)

    y_true_log = np.log10(np.maximum(y_true, EPS))
    y_pred_log = np.log10(np.maximum(y_pred, EPS))
    y_log_mean = float(np.mean(y_true_log))
    ss_res_log = float(np.sum((y_true_log - y_pred_log) ** 2))
    ss_tot_log = float(np.sum((y_true_log - y_log_mean) ** 2))
    r2_log = float("nan") if ss_tot_log <= EPS else 1.0 - ss_res_log / ss_tot_log

    return {
        "n_points": float(len(y_true)),
        "mae_linear": mae,
        "rmse_linear": rmse,
        "r2_linear": r2,
        "nrmse_ratio": float(nrmse_ratio),
        "nrmse_percent": float(100.0 * nrmse_ratio),
        "median_abs_rel_percent": float(np.median(abs_rel_percent)),
        "p90_abs_rel_percent": float(np.percentile(abs_rel_percent, 90.0)),
        "max_abs_rel_percent": float(np.max(abs_rel_percent)),
        "r2_log10": r2_log,
    }


def compute_curve_level_table(df_split: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    grouped = df_split.groupby(["variant", "voltage_idx"], as_index=False, sort=True)
    for _, g in grouped:
        y_true = g["y_true_v_per_sqrt_hz"].to_numpy(dtype=float)
        y_pred = g["y_pred_v_per_sqrt_hz"].to_numpy(dtype=float)
        m = compute_metrics(y_true, y_pred)
        rows.append(
            {
                "curve_id": f"{g['variant'].iloc[0]}|{int(g['voltage_idx'].iloc[0])}",
                "variant": str(g["variant"].iloc[0]),
                "voltage_idx": int(g["voltage_idx"].iloc[0]),
                "bias_field_mT_mean": float(np.mean(g["bias_field_mT"].to_numpy(dtype=float))),
                "bias_field_mT_abs_mean": float(
                    np.mean(np.abs(g["bias_field_mT"].to_numpy(dtype=float)))
                ),
                "voltage_v_mean": float(np.mean(g["voltage_v"].to_numpy(dtype=float))),
                "n_points": int(len(g)),
                "rmse": float(m["rmse_linear"]),
                "mae": float(m["mae_linear"]),
                "nrmse_ratio": float(m["nrmse_ratio"]),
                "nrmse_percent": float(m["nrmse_percent"]),
                "median_abs_rel_percent": float(m["median_abs_rel_percent"]),
                "p90_abs_rel_percent": float(m["p90_abs_rel_percent"]),
                "p100_abs_rel_percent": float(m["max_abs_rel_percent"]),
                "Biasfield_mT": float(np.mean(g["bias_field_mT"].to_numpy(dtype=float))),
                "Voltage_V": float(np.mean(g["voltage_v"].to_numpy(dtype=float))),
                "N_points": int(len(g)),
                "RMSE": float(m["rmse_linear"]),
                "MAE": float(m["mae_linear"]),
                "NRMSE_ratio": float(m["nrmse_ratio"]),
                "NRMSE_pct": float(m["nrmse_percent"]),
                "MedianAbsRelPct": float(m["median_abs_rel_percent"]),
                "P90AbsRelPct": float(m["p90_abs_rel_percent"]),
                "P100AbsRelPct": float(m["max_abs_rel_percent"]),
            }
        )

    out = pd.DataFrame(rows).sort_values("nrmse_percent", ascending=True).reset_index(drop=True)
    if out.empty:
        out["nrmse_percentile"] = []
        return out
    if len(out) == 1:
        out["nrmse_percentile"] = 0.0
    else:
        out["nrmse_percentile"] = 100.0 * np.arange(len(out), dtype=float) / float(len(out) - 1)
    return out


def parse_percentile_bands(text: str) -> list[tuple[str, float, float]]:
    if not text or not text.strip():
        return []
    out: list[tuple[str, float, float]] = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        seg = [x.strip() for x in part.split(":")]
        if len(seg) != 3:
            continue
        label, lo, hi = seg[0], float(seg[1]), float(seg[2])
        if hi < lo:
            lo, hi = hi, lo
        out.append((label, lo, hi))
    return out


def parse_float_list(text: str) -> list[float]:
    return _parse_float_list(text)


def export_examples_by_band(
    curve_df: pd.DataFrame,
    bands: Sequence[tuple[str, float, float]],
    n_examples_per_band: int,
    out_dir: Path,
) -> list[Path]:
    out_paths: list[Path] = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, lo, hi in bands:
        sel = curve_df.loc[
            (curve_df["nrmse_percentile"].to_numpy(dtype=float) >= float(lo))
            & (curve_df["nrmse_percentile"].to_numpy(dtype=float) <= float(hi))
        ].copy()
        if sel.empty:
            continue
        k = min(max(1, int(n_examples_per_band)), len(sel))
        idxs = np.linspace(0, len(sel) - 1, k).round().astype(int).tolist()
        ex = sel.iloc[idxs].copy()
        name = f"examples__{label.replace(' ', '_').replace('%', 'pct').replace('/', '_')}.csv"
        path = out_dir / name
        ex.to_csv(path, index=False)
        out_paths.append(path)
    return out_paths


def make_output_dir(path: Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class TorchMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for h in hidden:
            h_i = int(h)
            layers.append(nn.Linear(prev, h_i))
            layers.append(nn.ReLU())
            prev = h_i
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def choose_torch_device(name: str = "auto") -> torch.device:
    key = str(name).lower()
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device=cuda, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_torch_noise_model_bundle(
    run_dir: Path,
    model_path: Path | None = None,
    device: str = "auto",
) -> dict:
    run_dir = Path(run_dir)
    pt_path = Path(model_path) if model_path is not None else (run_dir / "mlp_model.pt")
    if not pt_path.exists():
        raise FileNotFoundError(f"Torch model file not found: {pt_path}")

    dev = choose_torch_device(device)
    blob = torch.load(pt_path, map_location=dev)
    for key in ["state_dict", "x_mean", "x_std", "y_mean", "y_std", "hidden_layers", "log_target"]:
        if key not in blob:
            raise ValueError(f"Model bundle {pt_path} missing key '{key}'.")

    hidden_layers = [int(h) for h in blob["hidden_layers"]]
    in_dim = int(len(blob["x_mean"]))
    model = TorchMLP(in_dim=in_dim, hidden=hidden_layers).to(dev)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    x_mean = np.asarray(blob["x_mean"], dtype=np.float64)
    x_std = np.asarray(blob["x_std"], dtype=np.float64)
    x_std = np.where(np.abs(x_std) < 1e-12, 1.0, x_std)

    return {
        "model": model,
        "device": dev,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": float(blob["y_mean"]),
        "y_std": float(blob["y_std"]),
        "log_target": bool(blob["log_target"]),
        "model_path": str(pt_path),
    }


def predict_noise_with_torch_bundle(
    bundle: dict,
    bias_field_mT: np.ndarray,
    voltage_v: np.ndarray,
    freq_hz: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    b = np.asarray(bias_field_mT, dtype=np.float64).reshape(-1)
    v = np.asarray(voltage_v, dtype=np.float64).reshape(-1)
    f = np.asarray(freq_hz, dtype=np.float64).reshape(-1)
    if not (len(b) == len(v) == len(f)):
        raise ValueError("Input arrays bias/voltage/freq must have equal length.")

    x = np.column_stack([b, v, f]).astype(np.float64)
    x_norm = (x - bundle["x_mean"]) / bundle["x_std"]
    x_norm = x_norm.astype(np.float32)

    model: TorchMLP = bundle["model"]
    dev: torch.device = bundle["device"]

    out_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x_norm), int(max(1, batch_size))):
            xb = torch.from_numpy(x_norm[i : i + int(max(1, batch_size))]).to(dev)
            yn = model(xb).detach().cpu().numpy()
            out_chunks.append(yn)
    y_norm = np.concatenate(out_chunks, axis=0)
    y = y_norm * float(bundle["y_std"]) + float(bundle["y_mean"])
    if bool(bundle["log_target"]):
        y = np.power(10.0, y)
    return y.astype(np.float64)
