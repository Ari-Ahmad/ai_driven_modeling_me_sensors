"""LOD analysis across all measured operating points (models vs measurement).

For every (bias, voltage) operating point in ``exp_data.mat``, the
script computes the predicted LOD from the noise + signal surrogates
and compares it against the measured LOD.

A point-wise table (``__table.csv``) and a metrics JSON
(``__metrics.json``) are written. The metrics block includes both
conventional error metrics (MAE/RMSE/MAPE/R²) and σ-aware metrics
(mean |z|, % within 1/2 σ, reduced χ²-like).

This is the models-side analysis; :mod:`me_sensor.lod.analyze_from_test_predictions`
is the companion that starts from already-cached surrogate test
predictions instead of re-running the models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from me_sensor.lod import plot as lod_models
from me_sensor.lod.measurement import (
    default_mat_file,
    extract_measured_lod,
    extract_signal_noise_repeat_stats,
    load_exp_data,
    parse_bias_from_variant,
)


def _default_noise_ckpt() -> Path:
    return lod_models._default_noise_ckpt()


def _default_signal_runs_root() -> Path:
    return lod_models._default_old_signal_runs_root()


def _default_out_dir() -> Path:
    return Path("outputs/lod")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate LOD for all operating points using signal/noise models and compare "
            "against measured LOD with sigma-aware uncertainty."
        )
    )
    p.add_argument("--mat-file", type=Path, default=default_mat_file())
    p.add_argument("--noise-ckpt", type=Path, default=_default_noise_ckpt())
    p.add_argument(
        "--signal-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional PyTorch signal checkpoint override. If omitted, the latest Keras "
            "signal run under --signal-runs-root is auto-selected."
        ),
    )
    p.add_argument("--signal-runs-root", type=Path, default=_default_signal_runs_root())
    p.add_argument("--signal-run-name", type=str, default=None)
    p.add_argument("--f-noise-hz", type=float, default=5.0)
    p.add_argument("--b-ac-nt", type=float, default=500.0)
    p.add_argument("--eps", type=float, default=1e-15)
    p.add_argument(
        "--noise-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="neg_abs",
    )
    p.add_argument(
        "--signal-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="abs",
    )
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument("--out-prefix", type=str, default="lod_all_operating_points_models_vs_measured")
    return p.parse_args()


def _extract_measured_lod_with_err(
    exp_obj: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    voltage, lod_mean_t = extract_measured_lod(exp_obj)
    if "LOD_Error" in exp_obj:
        lod_err_t = np.ravel(np.asarray(exp_obj["LOD_Error"], dtype=float))
    else:
        lod = np.atleast_2d(np.asarray(exp_obj["LOD_5Hz"], dtype=float))
        lod_err_t = np.std(lod, axis=1, ddof=0)
    return voltage, lod_mean_t, lod_err_t


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    eps = np.finfo(float).tiny
    err = y_pred - y_true
    abs_err = np.abs(err)
    rel = err / np.maximum(np.abs(y_true), eps)
    abs_rel = np.abs(rel)

    y_true_mean = float(np.mean(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true_mean) ** 2))
    r2 = float("nan") if ss_tot <= eps else 1.0 - ss_res / ss_tot

    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias_mean_signed_error": float(np.mean(err)),
        "median_abs_error": float(np.median(abs_err)),
        "mape_percent": float(np.mean(abs_rel) * 100.0),
        "median_abs_rel_percent": float(np.median(abs_rel) * 100.0),
        "max_abs_rel_percent": float(np.max(abs_rel) * 100.0),
        "r2": r2,
    }


def _error_aware_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_total: np.ndarray,
) -> dict:
    eps = np.finfo(float).tiny
    delta = y_pred - y_true
    sig = np.maximum(np.asarray(sigma_total, dtype=float), eps)
    z = delta / sig

    w = 1.0 / np.maximum(sig**2, eps)
    wsum = float(np.sum(w))
    wmae = float(np.sum(w * np.abs(delta)) / max(wsum, eps))
    wrmse = float(np.sqrt(np.sum(w * delta**2) / max(wsum, eps)))

    return {
        "mean_abs_zscore": float(np.mean(np.abs(z))),
        "rms_zscore": float(np.sqrt(np.mean(z**2))),
        "within_1sigma_percent": float(np.mean(np.abs(z) <= 1.0) * 100.0),
        "within_2sigma_percent": float(np.mean(np.abs(z) <= 2.0) * 100.0),
        "reduced_chi2_like": float(np.mean(z**2)),
        "weighted_mae": wmae,
        "weighted_rmse": wrmse,
    }


def main() -> None:
    args = parse_args()
    if float(args.b_ac_nt) <= 0.0:
        raise ValueError("--b-ac-nt must be > 0.")
    if not Path(args.mat_file).exists():
        raise FileNotFoundError(f"MAT file not found: {args.mat_file}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = lod_models.choose_device(args.device)
    noise_reg = lod_models.load_regressor(Path(args.noise_ckpt), device=device)
    if args.signal_ckpt is not None:
        signal_reg = lod_models.load_regressor(Path(args.signal_ckpt), device=device)
        signal_source = f"torch:{Path(args.signal_ckpt).resolve()}"
    else:
        signal_reg, info = lod_models.load_old_signal_keras_regressor(
            runs_root=Path(args.signal_runs_root),
            run_name=args.signal_run_name,
        )
        signal_source = f"keras:{info['model_path']}"

    exp_data = load_exp_data(Path(args.mat_file))
    b_ac_t = float(args.b_ac_nt) * 1e-9
    eps = np.finfo(float).tiny
    rows: list[dict] = []
    op_id = 0

    for variant, obj in sorted(exp_data.items(), key=lambda kv: str(kv[0])):
        if not isinstance(obj, dict) or "Voltage" not in obj:
            continue
        required = {"Signal", "Signal_f", "Noise", "Noise_f"}
        if not required.issubset(obj.keys()):
            continue

        bias_mT = parse_bias_from_variant(str(variant))
        voltage, lod_meas_mean_t, lod_meas_std_file_t = _extract_measured_lod_with_err(obj)
        sig_meas_mean, sig_meas_std, noi_meas_mean, noi_meas_std, cov_sig_noi = (
            extract_signal_noise_repeat_stats(exp_obj=obj, freq_hz=float(args.f_noise_hz))
        )

        bvec = np.full_like(voltage, bias_mT, dtype=float)
        b_signal = lod_models._transform_bias(bvec, mode=str(args.signal_bias_mode))
        b_noise = lod_models._transform_bias(bvec, mode=str(args.noise_bias_mode))
        sig_pred = signal_reg.predict(
            bias_mT=b_signal,
            voltage_V=voltage,
            freq_hz=None,
            batch_size=int(args.batch_size),
        )
        noi_pred = noise_reg.predict(
            bias_mT=b_noise,
            voltage_V=voltage,
            freq_hz=np.full_like(voltage, float(args.f_noise_hz), dtype=float),
            batch_size=int(args.batch_size),
        )
        lod_pred_nT = lod_models.lod_from_signal_noise(
            signal_v=sig_pred,
            noise_v_per_sqrt_hz=noi_pred,
            b_ac_t=b_ac_t,
            eps=float(args.eps),
        )
        lod_pred_t = lod_pred_nT * 1e-9

        a_mu = np.maximum(np.abs(sig_meas_mean), eps)
        d_l_d_n = b_ac_t / a_mu
        d_l_d_a = -(noi_meas_mean * b_ac_t) / np.maximum(sig_meas_mean**2, eps)
        var_truth = (
            (d_l_d_n**2) * (noi_meas_std**2)
            + (d_l_d_a**2) * (sig_meas_std**2)
            + 2.0 * d_l_d_n * d_l_d_a * cov_sig_noi
        )
        sigma_truth_t = np.sqrt(np.maximum(var_truth, 0.0))

        sigma_a_proxy = np.abs(sig_pred - sig_meas_mean)
        sigma_n_proxy = np.abs(noi_pred - noi_meas_mean)
        sigma_pred_t = np.abs(lod_pred_t) * np.sqrt(
            (sigma_n_proxy / np.maximum(np.abs(noi_pred), eps)) ** 2
            + (sigma_a_proxy / np.maximum(np.abs(sig_pred), eps)) ** 2
        )
        sigma_total_t = np.sqrt(sigma_pred_t**2 + sigma_truth_t**2)
        z = (lod_pred_t - lod_meas_mean_t) / np.maximum(sigma_total_t, eps)

        for i in range(len(voltage)):
            op_id += 1
            rows.append(
                {
                    "operating_point_id": int(op_id),
                    "variant": str(variant),
                    "voltage_idx": int(i + 1),
                    "bias_field_mT": float(bias_mT),
                    "voltage_V": float(voltage[i]),
                    "signal_pred_V": float(sig_pred[i]),
                    "signal_measured_mean_V": float(sig_meas_mean[i]),
                    "signal_measured_std_V": float(sig_meas_std[i]),
                    "noise_pred_V_per_sqrtHz": float(noi_pred[i]),
                    "noise_measured_mean_V_per_sqrtHz": float(noi_meas_mean[i]),
                    "noise_measured_std_V_per_sqrtHz": float(noi_meas_std[i]),
                    "noise_signal_cov_from_mat": float(cov_sig_noi[i]),
                    "lod_pred_nT_per_sqrtHz": float(lod_pred_nT[i]),
                    "lod_measured_mean_nT_per_sqrtHz": float(lod_meas_mean_t[i] * 1e9),
                    "lod_measured_std_file_nT_per_sqrtHz": float(lod_meas_std_file_t[i] * 1e9),
                    "lod_truth_sigma_from_A_NSD_cov_nT_per_sqrtHz": float(sigma_truth_t[i] * 1e9),
                    "sigma_lod_pred_propagated_nT_per_sqrtHz": float(sigma_pred_t[i] * 1e9),
                    "sigma_lod_total_nT_per_sqrtHz": float(sigma_total_t[i] * 1e9),
                    "zscore_lod_pred_vs_measured": float(z[i]),
                    "lod_abs_error_nT_per_sqrtHz": float(
                        abs(lod_pred_t[i] - lod_meas_mean_t[i]) * 1e9
                    ),
                    "lod_signed_error_nT_per_sqrtHz": float(
                        (lod_pred_t[i] - lod_meas_mean_t[i]) * 1e9
                    ),
                    "lod_signed_rel_percent": float(
                        (lod_pred_t[i] - lod_meas_mean_t[i])
                        / max(abs(lod_meas_mean_t[i]), eps)
                        * 100.0
                    ),
                }
            )

    if not rows:
        raise ValueError("No operating points were extracted from MAT file.")

    df = pd.DataFrame(rows).sort_values(["voltage_V", "bias_field_mT"]).reset_index(drop=True)
    df["operating_point_id"] = np.arange(1, len(df) + 1, dtype=int)
    df["lod_abs_rel_percent"] = np.abs(df["lod_signed_rel_percent"].to_numpy(dtype=float))

    y_true_t = df["lod_measured_mean_nT_per_sqrtHz"].to_numpy(dtype=float) * 1e-9
    y_pred_t = df["lod_pred_nT_per_sqrtHz"].to_numpy(dtype=float) * 1e-9
    sigma_total_t = df["sigma_lod_total_nT_per_sqrtHz"].to_numpy(dtype=float) * 1e-9

    metrics_t = _metrics(y_true_t, y_pred_t)
    metrics_nt = dict(metrics_t)
    for k in ["mae", "rmse", "bias_mean_signed_error", "median_abs_error"]:
        metrics_nt[k] = float(metrics_nt[k] * 1e9)
    error_aware_t = _error_aware_metrics(
        y_true=y_true_t, y_pred=y_pred_t, sigma_total=sigma_total_t
    )
    error_aware_nt = dict(error_aware_t)
    for k in ["weighted_mae", "weighted_rmse"]:
        error_aware_nt[k] = float(error_aware_nt[k] * 1e9)

    out_base = out_dir / str(args.out_prefix)
    out_csv = out_base.with_name(f"{out_base.name}__table.csv")
    out_metrics = out_base.with_name(f"{out_base.name}__metrics.json")

    df.to_csv(out_csv, index=False)

    payload = {
        "inputs": {
            "mat_file": str(Path(args.mat_file).resolve()),
            "noise_ckpt": str(Path(args.noise_ckpt).resolve()),
            "signal_source": signal_source,
            "f_noise_hz": float(args.f_noise_hz),
            "b_ac_nT": float(args.b_ac_nt),
            "b_ac_T": float(b_ac_t),
            "noise_bias_mode": str(args.noise_bias_mode),
            "signal_bias_mode": str(args.signal_bias_mode),
        },
        "counts": {
            "n_operating_points": int(len(df)),
            "n_variants": int(df["variant"].nunique()),
        },
        "metrics_lod_T_per_sqrtHz": metrics_t,
        "metrics_lod_nT_per_sqrtHz": metrics_nt,
        "error_aware_metrics_lod_T_per_sqrtHz": error_aware_t,
        "error_aware_metrics_lod_nT_per_sqrtHz": error_aware_nt,
    }
    with out_metrics.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_metrics}")
    print(
        f"Operating points: {len(df)} | "
        f"LOD MAE [nT/sqrt(Hz)]: {metrics_nt['mae']:.6g} | "
        f"MAPE [%]: {metrics_nt['mape_percent']:.6g} | "
        f"within 1sigma [%]: {error_aware_nt['within_1sigma_percent']:.3g}"
    )


if __name__ == "__main__":
    main()
