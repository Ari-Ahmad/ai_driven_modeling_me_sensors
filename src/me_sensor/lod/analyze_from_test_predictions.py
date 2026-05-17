"""LOD analysis from cached surrogate test predictions.

This analyzer pairs the shipped Signal and NSD test-prediction CSVs
written by :mod:`me_sensor.signal.train` and :mod:`me_sensor.noise.train`
with the measured LOD in ``data/experimental/exp_data.mat`` and
produces the per-operating-point Signal / NSD / LOD comparison table
plus two plots -- pointwise absolute percent deviation and LOD with
measured ±sigma vs prediction.

Complements :mod:`me_sensor.lod.analyze_all_operating_points` which
re-runs the surrogates directly -- this script uses cached test
predictions so the exact values behind the paper's train/test split
can be reproduced without re-running inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from me_sensor.common.mat_io import load_mat_dict
from me_sensor.common.plotting import save_figure_formats
from me_sensor.lod.measurement import default_mat_file

matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["xtick.direction"] = "in"
matplotlib.rcParams["ytick.direction"] = "in"


def _default_signal_csv() -> Path:
    root = Path("outputs/signal")
    if root.exists():
        cands = sorted(root.rglob("test_predictions.csv"), key=lambda p: p.stat().st_mtime)
        if cands:
            return cands[-1]
    return root / "test_predictions.csv"


def _default_noise_csv() -> Path:
    root = Path("outputs/noise")
    if root.exists():
        cands = sorted(root.rglob("test_rows_freq_5hz.csv"), key=lambda p: p.stat().st_mtime)
        if cands:
            return cands[-1]
    return root / "test_rows_freq_5hz.csv"


def _default_out_dir() -> Path:
    return Path("outputs/lod")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compute LOD comparison from signal/noise test CSVs at 5 Hz. "
            "LOD = NSD / (A/B_ac) = NSD * B_ac / A"
        )
    )
    p.add_argument("--signal-csv", type=Path, default=_default_signal_csv())
    p.add_argument("--noise-csv", type=Path, default=_default_noise_csv())
    p.add_argument("--mat-file", type=Path, default=default_mat_file())
    p.add_argument("--output-dir", type=Path, default=_default_out_dir())
    p.add_argument("--signal-delimiter", type=str, default=",")
    p.add_argument("--noise-delimiter", type=str, default=";")
    p.add_argument("--freq-hz", type=float, default=5.0)
    p.add_argument("--b-ac-nt", type=float, default=500.0)
    return p.parse_args()


def _resolve_signal_columns(df: pd.DataFrame) -> tuple[str, str]:
    true_candidates = ["True_Signal_V", "Signal_V_truth"]
    pred_candidates = ["Pred_Signal_V", "Signal_V_pred"]
    true_col = next((c for c in true_candidates if c in df.columns), None)
    pred_col = next((c for c in pred_candidates if c in df.columns), None)
    if true_col is None or pred_col is None:
        raise ValueError(
            f"Signal CSV missing required columns. Need one of {true_candidates} "
            f"and one of {pred_candidates}. Found: {list(df.columns)}"
        )
    return true_col, pred_col


def _build_mat_lod_lookup(mat_file: Path) -> dict[tuple[str, int], tuple[float, float]]:
    data = load_mat_dict(mat_file)
    exp = data.get("exp_data")
    if not isinstance(exp, dict):
        raise ValueError(f"MAT file {mat_file} does not contain dict-like 'exp_data'.")

    out: dict[tuple[str, int], tuple[float, float]] = {}
    for variant, obj in exp.items():
        if not isinstance(obj, dict):
            continue
        mean = None
        err = None
        if "meanLOD_5Hz" in obj:
            mean = np.ravel(np.asarray(obj["meanLOD_5Hz"], dtype=float))
        if "LOD_Error" in obj:
            err = np.ravel(np.asarray(obj["LOD_Error"], dtype=float))
        if mean is None:
            if "LOD_5Hz" not in obj:
                continue
            lod = np.atleast_2d(np.asarray(obj["LOD_5Hz"], dtype=float))
            mean = np.mean(lod, axis=1)
            err = np.std(lod, axis=1, ddof=0)
        elif err is None:
            if "LOD_5Hz" in obj:
                lod = np.atleast_2d(np.asarray(obj["LOD_5Hz"], dtype=float))
                err = np.std(lod, axis=1, ddof=0)
            else:
                err = np.full_like(mean, np.nan, dtype=float)

        n = min(len(mean), len(err))
        for i in range(n):
            out[(str(variant), i + 1)] = (float(mean[i]), float(err[i]))
    if not out:
        raise ValueError(f"No LOD lookup entries were constructed from {mat_file}.")
    return out


def _build_mat_signal_noise_lookup(
    mat_file: Path,
    freq_hz: float,
) -> dict[tuple[str, int], tuple[float, float, float, float, float, float, int]]:
    data = load_mat_dict(mat_file)
    exp = data.get("exp_data")
    if not isinstance(exp, dict):
        raise ValueError(f"MAT file {mat_file} does not contain dict-like 'exp_data'.")

    eps = np.finfo(float).tiny
    out: dict[tuple[str, int], tuple[float, float, float, float, float, float, int]] = {}
    for variant, obj in exp.items():
        if not isinstance(obj, dict):
            continue
        if not all(k in obj for k in ["Signal", "Signal_f", "Noise", "Noise_f"]):
            continue

        signal = np.asarray(obj["Signal"], dtype=float)
        signal_f = np.asarray(obj["Signal_f"], dtype=float)
        noise = np.asarray(obj["Noise"], dtype=float)
        noise_f = np.asarray(obj["Noise_f"], dtype=float)
        if signal.ndim != 3 or signal_f.ndim != 3 or noise.ndim != 3 or noise_f.ndim != 3:
            continue

        n_voltage = signal.shape[1]
        for vidx0 in range(n_voltage):
            sig_vals: list[float] = []
            noi_vals: list[float] = []
            for rid in range(signal.shape[2]):
                fvec = signal_f[:, vidx0, rid]
                i = int(np.argmin(np.abs(fvec - float(freq_hz))))
                sig_vals.append(float(signal[i, vidx0, rid]))
            for rid in range(noise.shape[2]):
                fvec = noise_f[:, vidx0, rid]
                i = int(np.argmin(np.abs(fvec - float(freq_hz))))
                noi_vals.append(float(noise[i, vidx0, rid]))

            sig_arr = np.asarray(sig_vals, dtype=float)
            noi_arr = np.asarray(noi_vals, dtype=float)
            sig_mean = float(np.mean(sig_arr))
            sig_std = float(np.std(sig_arr, ddof=0))
            noi_mean = float(np.mean(noi_arr))
            noi_std = float(np.std(noi_arr, ddof=0))
            n_common = int(min(len(sig_arr), len(noi_arr)))
            if n_common >= 2:
                s_common = sig_arr[:n_common]
                n_common_arr = noi_arr[:n_common]
                cov_sn = float(np.cov(s_common, n_common_arr, ddof=0)[0, 1])
                den = float(np.std(s_common, ddof=0) * np.std(n_common_arr, ddof=0))
                corr_sn = float(cov_sn / den) if den > eps else float("nan")
            elif n_common == 1:
                cov_sn = 0.0
                corr_sn = float("nan")
            else:
                cov_sn = float("nan")
                corr_sn = float("nan")
            out[(str(variant), vidx0 + 1)] = (
                sig_mean,
                sig_std,
                noi_mean,
                noi_std,
                cov_sn,
                corr_sn,
                n_common,
            )

    if not out:
        raise ValueError(
            f"No Signal/Noise entries were constructed from {mat_file} at freq_hz={freq_hz}."
        )
    return out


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


def _pct_deviation_signed(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    eps = np.finfo(float).tiny
    return (y_pred - y_true) / np.maximum(np.abs(y_true), eps) * 100.0


def _plot_pointwise_pct_deviation(point_table: pd.DataFrame, out_path: Path) -> None:
    df = point_table.copy().sort_values(["operating_point_id"]).reset_index(drop=True)
    ids = df["operating_point_id"].to_numpy(dtype=int)
    x = np.arange(len(df), dtype=float)
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.bar(x - w, df["signal_pct_dev_abs"].to_numpy(dtype=float), width=w, label="Signal |% dev|")
    ax.bar(x, df["noise_pct_dev_abs"].to_numpy(dtype=float), width=w, label="Noise |% dev|")
    ax.bar(x + w, df["lod_pct_dev_abs"].to_numpy(dtype=float), width=w, label="LOD |% dev|")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in ids])
    ax.set_xlabel("Operating point ID")
    ax.set_ylabel("Absolute deviation [%]")
    ax.set_title("Pointwise Absolute Percent Deviation at 5 Hz (by operating-point ID)")
    ax.grid(False)
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure_formats(fig, out_path.with_suffix(""), dpi=300)
    plt.close(fig)


def _plot_lod_with_truth_error_band(point_table: pd.DataFrame, out_path: Path) -> None:
    df = point_table.copy().sort_values(["operating_point_id"]).reset_index(drop=True)
    ids = df["operating_point_id"].to_numpy(dtype=int)
    x = ids.astype(float)
    y_true = df["lod_truth_mat_mean_nT_per_sqrtHz"].to_numpy(dtype=float)
    yerr = df["lod_truth_sigma_from_A_NSD_cov_nT_per_sqrtHz"].to_numpy(dtype=float)
    y_pred = df["lod_pred_nT_per_sqrtHz"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.errorbar(
        x,
        y_true,
        yerr=yerr,
        fmt="o",
        color="#ff7f0e",
        ecolor="#ff7f0e",
        capsize=3,
        elinewidth=1,
        markersize=4.8,
        zorder=3,
    )
    ax.scatter(x, y_pred, marker="s", s=36, color="#1f77b4", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in ids])
    ax.set_xlabel("Operating point ID")
    ax.set_ylabel("LOD [nT/sqrt(Hz)]")
    ax.set_title("LOD at 5 Hz: measured +/- sigma vs ANN prediction")
    yerr_nn = np.maximum(0.0, yerr)
    y_low = y_true - yerr_nn
    y_high = y_true + yerr_nn
    y_all_low = np.concatenate([y_low, y_pred])
    y_all_high = np.concatenate([y_high, y_pred])
    y_min = float(np.nanmin(y_all_low))
    y_max = float(np.nanmax(y_all_high))
    y_pad = max((y_max - y_min) * 0.12, 1e-6)
    ax.set_ylim(max(0.0, y_min - y_pad), y_max + y_pad)
    ax.grid(False)
    fig.tight_layout(pad=0.25)
    save_figure_formats(fig, out_path.with_suffix(""), dpi=300)
    plt.close(fig)


def _voltage_idx_to_int(x: object) -> int:
    return int(round(float(x)))


def main() -> None:
    args = parse_args()
    if args.b_ac_nt <= 0:
        raise ValueError("--b-ac-nt must be > 0.")
    if not Path(args.signal_csv).exists():
        raise FileNotFoundError(f"Signal CSV not found: {args.signal_csv}")
    if not Path(args.noise_csv).exists():
        raise FileNotFoundError(f"Noise CSV not found: {args.noise_csv}")
    if not Path(args.mat_file).exists():
        raise FileNotFoundError(f"MAT file not found: {args.mat_file}")

    sig = pd.read_csv(args.signal_csv, sep=args.signal_delimiter)
    noi = pd.read_csv(args.noise_csv, sep=args.noise_delimiter)
    sig.columns = [c.strip() for c in sig.columns]
    noi.columns = [c.strip() for c in noi.columns]

    true_a_col, pred_a_col = _resolve_signal_columns(sig)
    required_sig = {"Biasfield_mT", "Voltage_V", true_a_col, pred_a_col}
    required_noi = {
        "variant",
        "voltage_idx",
        "bias_field_mT",
        "voltage_v",
        "freq_hz",
        "y_true_v_per_sqrt_hz",
        "y_pred_v_per_sqrt_hz",
    }
    if not required_sig.issubset(sig.columns):
        raise ValueError(f"Signal CSV missing columns: {sorted(required_sig - set(sig.columns))}")
    if not required_noi.issubset(noi.columns):
        raise ValueError(f"Noise CSV missing columns: {sorted(required_noi - set(noi.columns))}")

    noi = noi[
        np.isclose(noi["freq_hz"].astype(float), float(args.freq_hz), rtol=1e-9, atol=1e-12)
    ].copy()
    if noi.empty:
        raise ValueError(f"No noise rows at freq_hz={args.freq_hz}.")

    sig["bias_abs_mT"] = sig["Biasfield_mT"].astype(float).abs()
    noi["bias_abs_mT"] = noi["bias_field_mT"].astype(float).abs()
    sig["voltage_v"] = sig["Voltage_V"].astype(float)
    noi["voltage_v"] = noi["voltage_v"].astype(float)
    sig["op_key"] = (
        sig["bias_abs_mT"].map(lambda x: f"{x:.12g}")
        + "|"
        + sig["voltage_v"].map(lambda x: f"{x:.12g}")
    )
    noi["op_key"] = (
        noi["bias_abs_mT"].map(lambda x: f"{x:.12g}")
        + "|"
        + noi["voltage_v"].map(lambda x: f"{x:.12g}")
    )

    if sig["op_key"].duplicated().any():
        raise ValueError(
            "Signal CSV has duplicate operating points; expected one row per operating point."
        )
    if noi["op_key"].duplicated().any():
        raise ValueError("Noise CSV has duplicate operating points at selected frequency.")

    merged = pd.merge(
        sig[["op_key", "bias_abs_mT", "voltage_v", true_a_col, pred_a_col]],
        noi[
            [
                "op_key",
                "variant",
                "voltage_idx",
                "y_true_v_per_sqrt_hz",
                "y_pred_v_per_sqrt_hz",
                "freq_hz",
            ]
        ],
        on="op_key",
        how="inner",
    )
    if merged.empty:
        raise ValueError("No shared operating points between signal and noise test CSVs.")

    lod_lookup = _build_mat_lod_lookup(Path(args.mat_file))
    sn_lookup = _build_mat_signal_noise_lookup(Path(args.mat_file), float(args.freq_hz))

    lod_true_mat_t_list: list[float] = []
    lod_true_mat_std_t_list: list[float] = []
    signal_mat_mean_list: list[float] = []
    signal_mat_std_list: list[float] = []
    nsd_mat_mean_list: list[float] = []
    nsd_mat_std_list: list[float] = []
    cov_signal_nsd_list: list[float] = []
    corr_signal_nsd_list: list[float] = []
    n_common_repeats_list: list[int] = []
    missing_keys: list[str] = []

    for row in merged.itertuples(index=False):
        variant = str(row.variant)
        vidx = _voltage_idx_to_int(row.voltage_idx)
        key = (variant, vidx)
        val = lod_lookup.get(key)
        if val is None:
            missing_keys.append(f"{variant}|{vidx}")
            lod_true_mat_t_list.append(np.nan)
            lod_true_mat_std_t_list.append(np.nan)
        else:
            lod_true_mat_t_list.append(float(val[0]))
            lod_true_mat_std_t_list.append(float(val[1]))
        sn = sn_lookup.get(key)
        if sn is None:
            missing_keys.append(f"{variant}|{vidx}")
            signal_mat_mean_list.append(np.nan)
            signal_mat_std_list.append(np.nan)
            nsd_mat_mean_list.append(np.nan)
            nsd_mat_std_list.append(np.nan)
            cov_signal_nsd_list.append(np.nan)
            corr_signal_nsd_list.append(np.nan)
            n_common_repeats_list.append(0)
        else:
            signal_mat_mean_list.append(float(sn[0]))
            signal_mat_std_list.append(float(sn[1]))
            nsd_mat_mean_list.append(float(sn[2]))
            nsd_mat_std_list.append(float(sn[3]))
            cov_signal_nsd_list.append(float(sn[4]))
            corr_signal_nsd_list.append(float(sn[5]))
            n_common_repeats_list.append(int(sn[6]))
    if missing_keys:
        raise ValueError(
            "Missing MAT LOD entries for keys: " + ", ".join(sorted(set(missing_keys)))
        )

    b_ac_t = float(args.b_ac_nt) * 1e-9
    eps = np.finfo(float).tiny
    a_true = merged[true_a_col].astype(float).to_numpy()
    a_pred = merged[pred_a_col].astype(float).to_numpy()
    nsd_true = merged["y_true_v_per_sqrt_hz"].astype(float).to_numpy()
    nsd_pred = merged["y_pred_v_per_sqrt_hz"].astype(float).to_numpy()
    lod_true_mat_t = np.asarray(lod_true_mat_t_list, dtype=float)
    lod_true_mat_std_t = np.asarray(lod_true_mat_std_t_list, dtype=float)
    signal_mat_mean = np.asarray(signal_mat_mean_list, dtype=float)
    signal_mat_std = np.asarray(signal_mat_std_list, dtype=float)
    nsd_mat_mean = np.asarray(nsd_mat_mean_list, dtype=float)
    nsd_mat_std = np.asarray(nsd_mat_std_list, dtype=float)
    cov_signal_nsd = np.asarray(cov_signal_nsd_list, dtype=float)
    corr_signal_nsd = np.asarray(corr_signal_nsd_list, dtype=float)

    sv_pred = a_pred / b_ac_t
    lod_pred_t = nsd_pred / np.maximum(sv_pred, eps)

    a_mu = np.maximum(np.abs(signal_mat_mean), eps)
    d_l_d_n = b_ac_t / a_mu
    d_l_d_a = -(nsd_mat_mean * b_ac_t) / np.maximum(signal_mat_mean**2, eps)
    var_lod_truth_prop = (
        (d_l_d_n**2) * (nsd_mat_std**2)
        + (d_l_d_a**2) * (signal_mat_std**2)
        + 2.0 * d_l_d_n * d_l_d_a * cov_signal_nsd
    )
    sigma_lod_truth_prop_t = np.sqrt(np.maximum(var_lod_truth_prop, 0.0))

    sigma_a_proxy = np.abs(a_pred - a_true)
    sigma_nsd_proxy = np.abs(nsd_pred - nsd_true)
    sigma_lod_pred_prop_t = np.abs(lod_pred_t) * np.sqrt(
        (sigma_nsd_proxy / np.maximum(np.abs(nsd_pred), eps)) ** 2
        + (sigma_a_proxy / np.maximum(np.abs(a_pred), eps)) ** 2
    )
    sigma_delta_total_t = np.sqrt(sigma_lod_pred_prop_t**2 + sigma_lod_truth_prop_t**2)
    z_lod = (lod_pred_t - lod_true_mat_t) / np.maximum(sigma_delta_total_t, eps)

    signal_pct_signed = _pct_deviation_signed(a_true, a_pred)
    noise_pct_signed = _pct_deviation_signed(nsd_true, nsd_pred)
    lod_pct_signed = _pct_deviation_signed(lod_true_mat_t, lod_pred_t)

    point_table = (
        pd.DataFrame(
            {
                "op_key": merged["op_key"].astype(str).to_numpy(),
                "variant": merged["variant"].astype(str).to_numpy(),
                "voltage_idx": merged["voltage_idx"].astype(int).to_numpy(),
                "bias_field_mT_abs": merged["bias_abs_mT"].astype(float).to_numpy(),
                "voltage_V": merged["voltage_v"].astype(float).to_numpy(),
                "signal_truth_V": a_true,
                "signal_pred_V": a_pred,
                "signal_truth_mat_mean_V": signal_mat_mean,
                "signal_truth_mat_std_V": signal_mat_std,
                "signal_pct_dev_signed": signal_pct_signed,
                "signal_pct_dev_abs": np.abs(signal_pct_signed),
                "noise_truth_V_per_sqrtHz": nsd_true,
                "noise_pred_V_per_sqrtHz": nsd_pred,
                "noise_truth_mat_mean_V_per_sqrtHz": nsd_mat_mean,
                "noise_truth_mat_std_V_per_sqrtHz": nsd_mat_std,
                "noise_signal_cov_from_mat": cov_signal_nsd,
                "noise_signal_corr_from_mat": corr_signal_nsd,
                "noise_pct_dev_signed": noise_pct_signed,
                "noise_pct_dev_abs": np.abs(noise_pct_signed),
                "lod_truth_mat_mean_nT_per_sqrtHz": lod_true_mat_t * 1e9,
                "lod_truth_mat_std_file_nT_per_sqrtHz": lod_true_mat_std_t * 1e9,
                "lod_truth_sigma_from_A_NSD_cov_nT_per_sqrtHz": sigma_lod_truth_prop_t * 1e9,
                "lod_pred_nT_per_sqrtHz": lod_pred_t * 1e9,
                "lod_pct_dev_signed": lod_pct_signed,
                "lod_pct_dev_abs": np.abs(lod_pct_signed),
                "sigma_lod_pred_propagated_nT_per_sqrtHz": sigma_lod_pred_prop_t * 1e9,
                "sigma_lod_total_vs_mat_nT_per_sqrtHz": sigma_delta_total_t * 1e9,
                "zscore_lod_pred_vs_mat": z_lod,
                "lod_pred_within_truth_1sigma": (
                    np.abs(lod_pred_t - lod_true_mat_t) <= sigma_lod_truth_prop_t
                ),
                "lod_pred_within_truth_2sigma": (
                    np.abs(lod_pred_t - lod_true_mat_t) <= 2.0 * sigma_lod_truth_prop_t
                ),
            }
        )
        .sort_values(["voltage_V", "bias_field_mT_abs"])
        .reset_index(drop=True)
    )
    point_table["operating_point_id"] = np.arange(1, len(point_table) + 1, dtype=int)

    lod_metrics_t = _metrics(lod_true_mat_t, lod_pred_t)
    lod_metrics_nt = dict(lod_metrics_t)
    for k in ["mae", "rmse", "bias_mean_signed_error", "median_abs_error"]:
        lod_metrics_nt[k] = float(lod_metrics_nt[k] * 1e9)
    error_aware_t = _error_aware_metrics(
        y_true=lod_true_mat_t, y_pred=lod_pred_t, sigma_total=sigma_delta_total_t
    )
    error_aware_nt = dict(error_aware_t)
    for k in ["weighted_mae", "weighted_rmse"]:
        error_aware_nt[k] = float(error_aware_nt[k] * 1e9)

    unc_summary = {
        "assumptions": (
            "sigma_A and sigma_NSD are estimated as pointwise |pred-truth|; "
            "for ground-truth LOD uncertainty, Signal/NSD repeat std and covariance "
            "from MAT are used; B_ac treated exact."
        ),
        "sigma_lod_pred_propagated_nT_mean": float(np.mean(sigma_lod_pred_prop_t) * 1e9),
        "sigma_lod_pred_propagated_nT_median": float(np.median(sigma_lod_pred_prop_t) * 1e9),
        "sigma_lod_truth_from_A_NSD_cov_nT_mean": float(np.mean(sigma_lod_truth_prop_t) * 1e9),
        "sigma_lod_truth_mat_file_nT_mean": float(np.mean(lod_true_mat_std_t) * 1e9),
        "mean_corr_signal_nsd_from_mat": float(np.nanmean(corr_signal_nsd)),
        "sigma_total_delta_nT_mean": float(np.mean(sigma_delta_total_t) * 1e9),
        "mean_abs_zscore": float(np.mean(np.abs(z_lod))),
        "within_1sigma_percent": float(np.mean(np.abs(z_lod) <= 1.0) * 100.0),
        "within_2sigma_percent": float(np.mean(np.abs(z_lod) <= 2.0) * 100.0),
        "lod_pred_inside_truth_1sigma_percent": float(
            np.mean(point_table["lod_pred_within_truth_1sigma"].to_numpy(dtype=bool)) * 100.0
        ),
        "lod_pred_inside_truth_2sigma_percent": float(
            np.mean(point_table["lod_pred_within_truth_2sigma"].to_numpy(dtype=bool)) * 100.0
        ),
    }

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    point_table_csv = out_dir / "pointwise_signal_noise_lod_table_5hz.csv"
    op_id_map_csv = out_dir / "operating_point_id_map_5hz.csv"
    metrics_json = out_dir / "lod_comparison_metrics_5hz.json"
    plot_pct = out_dir / "plot_pointwise_abs_percent_deviation_5hz.png"
    plot_lod_band = out_dir / "plot_lod_prediction_vs_truth_errorband_5hz.png"

    point_table.to_csv(point_table_csv, index=False)
    point_table[
        ["operating_point_id", "variant", "voltage_idx", "voltage_V", "bias_field_mT_abs", "op_key"]
    ].to_csv(op_id_map_csv, index=False)

    _plot_pointwise_pct_deviation(point_table=point_table, out_path=plot_pct)
    _plot_lod_with_truth_error_band(point_table=point_table, out_path=plot_lod_band)

    payload = {
        "inputs": {
            "signal_csv": str(Path(args.signal_csv).resolve()),
            "noise_csv": str(Path(args.noise_csv).resolve()),
            "mat_file": str(Path(args.mat_file).resolve()),
            "freq_hz": float(args.freq_hz),
            "b_ac_nT": float(args.b_ac_nt),
            "b_ac_T": b_ac_t,
        },
        "counts": {
            "signal_rows": int(len(sig)),
            "noise_rows_at_freq": int(len(noi)),
            "matched_rows": int(len(merged)),
            "mat_lookup_entries": int(len(lod_lookup)),
        },
        "metrics_lod_T_per_sqrtHz": lod_metrics_t,
        "metrics_lod_nT_per_sqrtHz": lod_metrics_nt,
        "error_aware_metrics_lod_T_per_sqrtHz": error_aware_t,
        "error_aware_metrics_lod_nT_per_sqrtHz": error_aware_nt,
        "uncertainty_propagation": unc_summary,
    }
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved: {point_table_csv}")
    print(f"Saved: {op_id_map_csv}")
    print(f"Saved: {metrics_json}")
    print(f"Saved: {plot_pct}")
    print(f"Saved: {plot_lod_band}")
    print(
        f"Matched rows: {len(merged)} | "
        f"LOD MAE [nT/sqrt(Hz)]: {lod_metrics_nt['mae']:.6g} | "
        f"MAPE [%]: {lod_metrics_nt['mape_percent']:.6g} | "
        f"within 1sigma [%]: {unc_summary['within_1sigma_percent']:.3g}"
    )


if __name__ == "__main__":
    main()
