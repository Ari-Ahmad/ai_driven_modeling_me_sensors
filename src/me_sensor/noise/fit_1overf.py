"""1/f fit with automatic model selection (1/f, 1/f + c, shifted 1/f + c)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats

apply_illustrator_style()

MODEL_CHOICES = [
    "one_over_f_shifted_plus_c",
    "one_over_f_plus_c",
    "one_over_f",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit multiple noise-floor models per (variant, voltage) and select "
            "the best one by AICc or BIC."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(
            "outputs/noise/artifact_removal/noise_spectra_cleaned_v2_multiline_removed.csv"
        ),
        help="Input CSV containing noise spectra.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/noise/fit_1overf"),
        help="Directory for all fit outputs.",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="CSV delimiter.",
    )
    parser.add_argument(
        "--fit-column",
        type=str,
        default="noise_despiked_v_per_sqrt_hz",
        help=(
            "Column to fit, e.g. noise_input_v_per_sqrt_hz, "
            "noise_despiked_v_per_sqrt_hz, noise_clean_v2_v_per_sqrt_hz."
        ),
    )
    parser.add_argument(
        "--selection-criterion",
        type=str,
        choices=["aicc", "bic"],
        default="aicc",
        help="Model-selection criterion.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODEL_CHOICES,
        choices=MODEL_CHOICES,
        help="Candidate models to evaluate.",
    )
    parser.add_argument(
        "--freq-min-hz",
        type=float,
        default=1.0,
        help="Lower frequency bound for fitting.",
    )
    parser.add_argument(
        "--freq-max-hz",
        type=float,
        default=50.0,
        help="Upper frequency bound for fitting.",
    )
    parser.add_argument(
        "--lf-fit-min-hz",
        type=float,
        default=2.0,
        help="Lower frequency for low/mid-band prefit of A and alpha (one_over_f_plus_c).",
    )
    parser.add_argument(
        "--lf-fit-max-hz",
        type=float,
        default=25.0,
        help="Upper frequency for low/mid-band prefit of A and alpha (one_over_f_plus_c).",
    )
    parser.add_argument(
        "--hf-c-min-hz",
        type=float,
        default=35.0,
        help="Lower frequency for high-band C estimate (one_over_f_plus_c).",
    )
    parser.add_argument(
        "--hf-c-max-hz",
        type=float,
        default=50.0,
        help="Upper frequency for high-band C estimate (one_over_f_plus_c).",
    )
    parser.add_argument(
        "--hf-c-quantile",
        type=float,
        default=0.25,
        help="Robust quantile for initial C estimate from HF band.",
    )
    parser.add_argument(
        "--hf-weight-mult",
        type=float,
        default=1.5,
        help="Extra residual weight multiplier in HF band during global refine.",
    )
    parser.add_argument(
        "--std-weight-floor-log",
        type=float,
        default=0.02,
        help="Lower bound for std in log10-domain when building weights.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variants.",
    )
    parser.add_argument(
        "--voltages",
        nargs="*",
        type=float,
        default=None,
        help="Optional subset of voltages [V].",
    )
    parser.add_argument(
        "--max-combos",
        type=int,
        default=None,
        help="Optional cap for combinations (debug).",
    )
    parser.add_argument(
        "--plot-repeats",
        action="store_true",
        help="Overlay repeat curves in the per-combination plots.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Plot DPI.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fitting and print summary without writing files.",
    )
    return parser.parse_args()


def model_1overf_plus_c(f: np.ndarray, log10_a: float, alpha: float, log10_c: float) -> np.ndarray:
    a = 10.0**log10_a
    c = 10.0**log10_c
    return a * np.power(f, -alpha) + c


def model_1overf(f: np.ndarray, log10_a: float, alpha: float) -> np.ndarray:
    a = 10.0**log10_a
    return a * np.power(f, -alpha)


def model_1overf_shifted_plus_c(
    f: np.ndarray, log10_a: float, alpha: float, log10_f0: float, log10_c: float
) -> np.ndarray:
    a = 10.0**log10_a
    f0 = 10.0**log10_f0
    c = 10.0**log10_c
    return a * np.power(f + f0, -alpha) + c


def _build_log_weights(
    f: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None,
    std_weight_floor_log: float,
    hf_min_hz: float | None = None,
    hf_max_hz: float | None = None,
    hf_weight_mult: float = 1.0,
) -> np.ndarray:
    eps = np.finfo(float).tiny
    y = np.clip(np.asarray(y, dtype=float), eps, None)

    if y_std is None:
        w = np.ones_like(y, dtype=float)
    else:
        y_std = np.asarray(y_std, dtype=float)
        sigma_log = y_std / (y * np.log(10.0))
        sigma_log = np.clip(sigma_log, std_weight_floor_log, None)
        w = 1.0 / sigma_log

    if (
        hf_min_hz is not None
        and hf_max_hz is not None
        and hf_weight_mult is not None
        and hf_weight_mult > 1.0
    ):
        hf_mask = (f >= hf_min_hz) & (f <= hf_max_hz)
        if np.any(hf_mask):
            w[hf_mask] *= hf_weight_mult

    finite = np.isfinite(w) & (w > 0)
    med = np.median(w[finite]) if np.any(finite) else 1.0
    if not np.isfinite(med) or med <= 0:
        med = 1.0
    return w / med


def _fit_one_over_f_plus_c(
    freq: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None = None,
    fit_options: dict | None = None,
) -> dict:
    eps = np.finfo(float).tiny
    f = np.asarray(freq, dtype=float)
    y = np.clip(np.asarray(y, dtype=float), eps, None)
    opts = fit_options or {}

    lf_fit_min_hz = float(opts.get("lf_fit_min_hz", 2.0))
    lf_fit_max_hz = float(opts.get("lf_fit_max_hz", 25.0))
    hf_c_min_hz = float(opts.get("hf_c_min_hz", 35.0))
    hf_c_max_hz = float(opts.get("hf_c_max_hz", 50.0))
    hf_c_quantile = float(opts.get("hf_c_quantile", 0.25))
    hf_weight_mult = float(opts.get("hf_weight_mult", 1.5))
    std_weight_floor_log = float(opts.get("std_weight_floor_log", 0.02))

    hf_mask = (f >= hf_c_min_hz) & (f <= hf_c_max_hz)
    if np.sum(hf_mask) < 3:
        hf_mask = f >= np.quantile(f, 0.8)
    c0 = float(np.quantile(y[hf_mask], np.clip(hf_c_quantile, 0.01, 0.99)))
    c0 = max(c0, eps)

    z = np.clip(y - c0, eps, None)
    lf_mask = (f >= lf_fit_min_hz) & (f <= lf_fit_max_hz) & (z > eps * 10.0)
    if np.sum(lf_mask) < 4:
        lf_mask = (f >= np.quantile(f, 0.1)) & (f <= np.quantile(f, 0.6)) & (z > eps * 10.0)

    if np.sum(lf_mask) >= 4:
        x_lf = np.log10(f[lf_mask])
        y_lf = np.log10(z[lf_mask])
        slope, intercept = np.polyfit(x_lf, y_lf, 1)
        alpha0 = float(np.clip(-slope, 0.0, 3.0))
        log10_a0 = float(np.clip(intercept, -20.0, 10.0))
    else:
        alpha0 = 1.0
        a0 = float(max(np.median(y) * (np.median(f) ** alpha0), eps))
        log10_a0 = float(np.log10(a0))

    p0_lf = np.array([log10_a0, alpha0], dtype=float)
    lb_lf = np.array([-20.0, 0.0], dtype=float)
    ub_lf = np.array([10.0, 3.0], dtype=float)

    if np.sum(lf_mask) >= 4:
        f_lf = f[lf_mask]
        z_lf = np.clip(z[lf_mask], eps, None)

        def residuals_lf(p: np.ndarray) -> np.ndarray:
            y_hat_lf = np.clip(model_1overf(f_lf, p[0], p[1]), eps, None)
            return np.log10(y_hat_lf) - np.log10(z_lf)

        res_lf = least_squares(
            residuals_lf,
            p0_lf,
            bounds=(lb_lf, ub_lf),
            method="trf",
            loss="soft_l1",
            f_scale=0.05,
            max_nfev=1200,
        )
        log10_a_init = float(res_lf.x[0])
        alpha_init = float(res_lf.x[1])
    else:
        log10_a_init = float(log10_a0)
        alpha_init = float(alpha0)

    p0 = np.array([log10_a_init, alpha_init, np.log10(c0)], dtype=float)
    lb = np.array([-20.0, 0.0, -20.0], dtype=float)
    ub = np.array([10.0, 3.0, 2.0], dtype=float)
    w = _build_log_weights(
        f=f,
        y=y,
        y_std=y_std,
        std_weight_floor_log=std_weight_floor_log,
        hf_min_hz=hf_c_min_hz,
        hf_max_hz=hf_c_max_hz,
        hf_weight_mult=hf_weight_mult,
    )

    def residuals(p: np.ndarray) -> np.ndarray:
        y_hat = np.clip(model_1overf_plus_c(f, p[0], p[1], p[2]), eps, None)
        return (np.log10(y_hat) - np.log10(y)) * w

    res = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=2000,
    )
    p = res.x
    y_hat = np.clip(model_1overf_plus_c(f, p[0], p[1], p[2]), eps, None)
    return {
        "name": "one_over_f_plus_c",
        "k": 3,
        "params": {
            "log10_a": float(p[0]),
            "alpha": float(p[1]),
            "log10_c": float(p[2]),
            "A": float(10.0 ** p[0]),
            "C": float(10.0 ** p[2]),
            "init_log10_a": log10_a_init,
            "init_alpha": alpha_init,
            "init_C": c0,
        },
        "y_hat": y_hat,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nfev": int(res.nfev),
    }


def _fit_one_over_f_shifted_plus_c(
    freq: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None = None,
    fit_options: dict | None = None,
) -> dict:
    eps = np.finfo(float).tiny
    f = np.asarray(freq, dtype=float)
    y = np.clip(np.asarray(y, dtype=float), eps, None)
    opts = fit_options or {}

    base = _fit_one_over_f_plus_c(f, y, y_std=y_std, fit_options=opts)
    base_params = base.get("params", {})
    log10_a0 = float(base_params.get("log10_a", np.log10(max(np.median(y), eps))))
    alpha0 = float(base_params.get("alpha", 1.0))
    log10_c0 = float(base_params.get("log10_c", np.log10(max(np.quantile(y, 0.2), eps))))

    f_min = float(np.min(f))
    f_max = float(np.max(f))
    f0_min = max(f_min * 1e-2, 1e-4)
    f0_max = max(f_max * 50.0, f0_min * 10.0)
    log10_f0_min = float(np.log10(f0_min))
    log10_f0_max = float(np.log10(f0_max))
    log10_f0_0 = float(np.log10(np.sqrt(f0_min * f0_max)))

    hf_c_min_hz = float(opts.get("hf_c_min_hz", 35.0))
    hf_c_max_hz = float(opts.get("hf_c_max_hz", 50.0))
    hf_weight_mult = float(opts.get("hf_weight_mult", 1.5))
    std_weight_floor_log = float(opts.get("std_weight_floor_log", 0.02))

    p0 = np.array([log10_a0, alpha0, log10_f0_0, log10_c0], dtype=float)
    lb = np.array([-20.0, 0.0, log10_f0_min, -20.0], dtype=float)
    ub = np.array([10.0, 3.0, log10_f0_max, 2.0], dtype=float)

    w = _build_log_weights(
        f=f,
        y=y,
        y_std=y_std,
        std_weight_floor_log=std_weight_floor_log,
        hf_min_hz=hf_c_min_hz,
        hf_max_hz=hf_c_max_hz,
        hf_weight_mult=hf_weight_mult,
    )

    def residuals(p: np.ndarray) -> np.ndarray:
        y_hat = np.clip(model_1overf_shifted_plus_c(f, p[0], p[1], p[2], p[3]), eps, None)
        return (np.log10(y_hat) - np.log10(y)) * w

    res = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=3000,
    )

    p = res.x
    y_hat = np.clip(model_1overf_shifted_plus_c(f, p[0], p[1], p[2], p[3]), eps, None)
    return {
        "name": "one_over_f_shifted_plus_c",
        "k": 4,
        "params": {
            "log10_a": float(p[0]),
            "alpha": float(p[1]),
            "log10_f0": float(p[2]),
            "log10_c": float(p[3]),
            "A": float(10.0 ** p[0]),
            "f0_hz": float(10.0 ** p[2]),
            "C": float(10.0 ** p[3]),
            "init_log10_f0": log10_f0_0,
            "init_log10_a": log10_a0,
            "init_alpha": alpha0,
        },
        "y_hat": y_hat,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nfev": int(res.nfev),
    }


def _fit_one_over_f(
    freq: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None = None,
    fit_options: dict | None = None,
) -> dict:
    eps = np.finfo(float).tiny
    f = np.asarray(freq, dtype=float)
    y = np.clip(np.asarray(y, dtype=float), eps, None)
    opts = fit_options or {}
    std_weight_floor_log = float(opts.get("std_weight_floor_log", 0.02))

    alpha0 = 1.0
    a0 = float(max(np.median(y) * (np.median(f) ** alpha0), eps))
    p0 = np.array([np.log10(a0), alpha0], dtype=float)
    lb = np.array([-20.0, 0.0], dtype=float)
    ub = np.array([10.0, 3.0], dtype=float)
    w = _build_log_weights(
        f=f,
        y=y,
        y_std=y_std,
        std_weight_floor_log=std_weight_floor_log,
    )

    def residuals(p: np.ndarray) -> np.ndarray:
        y_hat = np.clip(model_1overf(f, p[0], p[1]), eps, None)
        return (np.log10(y_hat) - np.log10(y)) * w

    res = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=2000,
    )
    p = res.x
    y_hat = np.clip(model_1overf(f, p[0], p[1]), eps, None)
    return {
        "name": "one_over_f",
        "k": 2,
        "params": {
            "log10_a": float(p[0]),
            "alpha": float(p[1]),
            "A": float(10.0 ** p[0]),
        },
        "y_hat": y_hat,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nfev": int(res.nfev),
    }


def _compute_metrics(y: np.ndarray, y_hat: np.ndarray, k: int) -> dict:
    eps = np.finfo(float).tiny
    y = np.clip(y, eps, None)
    y_hat = np.clip(y_hat, eps, None)
    r = np.log10(y) - np.log10(y_hat)
    n = len(r)
    sse = float(np.sum(r**2))

    rmse_log10 = float(np.sqrt(np.mean(r**2)))
    mad_log10 = float(np.median(np.abs(r)))
    sigma2 = max(sse / max(n, 1), 1e-18)
    aic = float(n * np.log(sigma2) + 2.0 * k)
    aicc = float(aic + (2.0 * k * (k + 1)) / (n - k - 1)) if n > (k + 1) else float("inf")
    bic = float(n * np.log(sigma2) + k * np.log(max(n, 1)))
    ss_tot = float(np.sum((np.log10(y) - np.mean(np.log10(y))) ** 2))
    r2_log10 = float(1.0 - sse / ss_tot) if ss_tot > 0 else np.nan

    return {
        "rmse_log10": rmse_log10,
        "mad_log10": mad_log10,
        "r2_log10": r2_log10,
        "sse_log10": sse,
        "aic": aic,
        "aicc": aicc,
        "bic": bic,
    }


def fit_with_model_selection(
    freq: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None,
    models: list[str],
    criterion: str,
    fit_options: dict | None = None,
) -> dict:
    if np.any(np.asarray(freq) <= 0):
        raise ValueError("All fit frequencies must be > 0 Hz.")

    fit_options = fit_options or {}

    candidates = []
    for name in models:
        try:
            if name == "one_over_f_shifted_plus_c":
                fit = _fit_one_over_f_shifted_plus_c(freq, y, y_std=y_std, fit_options=fit_options)
            elif name == "one_over_f_plus_c":
                fit = _fit_one_over_f_plus_c(freq, y, y_std=y_std, fit_options=fit_options)
            elif name == "one_over_f":
                fit = _fit_one_over_f(freq, y, y_std=y_std, fit_options=fit_options)
            else:
                raise ValueError(f"Unknown model '{name}'")
            fit.update(_compute_metrics(np.asarray(y, dtype=float), fit["y_hat"], int(fit["k"])))
            fit["selection_value"] = fit[criterion]
            candidates.append(fit)
        except Exception as exc:
            candidates.append(
                {
                    "name": name,
                    "k": None,
                    "params": {},
                    "y_hat": np.full_like(np.asarray(y, dtype=float), np.nan),
                    "success": False,
                    "status": -999,
                    "message": str(exc),
                    "nfev": 0,
                    "rmse_log10": np.nan,
                    "mad_log10": np.nan,
                    "r2_log10": np.nan,
                    "sse_log10": np.nan,
                    "aic": np.nan,
                    "aicc": np.nan,
                    "bic": np.nan,
                    "selection_value": np.inf,
                }
            )

    valid = [c for c in candidates if np.isfinite(c["selection_value"])]
    if not valid:
        raise RuntimeError("No model produced a finite selection score.")
    ranked = sorted(valid, key=lambda c: c["selection_value"])
    chosen = dict(ranked[0])
    runner_up = ranked[1] if len(ranked) > 1 else None

    chosen["models_evaluated"] = len(candidates)
    chosen["models_valid"] = len(valid)
    chosen["runner_up_model"] = runner_up["name"] if runner_up is not None else ""
    chosen["runner_up_delta"] = (
        float(runner_up["selection_value"] - chosen["selection_value"])
        if runner_up is not None
        else np.nan
    )
    chosen["all_candidates"] = candidates
    return chosen


def _sanitize_voltage(v: float) -> str:
    return f"{v:.6g}".replace(".", "p").replace("-", "m")


def main() -> None:
    args = parse_args()
    if args.freq_max_hz < args.freq_min_hz:
        raise ValueError("--freq-max-hz must be >= --freq-min-hz")
    if not args.models:
        raise ValueError("--models must not be empty")

    variants_filter = set(args.variants) if args.variants else None
    voltages_filter = set(args.voltages) if args.voltages else None

    groups: dict[tuple[str, int, float], dict[int, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    with args.input_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=args.delimiter)
        fieldnames = reader.fieldnames or []
        required = {"variant", "voltage_idx", "voltage_v", "repeat_idx", "freq_hz", args.fit_column}
        missing = required.difference(fieldnames)
        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}. Available columns: {fieldnames}"
            )

        for row in reader:
            variant = row["variant"]
            voltage_v = float(row["voltage_v"])
            if variants_filter is not None and variant not in variants_filter:
                continue
            if voltages_filter is not None and voltage_v not in voltages_filter:
                continue

            freq = float(row["freq_hz"])
            if not (args.freq_min_hz <= freq <= args.freq_max_hz):
                continue

            key = (variant, int(row["voltage_idx"]), voltage_v)
            rid = int(row["repeat_idx"])
            y = float(row[args.fit_column])
            groups[key][rid].append((freq, y))

    if not groups:
        raise RuntimeError("No rows matched the selected filters/band.")

    keys = sorted(groups.keys(), key=lambda k: (k[0], k[2], k[1]))
    if args.max_combos is not None:
        keys = keys[: args.max_combos]

    summary_rows: list[list[str]] = []
    curve_rows: list[list[str]] = []
    fit_count = 0

    for key in keys:
        variant, voltage_idx, voltage_v = key
        rep_map = groups[key]
        repeat_ids = sorted(rep_map.keys())
        if not repeat_ids:
            continue

        per_repeat = []
        for rid in repeat_ids:
            vals = sorted(rep_map[rid], key=lambda x: x[0])
            f = np.array([v[0] for v in vals], dtype=float)
            y = np.array([v[1] for v in vals], dtype=float)
            per_repeat.append((rid, f, y))

        f_ref = per_repeat[0][1]
        y_stack = np.zeros((len(per_repeat), len(f_ref)), dtype=float)
        for i, (_, f_i, y_i) in enumerate(per_repeat):
            if len(f_i) != len(f_ref) or not np.allclose(f_i, f_ref, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"Frequency grid mismatch at {variant}, voltage_idx={voltage_idx}, repeat={per_repeat[i][0]}"
                )
            y_stack[i, :] = np.clip(y_i, np.finfo(float).tiny, None)

        y_mean = np.mean(y_stack, axis=0)
        y_std = np.std(y_stack, axis=0, ddof=1) if y_stack.shape[0] > 1 else np.zeros_like(y_mean)

        fit = fit_with_model_selection(
            freq=f_ref,
            y=y_mean,
            y_std=y_std,
            models=args.models,
            criterion=args.selection_criterion,
            fit_options={
                "lf_fit_min_hz": args.lf_fit_min_hz,
                "lf_fit_max_hz": args.lf_fit_max_hz,
                "hf_c_min_hz": args.hf_c_min_hz,
                "hf_c_max_hz": args.hf_c_max_hz,
                "hf_c_quantile": args.hf_c_quantile,
                "hf_weight_mult": args.hf_weight_mult,
                "std_weight_floor_log": args.std_weight_floor_log,
            },
        )
        fit_count += 1

        summary_rows.append(
            [
                variant,
                str(voltage_idx),
                f"{voltage_v:.12g}",
                str(len(repeat_ids)),
                str(len(f_ref)),
                fit["name"],
                f"{fit['selection_value']:.12g}",
                fit["runner_up_model"],
                f"{fit['runner_up_delta']:.12g}" if np.isfinite(fit["runner_up_delta"]) else "",
                f"{fit['params'].get('A', np.nan):.12g}"
                if np.isfinite(fit["params"].get("A", np.nan))
                else "",
                f"{fit['params'].get('alpha', np.nan):.12g}"
                if np.isfinite(fit["params"].get("alpha", np.nan))
                else "",
                f"{fit['params'].get('C', np.nan):.12g}"
                if np.isfinite(fit["params"].get("C", np.nan))
                else "",
                f"{fit['params'].get('f0_hz', np.nan):.12g}"
                if np.isfinite(fit["params"].get("f0_hz", np.nan))
                else "",
                f"{fit['rmse_log10']:.12g}",
                f"{fit['mad_log10']:.12g}",
                f"{fit['r2_log10']:.12g}" if np.isfinite(fit["r2_log10"]) else "",
                f"{fit['aic']:.12g}" if np.isfinite(fit["aic"]) else "",
                f"{fit['aicc']:.12g}" if np.isfinite(fit["aicc"]) else "",
                f"{fit['bic']:.12g}" if np.isfinite(fit["bic"]) else "",
                "1" if fit["success"] else "0",
                str(fit["status"]),
                fit["message"],
                str(fit["nfev"]),
                str(fit["models_evaluated"]),
                str(fit["models_valid"]),
            ]
        )

        for i in range(len(f_ref)):
            curve_rows.append(
                [
                    variant,
                    str(voltage_idx),
                    f"{voltage_v:.12g}",
                    f"{f_ref[i]:.12g}",
                    str(len(repeat_ids)),
                    fit["name"],
                    f"{y_mean[i]:.12g}",
                    f"{y_std[i]:.12g}",
                    f"{fit['y_hat'][i]:.12g}" if np.isfinite(fit["y_hat"][i]) else "",
                    f"{(np.log10(y_mean[i]) - np.log10(fit['y_hat'][i])):.12g}"
                    if np.isfinite(fit["y_hat"][i])
                    else "",
                ]
            )

        if not args.dry_run:
            plot_dir = args.output_dir / "plots"
            plot_dir.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(8.8, 5.2))

            if args.plot_repeats:
                for rid, f_i, y_i in per_repeat:
                    ax.semilogy(
                        f_i,
                        y_i,
                        color="gray",
                        alpha=0.25,
                        lw=0.9,
                        label="Repeats" if rid == repeat_ids[0] else None,
                    )

            ax.semilogy(f_ref, y_mean, color="tab:blue", lw=1.8, label="Mean data")
            ax.semilogy(
                f_ref, fit["y_hat"], color="black", lw=2.6, label=f"Selected fit: {fit['name']}"
            )

            lo = np.clip(y_mean - y_std, np.finfo(float).tiny, None)
            hi = y_mean + y_std
            ax.fill_between(f_ref, lo, hi, color="tab:blue", alpha=0.12, label="Mean +/- 1 std")

            ax.set_title(
                f"{variant} | V={voltage_v:.6g} V | model={fit['name']}, "
                f"{args.selection_criterion}={fit['selection_value']:.3g}, "
                f"R2(log)={fit['r2_log10']:.3f}"
            )
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel("Noise [V/sqrt(Hz)]")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(ncol=2, fontsize=9)
            fig.tight_layout()

            out = (
                plot_dir
                / f"{variant}__vidx_{voltage_idx}__V_{_sanitize_voltage(voltage_v)}__fit_auto.png"
            )
            save_figure_formats(fig, out.with_suffix(""), dpi=int(args.dpi))
            plt.close(fig)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(args.input_csv),
        "output_dir": str(args.output_dir),
        "fit_column": args.fit_column,
        "freq_min_hz": args.freq_min_hz,
        "freq_max_hz": args.freq_max_hz,
        "selection_criterion": args.selection_criterion,
        "candidate_models": args.models,
        "lf_fit_min_hz": args.lf_fit_min_hz,
        "lf_fit_max_hz": args.lf_fit_max_hz,
        "hf_c_min_hz": args.hf_c_min_hz,
        "hf_c_max_hz": args.hf_c_max_hz,
        "hf_c_quantile": args.hf_c_quantile,
        "hf_weight_mult": args.hf_weight_mult,
        "std_weight_floor_log": args.std_weight_floor_log,
        "variants_filter": args.variants,
        "voltages_filter": args.voltages,
        "max_combos": args.max_combos,
        "results": {
            "combinations_fitted": fit_count,
            "summary_rows": len(summary_rows),
            "curve_rows": len(curve_rows),
        },
        "modeling": "Auto model selection on log-domain residuals using least_squares(loss=soft_l1)",
    }

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

        summary_path = args.output_dir / "fit_1overf_summary.csv"
        curves_path = args.output_dir / "fit_1overf_curves.csv"
        metadata_path = args.output_dir / "fit_1overf_metadata.json"

        with summary_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(
                [
                    "variant",
                    "voltage_idx",
                    "voltage_v",
                    "n_repeats",
                    "n_freq_points",
                    "chosen_model",
                    f"selection_{args.selection_criterion}",
                    "runner_up_model",
                    "runner_up_delta",
                    "A",
                    "alpha",
                    "C",
                    "f0_hz",
                    "rmse_log10",
                    "mad_log10",
                    "r2_log10",
                    "aic",
                    "aicc",
                    "bic",
                    "fit_success",
                    "fit_status",
                    "fit_message",
                    "fit_nfev",
                    "n_models_evaluated",
                    "n_models_valid",
                ]
            )
            w.writerows(summary_rows)

        with curves_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(
                [
                    "variant",
                    "voltage_idx",
                    "voltage_v",
                    "freq_hz",
                    "n_repeats",
                    "chosen_model",
                    "mean_data_v_per_sqrt_hz",
                    "std_data_v_per_sqrt_hz",
                    "fit_selected_v_per_sqrt_hz",
                    "residual_log10",
                ]
            )
            w.writerows(curve_rows)

        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print("Input CSV:", args.input_csv)
    print("Fit column:", args.fit_column)
    print("Candidate models:", ", ".join(args.models))
    print("Selection criterion:", args.selection_criterion)
    print("Combinations fitted:", fit_count)
    print("Rows (summary/curves):", f"{len(summary_rows)}/{len(curve_rows)}")
    if args.dry_run:
        print("Dry-run: no files written")
    else:
        print("Output dir:", args.output_dir)
        print("Saved:", args.output_dir / "fit_1overf_summary.csv")
        print("Saved:", args.output_dir / "fit_1overf_curves.csv")
        print("Saved:", args.output_dir / "fit_1overf_metadata.json")
        print("Saved plots dir:", args.output_dir / "plots")


if __name__ == "__main__":
    main()
