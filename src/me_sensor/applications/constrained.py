#!/usr/bin/env python3
"""Constrained LOD regime analysis with manuscript-ready plots.

Finds and visualizes the operating regime defined by:
  LOD(bias, u_ex) <= lod_target
  uex_min <= u_ex <= uex_max
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
from scipy.optimize import differential_evolution
from scipy.optimize import minimize as scipy_minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import me_sensor.lod.plot as lod_models
from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats

apply_illustrator_style()

_PENALTY = 1e12

PAPER_COLORS = {
    "lod_cmap": "viridis",
    "target": "#8c1d13",
    "uex_bound": "#1f4e79",
    "outside_band": "#d9d9d9",
    "feasible_fill": "#2a9d8f",
    "infeasible_fill": "#f0f0f0",
    "best_point": "#111111",
}


def _default_out_dir() -> Path:
    return Path("outputs/applications/lod_constrained_regime")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Constrained LOD optimization/regime analysis: find operating points with "
            "LOD <= target inside a user-defined u_ex window."
        )
    )
    p.add_argument("--noise-ckpt", type=Path, default=lod_models._default_noise_ckpt())
    p.add_argument(
        "--signal-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional PyTorch signal checkpoint override. If omitted, the old AI-2026 "
            "Keras signal model is auto-selected."
        ),
    )
    p.add_argument(
        "--signal-runs-root",
        type=Path,
        default=lod_models._default_old_signal_runs_root(),
        help="Root with AI-2026 signal runs (contains run_*/single_run).",
    )
    p.add_argument(
        "--signal-run-name",
        type=str,
        default=None,
        help="Optional fixed AI-2026 signal run folder name.",
    )
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())

    p.add_argument("--f-noise-hz", type=float, default=5.0)
    p.add_argument(
        "--b-ac-t", type=float, default=500e-9, help="AC magnetic field amplitude in Tesla."
    )
    p.add_argument("--eps", type=float, default=1e-15)
    p.add_argument(
        "--noise-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="neg_abs",
        help="How bias values are transformed before noise model inference.",
    )
    p.add_argument(
        "--signal-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="abs",
        help="How bias values are transformed before signal model inference.",
    )

    p.add_argument("--bias-min", type=float, default=0.075)
    p.add_argument("--bias-max", type=float, default=0.175)
    p.add_argument("--volt-min", type=float, default=0.005)
    p.add_argument("--volt-max", type=float, default=0.45)

    p.add_argument("--lod-target", type=float, default=0.6, help="LOD target in nT/sqrt(Hz).")
    p.add_argument("--uex-min", type=float, default=0.1, help="Lower u_ex constraint in V.")
    p.add_argument("--uex-max", type=float, default=0.2, help="Upper u_ex constraint in V.")

    p.add_argument("--de-popsize", type=int, default=15)
    p.add_argument("--de-maxiter", type=int, default=300)
    p.add_argument("--de-seed", type=int, default=42)
    p.add_argument("--no-polish", action="store_true", help="Disable L-BFGS-B polishing step.")

    p.add_argument("--grid-n-b", type=int, default=160)
    p.add_argument("--grid-n-v", type=int, default=200)
    p.add_argument("--levels-filled", type=int, default=21)
    p.add_argument("--levels-lines", type=int, default=21)
    p.add_argument("--lod-vmax-percentile", type=float, default=100.0)
    p.add_argument("--cmap", type=str, default=PAPER_COLORS["lod_cmap"])
    p.add_argument("--fig-width", type=float, default=2.1)
    p.add_argument("--fig-height", type=float, default=2.6)
    p.add_argument(
        "--mirror-bias-negative-axis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror bias axis and label as negative values in contour/mask plots.",
    )

    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4096)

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

    from me_sensor.common.config import resolve

    return resolve(p)


def _prep_plot_grids(
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    mirror_bias_negative_axis: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bool(mirror_bias_negative_axis):
        return (
            (-np.asarray(b_grid, dtype=float))[::-1, :],
            np.asarray(v_grid, dtype=float)[::-1, :],
            np.asarray(z_grid, dtype=float)[::-1, :],
        )
    return (
        np.asarray(b_grid, dtype=float),
        np.asarray(v_grid, dtype=float),
        np.asarray(z_grid, dtype=float),
    )


def _transform_bias_value_for_plot(bias_value: float, mirror_bias_negative_axis: bool) -> float:
    if bool(mirror_bias_negative_axis):
        return -float(bias_value)
    return float(bias_value)


def _overlay_uex_constraints(
    ax,
    *,
    uex_min: float,
    uex_max: float,
    y_plot_min: float,
    y_plot_max: float,
) -> None:
    if float(uex_min) > float(y_plot_min):
        ax.axhspan(
            float(y_plot_min),
            float(uex_min),
            color=PAPER_COLORS["outside_band"],
            alpha=0.35,
            lw=0.0,
        )
    if float(uex_max) < float(y_plot_max):
        ax.axhspan(
            float(uex_max),
            float(y_plot_max),
            color=PAPER_COLORS["outside_band"],
            alpha=0.35,
            lw=0.0,
        )
    ax.axhline(float(uex_min), color=PAPER_COLORS["uex_bound"], linestyle="--", linewidth=1.1)
    ax.axhline(float(uex_max), color=PAPER_COLORS["uex_bound"], linestyle="--", linewidth=1.1)


def _load_models(args: argparse.Namespace):
    device = lod_models.choose_device(args.device)
    noise_reg = lod_models.load_regressor(Path(args.noise_ckpt), device=device)
    if args.signal_ckpt is not None:
        signal_reg = lod_models.load_regressor(Path(args.signal_ckpt), device=device)
        signal_info = {
            "source": "torch_checkpoint",
            "checkpoint": str(Path(args.signal_ckpt).resolve()),
        }
    else:
        signal_reg, signal_info = lod_models.load_old_signal_keras_regressor(
            runs_root=Path(args.signal_runs_root),
            run_name=args.signal_run_name,
        )
    return device, noise_reg, signal_reg, signal_info


def _feasible_metrics(
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    feasible: np.ndarray,
    uex_band: np.ndarray,
) -> dict:
    n_total = int(feasible.size)
    n_feasible = int(np.count_nonzero(feasible))
    n_band = int(np.count_nonzero(uex_band))
    n_feasible_in_band = int(np.count_nonzero(feasible & uex_band))

    out = {
        "n_grid_total": n_total,
        "n_grid_in_uex_band": n_band,
        "n_feasible": n_feasible,
        "n_feasible_in_uex_band": n_feasible_in_band,
        "fraction_feasible_total": float(n_feasible / n_total) if n_total > 0 else 0.0,
        "fraction_feasible_in_uex_band": float(n_feasible_in_band / n_band) if n_band > 0 else 0.0,
        "has_feasible_solution": bool(n_feasible > 0),
    }

    if n_feasible > 0:
        b_vals = np.asarray(b_grid[feasible], dtype=float)
        v_vals = np.asarray(v_grid[feasible], dtype=float)
        lod_vals = np.asarray(lod[feasible], dtype=float)
        out["feasible_bias_range_mT"] = [float(np.nanmin(b_vals)), float(np.nanmax(b_vals))]
        out["feasible_uex_range_V"] = [float(np.nanmin(v_vals)), float(np.nanmax(v_vals))]
        out["feasible_lod_range_nT_per_sqrtHz"] = [
            float(np.nanmin(lod_vals)),
            float(np.nanmax(lod_vals)),
        ]
    else:
        out["feasible_bias_range_mT"] = None
        out["feasible_uex_range_V"] = None
        out["feasible_lod_range_nT_per_sqrtHz"] = None

    return out


def _find_best_feasible_point(
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    feasible: np.ndarray,
) -> dict | None:
    lod_feasible = np.where(feasible, lod, np.nan)
    if not np.any(np.isfinite(lod_feasible)):
        return None
    idx_flat = int(np.nanargmin(lod_feasible))
    ib, iv = np.unravel_index(idx_flat, lod.shape)
    return {
        "bias_mT": float(b_grid[ib, iv]),
        "uex_V": float(v_grid[ib, iv]),
        "lod_nT_per_sqrtHz": float(lod[ib, iv]),
        "grid_index": [int(ib), int(iv)],
    }


def _optimize_constrained(
    noise_reg,
    signal_reg,
    *,
    bias_min: float,
    bias_max: float,
    uex_min: float,
    uex_max: float,
    lod_target: float,
    f_noise_hz: float,
    b_ac_t: float,
    eps: float,
    noise_bias_mode: str,
    signal_bias_mode: str,
    batch_size: int,
    de_popsize: int,
    de_maxiter: int,
    de_seed: int,
    no_polish: bool,
) -> dict | None:
    """Minimise LOD subject to box constraints on u_ex and a penalty for LOD > lod_target."""
    bias_bounds = (float(bias_min), float(bias_max))
    volt_bounds = (float(uex_min), float(uex_max))

    def objective(x: np.ndarray) -> float:
        b, v = float(x[0]), float(x[1])
        b_sig = float(lod_models._transform_bias(np.array([b]), mode=signal_bias_mode)[0])
        b_noi = float(lod_models._transform_bias(np.array([b]), mode=noise_bias_mode)[0])
        try:
            signal = float(
                signal_reg.predict(
                    bias_mT=np.array([b_sig]),
                    voltage_V=np.array([v]),
                    freq_hz=None,
                    batch_size=1,
                ).ravel()[0]
            )
            noise = float(
                noise_reg.predict(
                    bias_mT=np.array([b_noi]),
                    voltage_V=np.array([v]),
                    freq_hz=np.array([float(f_noise_hz)]),
                    batch_size=1,
                ).ravel()[0]
            )
            lod = float(
                lod_models.lod_from_signal_noise(
                    signal_v=np.array([signal]),
                    noise_v_per_sqrt_hz=np.array([noise]),
                    b_ac_t=float(b_ac_t),
                    eps=float(eps),
                ).ravel()[0]
            )
            if not np.isfinite(lod):
                return _PENALTY
            if lod > float(lod_target):
                return _PENALTY
            return lod
        except Exception:
            return _PENALTY

    bounds = [bias_bounds, volt_bounds]
    t0 = time.time()
    de_res = differential_evolution(
        objective,
        bounds,
        popsize=int(de_popsize),
        maxiter=int(de_maxiter),
        tol=1e-7,
        seed=int(de_seed),
        polish=False,
        updating="deferred",
    )

    if not bool(no_polish):
        polish = scipy_minimize(objective, x0=de_res.x, bounds=bounds, method="L-BFGS-B")
        x_opt = polish.x
        polish_success = bool(polish.success)
    else:
        x_opt = de_res.x
        polish_success = None

    elapsed = float(time.time() - t0)
    b_opt, v_opt = float(x_opt[0]), float(x_opt[1])

    b_sig = float(lod_models._transform_bias(np.array([b_opt]), mode=signal_bias_mode)[0])
    b_noi = float(lod_models._transform_bias(np.array([b_opt]), mode=noise_bias_mode)[0])
    signal_opt = float(
        signal_reg.predict(
            bias_mT=np.array([b_sig]),
            voltage_V=np.array([v_opt]),
            freq_hz=None,
            batch_size=1,
        ).ravel()[0]
    )
    noise_opt = float(
        noise_reg.predict(
            bias_mT=np.array([b_noi]),
            voltage_V=np.array([v_opt]),
            freq_hz=np.array([float(f_noise_hz)]),
            batch_size=1,
        ).ravel()[0]
    )
    lod_opt = float(
        lod_models.lod_from_signal_noise(
            signal_v=np.array([signal_opt]),
            noise_v_per_sqrt_hz=np.array([noise_opt]),
            b_ac_t=float(b_ac_t),
            eps=float(eps),
        ).ravel()[0]
    )

    if not np.isfinite(lod_opt) or lod_opt > float(lod_target):
        return None

    return {
        "bias_mT": b_opt,
        "uex_V": v_opt,
        "lod_nT_per_sqrtHz": lod_opt,
        "elapsed_s": round(elapsed, 2),
        "de_nfev": int(getattr(de_res, "nfev", -1)),
        "polish_success": polish_success,
    }


def _save_feasible_points_csv(
    out_csv: Path,
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    feasible: np.ndarray,
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bias_mT", "uex_V", "lod_nT_per_sqrtHz"])
        b_vals = b_grid[feasible].ravel()
        v_vals = v_grid[feasible].ravel()
        lod_vals = lod[feasible].ravel()
        for b, v, lv in zip(b_vals, v_vals, lod_vals):
            w.writerow([f"{float(b):.12g}", f"{float(v):.12g}", f"{float(lv):.12g}"])


def plot_constraint_contour(
    *,
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    lod_target: float,
    uex_min: float,
    uex_max: float,
    best_point: dict | None,
    out_path: Path,
    levels_filled: int,
    levels_lines: int,
    cmap: str,
    fig_width: float,
    fig_height: float,
    lod_vmax_percentile: float,
    mirror_bias_negative_axis: bool,
) -> None:
    del best_point
    b_plot, v_plot, lod_plot = _prep_plot_grids(
        b_grid, v_grid, lod, mirror_bias_negative_axis=mirror_bias_negative_axis
    )
    finite = lod_plot[np.isfinite(lod_plot)]
    if finite.size == 0:
        raise RuntimeError("LOD grid contains no finite values.")
    if float(lod_vmax_percentile) < 100.0:
        lod_cap = float(np.nanpercentile(finite, float(lod_vmax_percentile)))
        lod_cap = max(lod_cap, float(lod_target))
        lod_for_plot = np.clip(lod_plot, np.nanmin(finite), lod_cap)
    else:
        lod_for_plot = lod_plot

    fig, ax = plt.subplots(figsize=(float(fig_width), float(fig_height)))
    cfill = ax.contourf(
        b_plot,
        v_plot,
        lod_for_plot,
        levels=int(levels_filled),
        cmap=str(cmap),
    )
    ax.contour(
        b_plot,
        v_plot,
        lod_for_plot,
        levels=int(levels_lines),
        colors="k",
        linewidths=0.6,
        alpha=0.6,
    )
    ax.contour(
        b_plot,
        v_plot,
        lod_plot,
        levels=[float(lod_target)],
        colors=["#ffe066"],
        linewidths=1.6,
        linestyles="--",
    )

    ax.axhline(float(uex_min), color="white", linestyle="--", linewidth=1.2, zorder=5)
    ax.axhline(float(uex_max), color="white", linestyle="--", linewidth=1.2, zorder=5)

    finite = np.isfinite(lod_plot)
    lod_viol = finite & (lod_plot > float(lod_target))
    uex_viol = finite & ((v_plot <= float(uex_min)) | (v_plot >= float(uex_max)))

    ax.contourf(
        b_plot,
        v_plot,
        lod_viol.astype(float),
        levels=[0.5, 1.5],
        colors=["#ffea00"],
        alpha=0.30,
    )

    ax.contourf(
        b_plot,
        v_plot,
        uex_viol.astype(float),
        levels=[0.5, 1.5],
        colors=["#7a7a7a"],
        alpha=0.45,
    )

    try:
        cbar = fig.colorbar(
            cfill,
            ax=ax,
            orientation="horizontal",
            location="top",
            pad=0.10,
            fraction=0.08,
            aspect=30,
        )
    except TypeError:
        cbar = fig.colorbar(
            cfill, ax=ax, orientation="horizontal", pad=0.10, fraction=0.08, aspect=30
        )
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
    cbar.locator = MaxNLocator(nbins=3)
    cbar.update_ticks()
    cbar.set_label("LOD [nT/sqrt(Hz)]")
    cbar.ax.minorticks_off()

    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("U_ex [V]")
    ax.set_title("Constrained LOD map")
    ax.grid(False)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_path, dpi=600)
    plt.close(fig)


def plot_feasible_mask(
    *,
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    feasible: np.ndarray,
    uex_min: float,
    uex_max: float,
    best_point: dict | None,
    out_path: Path,
    levels_filled: int,
    levels_lines: int,
    cmap: str,
    fig_width: float,
    fig_height: float,
    mirror_bias_negative_axis: bool,
) -> None:
    b_plot, v_plot, lod_plot = _prep_plot_grids(
        b_grid, v_grid, lod, mirror_bias_negative_axis=mirror_bias_negative_axis
    )
    _, _, feasible_plot = _prep_plot_grids(
        b_grid, v_grid, feasible.astype(float), mirror_bias_negative_axis=mirror_bias_negative_axis
    )
    feasible_bool = feasible_plot >= 0.5

    y0 = float(uex_min)
    y1 = float(uex_max)
    ylo = y0
    yhi = y1

    if np.any(feasible_bool):
        b_vals = np.asarray(b_plot[feasible_bool], dtype=float)
        bx0 = float(np.nanmin(b_vals))
        bx1 = float(np.nanmax(b_vals))
        xlo = bx0
        xhi = bx1
    else:
        b_all = np.asarray(b_plot[:, 0], dtype=float)
        xlo = float(np.nanmin(b_all))
        xhi = float(np.nanmax(b_all))

    b_axis = np.asarray(b_plot[:, 0], dtype=float)
    v_axis = np.asarray(v_plot[0, :], dtype=float)
    b_sel = (b_axis >= min(xlo, xhi)) & (b_axis <= max(xlo, xhi))
    v_sel = (v_axis >= min(ylo, yhi)) & (v_axis <= max(ylo, yhi))
    if int(np.count_nonzero(b_sel)) < 2 or int(np.count_nonzero(v_sel)) < 2:
        b_sel = np.ones_like(b_axis, dtype=bool)
        v_sel = np.ones_like(v_axis, dtype=bool)

    b_zoom = b_plot[np.ix_(b_sel, v_sel)]
    v_zoom = v_plot[np.ix_(b_sel, v_sel)]
    lod_zoom = lod_plot[np.ix_(b_sel, v_sel)]

    finite = lod_zoom[np.isfinite(lod_zoom)]
    if finite.size == 0:
        raise RuntimeError("Zoomed LOD grid contains no finite values.")

    fig, ax = plt.subplots(figsize=(float(fig_width), float(fig_height)))
    cfill = ax.contourf(
        b_zoom,
        v_zoom,
        lod_zoom,
        levels=int(levels_filled),
        cmap=str(cmap),
    )
    ax.contour(
        b_zoom,
        v_zoom,
        lod_zoom,
        levels=int(levels_lines),
        colors="k",
        linewidths=0.6,
        alpha=0.6,
    )

    if best_point is not None:
        xb = _transform_bias_value_for_plot(
            float(best_point["bias_mT"]), mirror_bias_negative_axis=mirror_bias_negative_axis
        )
        ax.plot(
            xb,
            float(best_point["uex_V"]),
            marker="x",
            color="white",
            markersize=9,
            markeredgewidth=2.0,
            zorder=5,
        )

    x_plot_min = float(np.nanmin(b_zoom))
    x_plot_max = float(np.nanmax(b_zoom))
    y_plot_min = float(np.nanmin(v_zoom))
    y_plot_max = float(np.nanmax(v_zoom))
    ax.set_xlim(x_plot_min, x_plot_max)
    ax.set_ylim(y_plot_min, y_plot_max)
    ax.margins(x=0.0, y=0.0)

    try:
        cbar = fig.colorbar(
            cfill,
            ax=ax,
            orientation="horizontal",
            location="top",
            pad=0.10,
            fraction=0.08,
            aspect=30,
        )
    except TypeError:
        cbar = fig.colorbar(
            cfill, ax=ax, orientation="horizontal", pad=0.10, fraction=0.08, aspect=30
        )
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.xaxis.set_label_position("top")
    cbar.locator = MaxNLocator(nbins=3)
    cbar.update_ticks()
    cbar.set_label("LOD [nT/sqrt(Hz)]")
    cbar.ax.minorticks_off()

    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("U_ex [V]")
    ax.set_title("Zoomed LOD contour in constraint window")
    ax.grid(False)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_path, dpi=600)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if float(args.bias_max) <= float(args.bias_min):
        raise ValueError("--bias-max must be larger than --bias-min.")
    if float(args.volt_max) <= float(args.volt_min):
        raise ValueError("--volt-max must be larger than --volt-min.")
    if float(args.uex_max) <= float(args.uex_min):
        raise ValueError("--uex-max must be larger than --uex-min.")
    if float(args.lod_target) <= 0.0:
        raise ValueError("--lod-target must be > 0.")
    if int(args.grid_n_b) < 2 or int(args.grid_n_v) < 2:
        raise ValueError("--grid-n-b and --grid-n-v must be >= 2.")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device, noise_reg, signal_reg, signal_info = _load_models(args)
    b_grid, v_grid, lod = lod_models.evaluate_lod_grid(
        noise_reg=noise_reg,
        signal_reg=signal_reg,
        b_range=(float(args.bias_min), float(args.bias_max)),
        v_range=(float(args.volt_min), float(args.volt_max)),
        grid_n_b=int(args.grid_n_b),
        grid_n_v=int(args.grid_n_v),
        f_noise_hz=float(args.f_noise_hz),
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
        batch_size=int(args.batch_size),
        noise_bias_mode=str(args.noise_bias_mode),
        signal_bias_mode=str(args.signal_bias_mode),
    )
    finite = np.isfinite(lod)
    uex_band = (v_grid > float(args.uex_min)) & (v_grid < float(args.uex_max))
    below_target = lod <= float(args.lod_target)
    feasible = finite & below_target & uex_band

    print("[INFO] Running DE + L-BFGS-B optimization within constraints ...")
    best_point = _optimize_constrained(
        noise_reg,
        signal_reg,
        bias_min=float(args.bias_min),
        bias_max=float(args.bias_max),
        uex_min=float(args.uex_min),
        uex_max=float(args.uex_max),
        lod_target=float(args.lod_target),
        f_noise_hz=float(args.f_noise_hz),
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
        noise_bias_mode=str(args.noise_bias_mode),
        signal_bias_mode=str(args.signal_bias_mode),
        batch_size=int(args.batch_size),
        de_popsize=int(args.de_popsize),
        de_maxiter=int(args.de_maxiter),
        de_seed=int(args.de_seed),
        no_polish=bool(args.no_polish),
    )
    metrics = _feasible_metrics(
        b_grid=b_grid,
        v_grid=v_grid,
        lod=lod,
        feasible=feasible,
        uex_band=uex_band,
    )
    plot_constraint_contour(
        b_grid=b_grid,
        v_grid=v_grid,
        lod=lod,
        lod_target=float(args.lod_target),
        uex_min=float(args.uex_min),
        uex_max=float(args.uex_max),
        best_point=best_point,
        out_path=out_dir / "lod_constraints_contour",
        levels_filled=int(args.levels_filled),
        levels_lines=int(args.levels_lines),
        cmap=str(args.cmap),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        lod_vmax_percentile=float(args.lod_vmax_percentile),
        mirror_bias_negative_axis=bool(args.mirror_bias_negative_axis),
    )
    plot_feasible_mask(
        b_grid=b_grid,
        v_grid=v_grid,
        lod=lod,
        feasible=feasible,
        uex_min=float(args.uex_min),
        uex_max=float(args.uex_max),
        best_point=best_point,
        out_path=out_dir / "lod_constraints_feasible_mask",
        levels_filled=int(args.levels_filled),
        levels_lines=int(args.levels_lines),
        cmap=str(args.cmap),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        mirror_bias_negative_axis=bool(args.mirror_bias_negative_axis),
    )
    _save_feasible_points_csv(
        out_csv=out_dir / "lod_constraints_feasible_points.csv",
        b_grid=b_grid,
        v_grid=v_grid,
        lod=lod,
        feasible=feasible,
    )

    summary = {
        "constraint_definition": {
            "lod_target_nT_per_sqrtHz": float(args.lod_target),
            "uex_window_V": [float(args.uex_min), float(args.uex_max)],
        },
        "model_eval": {
            "freq_hz": float(args.f_noise_hz),
            "b_ac_T": float(args.b_ac_t),
            "eps": float(args.eps),
            "bias_bounds_mT": [float(args.bias_min), float(args.bias_max)],
            "volt_bounds_V": [float(args.volt_min), float(args.volt_max)],
            "grid_shape_bias_x_uex": [int(args.grid_n_b), int(args.grid_n_v)],
            "noise_bias_mode": str(args.noise_bias_mode),
            "signal_bias_mode": str(args.signal_bias_mode),
            "device": str(device),
            "noise_checkpoint": str(Path(args.noise_ckpt).resolve()),
            "signal_artifacts": signal_info,
        },
        "feasible_metrics": metrics,
        "optimization": {
            "method": "differential_evolution + L-BFGS-B",
            "de_popsize": int(args.de_popsize),
            "de_maxiter": int(args.de_maxiter),
            "de_seed": int(args.de_seed),
            "polish": not bool(args.no_polish),
        },
        "best_feasible_point": best_point,
        "outputs": {
            "constraint_contour_base": str((out_dir / "lod_constraints_contour").resolve()),
            "feasible_mask_base": str((out_dir / "lod_constraints_feasible_mask").resolve()),
            "feasible_points_csv": str((out_dir / "lod_constraints_feasible_points.csv").resolve()),
        },
    }
    out_json = out_dir / "lod_constraints_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[INFO] wrote summary: {out_json}")
    if best_point is None:
        print("[WARN] No feasible point found for the requested constraints.")
    else:
        print(
            "[OK] best feasible point: "
            f"bias={best_point['bias_mT']:.6f} mT, "
            f"u_ex={best_point['uex_V']:.6f} V, "
            f"LOD={best_point['lod_nT_per_sqrtHz']:.6g} nT/sqrt(Hz)"
        )
    print(f"[INFO] output directory: {out_dir}")


if __name__ == "__main__":
    main()
