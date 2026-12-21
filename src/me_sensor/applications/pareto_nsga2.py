#!/usr/bin/env python3
"""NSGA-II Pareto front for LOD vs. |Signal| on the surrogates.

Decision variables are bias field [mT] and excitation voltage [V]. The cost
function ``(LOD/lod_nadir)^2 + ((signal_max-|S|)/signal_max)^2`` is anchored
on grid-sweep reference values; the single-objective optimum (DE + L-BFGS-B)
is plotted alongside the Pareto front in the same run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["xtick.direction"] = "in"
matplotlib.rcParams["ytick.direction"] = "in"
import matplotlib.pyplot as plt  # noqa: E402  (import order forced by matplotlib.use above)
import numpy as np  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402
from scipy.optimize import minimize as scipy_minimize  # noqa: E402

import me_sensor.lod.plot as lod_models  # noqa: E402
from me_sensor.common.plotting import (  # noqa: E402
    apply_illustrator_style,
    save_figure_formats,
)

apply_illustrator_style()

try:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize as pymoo_minimize
    from pymoo.termination import get_termination
except ImportError as exc:
    raise RuntimeError(
        "pymoo is required for the Pareto optimisation.\nInstall with: pip install pymoo"
    ) from exc


_PENALTY = 1e12


def _default_out_dir() -> Path:
    return Path("outputs/applications/pareto_lod_signal")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Cost function + NSGA-II Pareto optimisation: minimise LOD, maximise |Signal|."
        )
    )

    p.add_argument("--noise-ckpt", type=Path, default=lod_models._default_noise_ckpt())
    p.add_argument("--signal-ckpt", type=Path, default=None)
    p.add_argument(
        "--signal-runs-root",
        type=Path,
        default=lod_models._default_old_signal_runs_root(),
    )
    p.add_argument("--signal-run-name", type=str, default=None)

    p.add_argument("--f-noise-hz", type=float, default=5.0)
    p.add_argument("--b-ac-t", type=float, default=500e-9)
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

    p.add_argument("--bias-min", type=float, default=0.075)
    p.add_argument("--bias-max", type=float, default=0.175)
    p.add_argument("--volt-min", type=float, default=0.005)
    p.add_argument("--volt-max", type=float, default=0.45)

    p.add_argument(
        "--grid-n-b", type=int, default=100, help="Bias-axis grid points for the reference-value sweep."
    )
    p.add_argument(
        "--grid-n-v",
        type=int,
        default=120,
        help="Voltage-axis grid points for the reference-value sweep.",
    )

    p.add_argument("--de-popsize", type=int, default=15)
    p.add_argument("--de-maxiter", type=int, default=300)
    p.add_argument("--no-polish", action="store_true", help="Disable the L-BFGS-B polish step.")

    p.add_argument("--pop-size", type=int, default=100)
    p.add_argument("--n-gen", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sbx-eta", type=float, default=15.0)
    p.add_argument("--pm-eta", type=float, default=20.0)

    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument("--fig-width", type=float, default=2.1)
    p.add_argument("--fig-height", type=float, default=2.1)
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


def _compute_reference_values(
    noise_reg,
    signal_reg,
    args: argparse.Namespace,
) -> tuple[float, float]:
    """Grid sweep: returns ``(signal_max [V], lod_nadir [nT/sqrt(Hz)])`` over the search box."""
    b_vals = np.linspace(float(args.bias_min), float(args.bias_max), int(args.grid_n_b))
    v_vals = np.linspace(float(args.volt_min), float(args.volt_max), int(args.grid_n_v))
    b_grid, v_grid = np.meshgrid(b_vals, v_vals, indexing="ij")

    b_sig = lod_models._transform_bias(b_grid.ravel(), mode=str(args.signal_bias_mode))
    b_noi = lod_models._transform_bias(b_grid.ravel(), mode=str(args.noise_bias_mode))
    v_flat = v_grid.ravel()

    signal_flat = signal_reg.predict(
        bias_mT=b_sig,
        voltage_V=v_flat,
        freq_hz=None,
        batch_size=int(args.batch_size),
    )
    noise_flat = noise_reg.predict(
        bias_mT=b_noi,
        voltage_V=v_flat,
        freq_hz=np.full(len(v_flat), float(args.f_noise_hz), dtype=float),
        batch_size=int(args.batch_size),
    )

    signal_grid = signal_flat.reshape(b_grid.shape)
    noise_grid = noise_flat.reshape(b_grid.shape)
    lod_grid = lod_models.lod_from_signal_noise(
        signal_v=signal_grid,
        noise_v_per_sqrt_hz=noise_grid,
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
    )

    signal_max = float(np.nanmax(np.abs(signal_grid)))
    lod_finite = lod_grid[np.isfinite(lod_grid)]
    lod_nadir = float(np.nanmax(lod_finite)) if lod_finite.size > 0 else 1.0

    return signal_max, lod_nadir


def compute_cost(
    lod: np.ndarray,
    signal_abs: np.ndarray,
    signal_max: float,
    lod_nadir: float,
) -> np.ndarray:
    """``(LOD/lod_nadir)^2 + ((signal_max-|S|)/signal_max)^2`` -- beide Terme auf [0, 1]."""
    sig_ref = float(signal_max)
    lod_ref = float(lod_nadir)
    if not np.isfinite(sig_ref) or sig_ref <= 0.0:
        raise ValueError(f"signal_max must be finite and > 0, got {signal_max!r}")
    if not np.isfinite(lod_ref) or lod_ref <= 0.0:
        raise ValueError(f"lod_nadir must be finite and > 0, got {lod_nadir!r}")
    term_lod = (np.asarray(lod, dtype=float) / lod_ref) ** 2
    term_sig = (
        (sig_ref - np.abs(np.asarray(signal_abs, dtype=float))) / sig_ref
    ) ** 2
    return term_lod + term_sig


def _optimize_single_objective(
    noise_reg,
    signal_reg,
    signal_max: float,
    lod_nadir: float,
    args: argparse.Namespace,
) -> dict:
    """Minimise the cost function with Differential Evolution + L-BFGS-B."""
    bias_bounds = (float(args.bias_min), float(args.bias_max))
    volt_bounds = (float(args.volt_min), float(args.volt_max))

    def objective(x: np.ndarray) -> float:
        b, v = float(x[0]), float(x[1])
        b_sig = float(lod_models._transform_bias(np.array([b]), mode=str(args.signal_bias_mode))[0])
        b_noi = float(lod_models._transform_bias(np.array([b]), mode=str(args.noise_bias_mode))[0])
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
                    freq_hz=np.array([float(args.f_noise_hz)]),
                    batch_size=1,
                ).ravel()[0]
            )
            lod = float(
                lod_models.lod_from_signal_noise(
                    signal_v=np.array([signal]),
                    noise_v_per_sqrt_hz=np.array([noise]),
                    b_ac_t=float(args.b_ac_t),
                    eps=float(args.eps),
                ).ravel()[0]
            )
            if not np.isfinite(lod):
                return _PENALTY
            return float(
                compute_cost(
                    np.array([lod]),
                    np.array([abs(signal)]),
                    signal_max,
                    lod_nadir,
                ).ravel()[0]
            )
        except Exception:
            return _PENALTY

    bounds = [bias_bounds, volt_bounds]
    t0 = time.time()

    de_res = differential_evolution(
        objective,
        bounds,
        popsize=int(args.de_popsize),
        maxiter=int(args.de_maxiter),
        tol=1e-7,
        seed=int(args.seed),
        polish=False,
        updating="deferred",
    )

    if not bool(args.no_polish):
        polish = scipy_minimize(objective, x0=de_res.x, bounds=bounds, method="L-BFGS-B")
        x_opt = polish.x
        cost_opt = float(polish.fun)
        polish_success = bool(polish.success)
    else:
        x_opt = de_res.x
        cost_opt = float(de_res.fun)
        polish_success = None

    elapsed = float(time.time() - t0)
    b_opt, v_opt = float(x_opt[0]), float(x_opt[1])

    b_sig = float(lod_models._transform_bias(np.array([b_opt]), mode=str(args.signal_bias_mode))[0])
    b_noi = float(lod_models._transform_bias(np.array([b_opt]), mode=str(args.noise_bias_mode))[0])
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
            freq_hz=np.array([float(args.f_noise_hz)]),
            batch_size=1,
        ).ravel()[0]
    )
    lod_opt = float(
        lod_models.lod_from_signal_noise(
            signal_v=np.array([signal_opt]),
            noise_v_per_sqrt_hz=np.array([noise_opt]),
            b_ac_t=float(args.b_ac_t),
            eps=float(args.eps),
        ).ravel()[0]
    )

    return {
        "bias_mT": b_opt,
        "voltage_V": v_opt,
        "lod_nT_per_sqrtHz": lod_opt,
        "signal_abs_mV": abs(signal_opt) * 1e3,
        "cost": cost_opt,
        "elapsed_s": round(elapsed, 2),
        "de_nfev": int(getattr(de_res, "nfev", -1)),
        "polish_success": polish_success,
    }


class LODSignalProblem(Problem):
    """NSGA-II Problem mit ``x = (bias_mT, voltage_V)`` und ``F = (LOD, -|Signal|)`` (beide minimiert)."""

    def __init__(
        self,
        noise_reg,
        signal_reg,
        *,
        bias_min: float,
        bias_max: float,
        volt_min: float,
        volt_max: float,
        f_noise_hz: float,
        b_ac_t: float,
        eps: float,
        noise_bias_mode: str,
        signal_bias_mode: str,
        batch_size: int,
    ) -> None:
        super().__init__(
            n_var=2,
            n_obj=2,
            xl=np.array([float(bias_min), float(volt_min)]),
            xu=np.array([float(bias_max), float(volt_max)]),
        )
        self.noise_reg = noise_reg
        self.signal_reg = signal_reg
        self.f_noise_hz = float(f_noise_hz)
        self.b_ac_t = float(b_ac_t)
        self.eps = float(eps)
        self.noise_bias_mode = str(noise_bias_mode)
        self.signal_bias_mode = str(signal_bias_mode)
        self.batch_size = int(batch_size)

    def _evaluate(self, x: np.ndarray, out: dict, *_) -> None:
        bias = x[:, 0].astype(float)
        voltage = x[:, 1].astype(float)

        b_sig = lod_models._transform_bias(bias, mode=self.signal_bias_mode)
        b_noi = lod_models._transform_bias(bias, mode=self.noise_bias_mode)

        signal = self.signal_reg.predict(
            bias_mT=b_sig,
            voltage_V=voltage,
            freq_hz=None,
            batch_size=self.batch_size,
        ).ravel()

        noise = self.noise_reg.predict(
            bias_mT=b_noi,
            voltage_V=voltage,
            freq_hz=np.full(len(voltage), self.f_noise_hz, dtype=float),
            batch_size=self.batch_size,
        ).ravel()

        lod = lod_models.lod_from_signal_noise(
            signal_v=signal,
            noise_v_per_sqrt_hz=noise,
            b_ac_t=self.b_ac_t,
            eps=self.eps,
        )

        f1 = np.where(np.isfinite(lod), lod, _PENALTY)
        f2 = -np.abs(signal)

        out["F"] = np.column_stack([f1, f2])


def _plot_objective_space(
    lod_front: np.ndarray,
    signal_front: np.ndarray,
    signal_max: float,
    lod_nadir: float,
    single_opt: dict,
    out_path: Path,
    fig_width: float,
    fig_height: float,
    n_grid: int = 300,
) -> None:
    """Cost-function landscape (|S| vs. LOD), Pareto front (white), and single-objective optimum (red)."""
    sig_lin = np.linspace(0.0, float(signal_max), n_grid)
    lod_lin = np.linspace(0.0, float(lod_nadir), n_grid)
    SIG_GRID, LOD_GRID = np.meshgrid(sig_lin, lod_lin)

    COST_GRID = compute_cost(
        lod=LOD_GRID,
        signal_abs=SIG_GRID,
        signal_max=float(signal_max),
        lod_nadir=float(lod_nadir),
    )

    fig, ax = plt.subplots(figsize=(float(fig_width), float(fig_height)))

    cf = ax.pcolormesh(
        sig_lin * 1e3,
        lod_lin,
        COST_GRID,
        cmap="viridis",
        shading="gouraud",
        zorder=1,
        rasterized=True,
    )
    ax.contour(
        sig_lin * 1e3,
        lod_lin,
        COST_GRID,
        levels=15,
        colors="black",
        linewidths=0.8,
        alpha=0.6,
        zorder=2,
    )

    cbar = fig.colorbar(cf, ax=ax, location="top", pad=0.02, aspect=20)
    cbar.set_label("Cost function", fontsize=7)
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=6)
    cbar.ax.xaxis.set_major_locator(plt.MaxNLocator(4))

    order = np.argsort(lod_front)
    step = max(1, len(order) // 30)
    order_thin = order[::step]
    ax.plot(
        signal_front[order] * 1e3,
        lod_front[order],
        color="white",
        linewidth=1.0,
        zorder=4,
    )
    ax.scatter(
        signal_front[order_thin] * 1e3,
        lod_front[order_thin],
        facecolors="white",
        edgecolors="black",
        s=28,
        linewidths=0.6,
        zorder=5,
    )

    ax.scatter(
        float(single_opt["signal_abs_mV"]),
        float(single_opt["lod_nT_per_sqrtHz"]),
        facecolors="red",
        edgecolors="black",
        s=35,
        linewidths=0.6,
        zorder=6,
    )

    ax.set_xlim(0.0, float(signal_max) * 1e3)
    ax.set_ylim(0.0, float(lod_nadir))
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    fig.tight_layout(pad=0.4)
    save_figure_formats(fig, out_path, dpi=600)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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

    print(f"[INFO] device:        {device}")
    print(f"[INFO] noise ckpt:    {Path(args.noise_ckpt).resolve()}")
    print(f"[INFO] signal source: {signal_info.get('source', 'unknown')}")

    print(f"\n[Step 1] Grid sweep ({args.grid_n_b}x{args.grid_n_v}) ...")
    signal_max, lod_nadir = _compute_reference_values(noise_reg, signal_reg, args)
    print(f"         signal_max = {signal_max * 1e3:.4g} mV")
    print(f"         lod_nadir  = {lod_nadir:.4g} nT/sqrt(Hz)")

    print("\n[Step 2] Cost function:")
    print(f"         cost = (LOD / {lod_nadir:.4g})^2")
    print(f"              + ((signal_max - |S|) / {signal_max * 1e3:.4g} mV)^2")

    print("\n[Step 3] Single-objective optimisation (DE + L-BFGS-B) ...")
    single_opt = _optimize_single_objective(noise_reg, signal_reg, signal_max, lod_nadir, args)
    print(f"         elapsed:  {single_opt['elapsed_s']:.1f} s")
    print(f"         bias     = {single_opt['bias_mT']:.4g} mT")
    print(f"         voltage  = {single_opt['voltage_V']:.4g} V")
    print(f"         LOD      = {single_opt['lod_nT_per_sqrtHz']:.4g} nT/sqrt(Hz)")
    print(f"         |Signal| = {single_opt['signal_abs_mV']:.4g} mV")
    print(f"         cost     = {single_opt['cost']:.4g}")

    print(f"\n[Step 4] NSGA-II (pop_size={args.pop_size}, n_gen={args.n_gen}) ...")

    problem = LODSignalProblem(
        noise_reg=noise_reg,
        signal_reg=signal_reg,
        bias_min=float(args.bias_min),
        bias_max=float(args.bias_max),
        volt_min=float(args.volt_min),
        volt_max=float(args.volt_max),
        f_noise_hz=float(args.f_noise_hz),
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
        noise_bias_mode=str(args.noise_bias_mode),
        signal_bias_mode=str(args.signal_bias_mode),
        batch_size=int(args.batch_size),
    )

    algorithm = NSGA2(
        pop_size=int(args.pop_size),
        sampling=FloatRandomSampling(),
        crossover=SBX(eta=float(args.sbx_eta), prob=0.9),
        mutation=PM(eta=float(args.pm_eta)),
        eliminate_duplicates=True,
    )

    t0 = time.time()
    result = pymoo_minimize(
        problem,
        algorithm,
        get_termination("n_gen", int(args.n_gen)),
        seed=int(args.seed),
        verbose=True,
    )
    nsga2_elapsed = float(time.time() - t0)
    print(f"\n         NSGA-II finished in {nsga2_elapsed:.1f} s")

    if result.X is None or result.F is None:
        raise RuntimeError("NSGA-II did not return any Pareto-optimal solutions.")
    X = np.atleast_2d(result.X)
    F = np.atleast_2d(result.F)
    bias_front = X[:, 0]
    voltage_front = X[:, 1]
    lod_front = F[:, 0]
    signal_front = -F[:, 1]

    order = np.argsort(lod_front)
    bias_front = bias_front[order]
    voltage_front = voltage_front[order]
    lod_front = lod_front[order]
    signal_front = signal_front[order]

    print(f"         Pareto points: {len(lod_front)}")
    print(
        f"         LOD range:     [{np.min(lod_front):.4g}, {np.max(lod_front):.4g}] nT/sqrt(Hz)"
    )
    print(
        f"         Signal range:  [{np.min(signal_front) * 1e3:.4g}, {np.max(signal_front) * 1e3:.4g}] mV"
    )

    out_csv = out_dir / "pareto_front.csv"
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("bias_mT,voltage_V,lod_nT_per_sqrtHz,signal_abs_V\n")
        for b, v, lv, s in zip(bias_front, voltage_front, lod_front, signal_front):
            f.write(f"{float(b):.12g},{float(v):.12g},{float(lv):.12g},{float(s):.12g}\n")
    print(f"\n[INFO] saved: {out_csv}")

    summary = {
        "workflow": {
            "step1": "Grid sweep -> signal_max, lod_nadir",
            "step2": "Cost function: (LOD/lod_nadir)^2 + ((signal_max-|S|)/signal_max)^2",
            "step3": "Single-objective DE + L-BFGS-B -> red point",
            "step4": "NSGA-II -> Pareto front",
        },
        "reference_values": {
            "signal_max_V": float(signal_max),
            "signal_max_mV": float(signal_max * 1e3),
            "lod_nadir_nT_per_sqrtHz": float(lod_nadir),
            "lod_ideal": 0.0,
            "grid_shape": [int(args.grid_n_b), int(args.grid_n_v)],
        },
        "single_objective_optimum": single_opt,
        "nsga2": {
            "pop_size": int(args.pop_size),
            "n_gen": int(args.n_gen),
            "seed": int(args.seed),
            "sbx_eta": float(args.sbx_eta),
            "pm_eta": float(args.pm_eta),
            "elapsed_s": round(nsga2_elapsed, 2),
            "n_pareto_points": int(len(lod_front)),
        },
        "pareto_statistics": {
            "lod_min_nT_per_sqrtHz": float(np.min(lod_front)),
            "lod_max_nT_per_sqrtHz": float(np.max(lod_front)),
            "signal_abs_min_mV": float(np.min(signal_front) * 1e3),
            "signal_abs_max_mV": float(np.max(signal_front) * 1e3),
        },
        "bounds": {
            "bias_mT": [float(args.bias_min), float(args.bias_max)],
            "voltage_V": [float(args.volt_min), float(args.volt_max)],
        },
        "physics": {
            "f_noise_hz": float(args.f_noise_hz),
            "b_ac_T": float(args.b_ac_t),
            "noise_bias_mode": str(args.noise_bias_mode),
            "signal_bias_mode": str(args.signal_bias_mode),
        },
        "models": {
            "noise_checkpoint": str(Path(args.noise_ckpt).resolve()),
            "signal": signal_info,
        },
    }
    out_json = out_dir / "pareto_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[INFO] saved: {out_json}")

    print("\n[Step 5] Generating plots ...")

    _plot_objective_space(
        lod_front=lod_front,
        signal_front=signal_front,
        signal_max=signal_max,
        lod_nadir=lod_nadir,
        single_opt=single_opt,
        out_path=out_dir / "pareto_front_objspace",
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        n_grid=300,
    )

    print(f"[INFO] output directory: {out_dir}")
    print("\n[OK] done.")


if __name__ == "__main__":
    main()
