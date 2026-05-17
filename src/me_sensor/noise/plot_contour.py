"""2-D contour map of NSD(B0, u_ex) at a configurable frequency."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import (
    EPS,
    default_output_root,
    default_run_dir,
    load_torch_noise_model_bundle,
    make_output_dir,
    predict_noise_with_torch_bundle,
)

apply_illustrator_style()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Contour maps from train_fit_1overf_mlp model on a dense Bias/Voltage grid "
            "(original workflow style, not test-row pivot)."
        )
    )
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument("--model-pt", type=Path, default=None, help="Override path to mlp_model.pt.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--freq-hz", type=float, default=5.0)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--basename-linear", type=str, default="pred_nsd5Hz_contour_linear")
    p.add_argument("--basename-log", type=str, default="pred_nsd5Hz_contour_log")
    p.add_argument("--bias-min", type=float, default=0.075)
    p.add_argument("--bias-max", type=float, default=0.175)
    p.add_argument("--bias-step", type=float, default=0.0025)
    p.add_argument("--volt-min", type=float, default=0.005)
    p.add_argument("--volt-max", type=float, default=0.45)
    p.add_argument("--volt-step", type=float, default=0.005)
    p.add_argument("--levels-linear", type=int, default=15)
    p.add_argument("--levels-log", type=int, default=15)
    p.add_argument("--cmap", type=str, default="viridis")
    p.add_argument("--contour-lines", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fixed-color-scale", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vmin-pctl", type=float, default=0.0)
    p.add_argument("--vmax-pctl", type=float, default=100.0)
    p.add_argument("--colorbar-top", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--colorbar-nbins", type=int, default=3)
    p.add_argument("--log-colorbar-maxticks", type=int, default=4)
    return p.parse_args()


def _build_grid(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_vals = np.round(np.arange(args.bias_min, args.bias_max + 1e-12, args.bias_step), 6)
    v_vals = np.round(np.arange(args.volt_min, args.volt_max + 1e-12, args.volt_step), 6)
    B, V = np.meshgrid(b_vals, v_vals, indexing="ij")
    return b_vals, v_vals, B, V


def _add_colorbar(
    fig,
    ax,
    mappable,
    *,
    on_top: bool,
    nbins: int,
    is_log: bool,
    log_maxticks: int,
):
    if on_top:
        try:
            cbar = fig.colorbar(
                mappable,
                ax=ax,
                orientation="horizontal",
                location="top",
                pad=0.10,
                fraction=0.08,
                aspect=30,
            )
        except TypeError:
            cbar = fig.colorbar(
                mappable,
                ax=ax,
                orientation="horizontal",
                pad=0.10,
                fraction=0.08,
                aspect=30,
            )
            cbar.ax.xaxis.set_ticks_position("top")
            cbar.ax.xaxis.set_label_position("top")
    else:
        cbar = fig.colorbar(mappable, ax=ax)

    cbar.ax.minorticks_off()
    if is_log:
        cbar.locator = LogLocator(base=10.0, subs=(1.0,), numticks=max(2, int(log_maxticks)))
        cbar.formatter = LogFormatterMathtext(base=10.0)
    else:
        cbar.locator = MaxNLocator(nbins=max(2, int(nbins)))
    cbar.update_ticks()
    return cbar


def _compute_limits_linear(
    z: np.ndarray, fixed: bool, pmin: float, pmax: float
) -> tuple[float, float]:
    zf = np.asarray(z, dtype=float)
    if fixed:
        vmin = float(np.nanpercentile(zf, pmin))
        vmax = float(np.nanpercentile(zf, pmax))
    else:
        vmin = float(np.nanmin(zf))
        vmax = float(np.nanmax(zf))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError("Invalid contour data (non-finite vmin/vmax).")
    if vmax <= vmin:
        vmax = vmin * 1.01 if vmin != 0 else 1.0
    return vmin, vmax


def _compute_limits_log(
    z: np.ndarray, fixed: bool, pmin: float, pmax: float
) -> tuple[float, float]:
    zf = np.asarray(z, dtype=float)
    zp = zf[np.isfinite(zf) & (zf > 0)]
    if zp.size == 0:
        raise ValueError("No positive values for log contour.")
    if fixed:
        vmin = float(np.percentile(zp, pmin))
        vmax = float(np.percentile(zp, pmax))
    else:
        vmin = float(np.min(zp))
        vmax = float(np.max(zp))
    vmin = max(vmin, np.nextafter(0, 1))
    if vmax <= vmin:
        vmax = vmin * 10.0
    return vmin, vmax


def _plot_linear(
    B_plot: np.ndarray,
    V: np.ndarray,
    Z: np.ndarray,
    out_base: Path,
    args: argparse.Namespace,
) -> None:
    vmin, vmax = _compute_limits_linear(
        Z, bool(args.fixed_color_scale), float(args.vmin_pctl), float(args.vmax_pctl)
    )
    levels = np.linspace(vmin, vmax, int(max(3, args.levels_linear)))
    fig, ax = plt.subplots(figsize=(2.1, 2.6))
    cf = ax.contourf(
        B_plot,
        V,
        Z,
        levels=levels,
        cmap=str(args.cmap),
        norm=Normalize(vmin=vmin, vmax=vmax, clip=True),
    )
    if bool(args.contour_lines):
        ax.contour(
            B_plot, V, Z, levels=levels, colors="k", linewidths=0.6, alpha=0.6, linestyles="solid"
        )
    cbar = _add_colorbar(
        fig,
        ax,
        cf,
        on_top=bool(args.colorbar_top),
        nbins=int(args.colorbar_nbins),
        is_log=False,
        log_maxticks=int(args.log_colorbar_maxticks),
    )
    cbar.set_label("Pred NSD [V/sqrt(Hz)]")
    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("Voltage [V]")
    ax.grid(False)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_base, dpi=600)
    plt.close(fig)


def _plot_log(
    B_plot: np.ndarray,
    V: np.ndarray,
    Z: np.ndarray,
    out_base: Path,
    args: argparse.Namespace,
) -> None:
    vmin, vmax = _compute_limits_log(
        Z, bool(args.fixed_color_scale), float(args.vmin_pctl), float(args.vmax_pctl)
    )
    levels = np.logspace(
        np.log10(max(vmin, EPS)), np.log10(max(vmax, vmin * 1.001)), int(max(3, args.levels_log))
    )
    fig, ax = plt.subplots(figsize=(2.1, 2.6))
    cf = ax.contourf(
        B_plot,
        V,
        Z,
        levels=levels,
        cmap=str(args.cmap),
        norm=LogNorm(vmin=max(vmin, EPS), vmax=vmax, clip=True),
    )
    if bool(args.contour_lines):
        ax.contour(
            B_plot, V, Z, levels=levels, colors="k", linewidths=0.6, alpha=0.6, linestyles="solid"
        )
    cbar = _add_colorbar(
        fig,
        ax,
        cf,
        on_top=bool(args.colorbar_top),
        nbins=int(args.colorbar_nbins),
        is_log=True,
        log_maxticks=int(args.log_colorbar_maxticks),
    )
    cbar.set_label("Pred NSD [V/sqrt(Hz)]")
    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("Voltage [V]")
    ax.grid(False)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_base, dpi=600)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "contour").resolve()
    )
    make_output_dir(out_dir)

    bundle = load_torch_noise_model_bundle(
        run_dir=run_dir,
        model_path=args.model_pt,
        device=args.device,
    )

    b_vals, v_vals, B, V = _build_grid(args)
    # Model was trained with negative bias values from variant parsing.
    bias_feat = -np.abs(B.ravel())
    voltage_feat = V.ravel()
    freq_feat = np.full_like(voltage_feat, float(args.freq_hz))
    y_pred = predict_noise_with_torch_bundle(
        bundle=bundle,
        bias_field_mT=bias_feat,
        voltage_v=voltage_feat,
        freq_hz=freq_feat,
    )
    Z = y_pred.reshape(B.shape)

    B_plot = -np.abs(B)
    _plot_linear(B_plot, V, Z, out_dir / args.basename_linear, args)
    _plot_log(B_plot, V, Z, out_dir / args.basename_log, args)

    csv_path = out_dir / f"pred_nsd_grid_{args.freq_hz:g}Hz.csv"
    import pandas as pd

    pd.DataFrame(
        {
            "bias_field_mT": B_plot.ravel(),
            "voltage_v": V.ravel(),
            "freq_hz": float(args.freq_hz),
            "noise_pred_v_per_sqrthz": Z.ravel(),
        }
    ).to_csv(csv_path, index=False)

    print(f"Loaded model: {bundle['model_path']}")
    print(f"Grid size: {B.shape[0]} x {B.shape[1]}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {out_dir / (args.basename_linear + '.png')}")
    print(f"Saved: {out_dir / (args.basename_linear + '.svg')}")
    print(f"Saved: {out_dir / (args.basename_linear + '.pdf')}")
    print(f"Saved: {out_dir / (args.basename_log + '.png')}")
    print(f"Saved: {out_dir / (args.basename_log + '.svg')}")
    print(f"Saved: {out_dir / (args.basename_log + '.pdf')}")


if __name__ == "__main__":
    main()
