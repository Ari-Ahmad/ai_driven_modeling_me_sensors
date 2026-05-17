"""Unconstrained global search for the ``(B0, u_ex)`` minimising LOD.

Driver around :func:`me_sensor.lod.estimator.optimize_operating_point` (DE + optional
L-BFGS-B polish) plus full-domain and zoom contour plots of the LOD landscape.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import me_sensor.lod.plot as lod_plot  # noqa: E402
from me_sensor.common.plotting import (  # noqa: E402
    apply_illustrator_style,
    save_figure_formats,
)
from me_sensor.lod.estimator import (  # noqa: E402
    load_old_signal_keras_regressor,
    load_regressor,
    optimize_operating_point,
)

apply_illustrator_style()


def _default_out_dir() -> Path:
    return Path("outputs/applications/global_optimum")


def _build_parser() -> argparse.ArgumentParser:
    p = lod_plot._build_parser()
    p.add_argument("--zoom-delta-b", type=float, default=0.02)
    p.add_argument("--zoom-delta-v", type=float, default=0.05)
    p.add_argument("--grid-n-b", type=int, default=160)
    p.add_argument("--grid-n-v", type=int, default=200)
    p.add_argument("--levels-filled", type=int, default=21)
    p.add_argument("--levels-lines", type=int, default=21)
    p.add_argument("--cmap", type=str, default="viridis")
    p.add_argument("--fig-width", type=float, default=2.1)
    p.add_argument("--fig-height", type=float, default=2.6)
    p.add_argument("--colorbar-top", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--colorbar-nbins", type=int, default=3)
    p.add_argument(
        "--mirror-bias-negative-axis",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return p


def parse_args() -> argparse.Namespace:
    from me_sensor.common.config import resolve

    return resolve(_build_parser())


def plot_lod_contour(
    b_grid: np.ndarray,
    v_grid: np.ndarray,
    lod: np.ndarray,
    b_opt: float,
    v_opt: float,
    out_path: Path,
    levels_filled: int,
    levels_lines: int,
    title: str,
    mirror_bias_negative_axis: bool,
    cmap: str,
    fig_width: float,
    fig_height: float,
    colorbar_top: bool,
    colorbar_nbins: int,
    zoom_box: tuple[float, float, float, float] | None = None,
) -> None:
    if bool(mirror_bias_negative_axis):
        b_plot = (-np.asarray(b_grid, dtype=float))[::-1, :]
        v_plot = np.asarray(v_grid, dtype=float)[::-1, :]
        lod_plot_grid = np.asarray(lod, dtype=float)[::-1, :]
        b_opt_plot = -float(b_opt)
    else:
        b_plot = np.asarray(b_grid, dtype=float)
        v_plot = np.asarray(v_grid, dtype=float)
        lod_plot_grid = np.asarray(lod, dtype=float)
        b_opt_plot = float(b_opt)

    fig, ax = plt.subplots(figsize=(float(fig_width), float(fig_height)))
    cfill = ax.contourf(
        b_plot, v_plot, lod_plot_grid, levels=int(levels_filled), cmap=str(cmap)
    )
    ax.contour(
        b_plot,
        v_plot,
        lod_plot_grid,
        levels=int(levels_lines),
        colors="k",
        linewidths=0.6,
        alpha=0.6,
    )
    if bool(colorbar_top):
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
                cfill,
                ax=ax,
                orientation="horizontal",
                pad=0.10,
                fraction=0.08,
                aspect=30,
            )
            cbar.ax.xaxis.set_ticks_position("top")
            cbar.ax.xaxis.set_label_position("top")
    else:
        cbar = fig.colorbar(cfill, ax=ax)
    cbar.ax.minorticks_off()
    cbar.locator = MaxNLocator(nbins=max(2, int(colorbar_nbins)))
    cbar.update_ticks()
    cbar.set_label("LOD [nT/sqrt(Hz)]")

    ax.plot(
        float(b_opt_plot),
        float(v_opt),
        marker="x",
        color="white",
        markersize=9,
        markeredgewidth=2,
    )

    if zoom_box is not None:
        b0, b1, v0, v1 = map(float, zoom_box)
        if bool(mirror_bias_negative_axis):
            xb0, xb1 = -b0, -b1
        else:
            xb0, xb1 = b0, b1
        x_left, x_right = min(xb0, xb1), max(xb0, xb1)
        y_bottom, y_top = min(v0, v1), max(v0, v1)
        rect = Rectangle(
            (x_left, y_bottom),
            max(0.0, x_right - x_left),
            max(0.0, y_top - y_bottom),
            fill=False,
            edgecolor="white",
            linewidth=1.3,
            linestyle="--",
            zorder=4,
        )
        ax.add_patch(rect)

    ax.set_xlabel("Bias field [mT]")
    ax.set_ylabel("Voltage [V]")
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_path, dpi=600)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = lod_plot.choose_device(args.device)
    if Path(args.out_dir) == lod_plot._default_out_dir():
        args.out_dir = _default_out_dir()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    noise_reg = load_regressor(Path(args.noise_ckpt), device=device)
    if args.signal_ckpt is not None:
        signal_reg = load_regressor(Path(args.signal_ckpt), device=device)
        args._signal_artifacts = {
            "source": "torch_checkpoint",
            "checkpoint": str(Path(args.signal_ckpt).resolve()),
        }
    else:
        signal_reg, signal_info = load_old_signal_keras_regressor(
            runs_root=Path(args.signal_runs_root),
            run_name=args.signal_run_name,
        )
        args._signal_artifacts = signal_info

    result = optimize_operating_point(noise_reg=noise_reg, signal_reg=signal_reg, args=args)
    out_json = out_dir / "lod_optimum_torch.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    b_opt = float(result["b_opt_final_mT"])
    v_opt = float(result["v_opt_final_V"])
    bmin, bmax = map(float, result["bounds"]["bias_mT"])
    vmin, vmax = map(float, result["bounds"]["voltage_V"])
    b0 = max(bmin, b_opt - float(args.zoom_delta_b))
    b1 = min(bmax, b_opt + float(args.zoom_delta_b))
    v0 = max(vmin, v_opt - float(args.zoom_delta_v))
    v1 = min(vmax, v_opt + float(args.zoom_delta_v))

    b_grid_full, v_grid_full, lod_full = lod_plot.evaluate_lod_grid(
        noise_reg=noise_reg,
        signal_reg=signal_reg,
        b_range=(bmin, bmax),
        v_range=(vmin, vmax),
        grid_n_b=int(args.grid_n_b),
        grid_n_v=int(args.grid_n_v),
        f_noise_hz=float(args.f_noise_hz),
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
        batch_size=int(args.batch_size),
        noise_bias_mode=str(args.noise_bias_mode),
        signal_bias_mode=str(args.signal_bias_mode),
    )
    plot_lod_contour(
        b_grid=b_grid_full,
        v_grid=v_grid_full,
        lod=lod_full,
        b_opt=b_opt,
        v_opt=v_opt,
        out_path=out_dir / "lod_full_region_torch_mlp",
        levels_filled=int(args.levels_filled),
        levels_lines=int(args.levels_lines),
        title="LOD Over Full Domain (Torch MLPs)",
        mirror_bias_negative_axis=bool(args.mirror_bias_negative_axis),
        cmap=str(args.cmap),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        colorbar_top=bool(args.colorbar_top),
        colorbar_nbins=int(args.colorbar_nbins),
        zoom_box=(b0, b1, v0, v1),
    )

    b_grid_zoom, v_grid_zoom, lod_zoom = lod_plot.evaluate_lod_grid(
        noise_reg=noise_reg,
        signal_reg=signal_reg,
        b_range=(b0, b1),
        v_range=(v0, v1),
        grid_n_b=int(args.grid_n_b),
        grid_n_v=int(args.grid_n_v),
        f_noise_hz=float(args.f_noise_hz),
        b_ac_t=float(args.b_ac_t),
        eps=float(args.eps),
        batch_size=int(args.batch_size),
        noise_bias_mode=str(args.noise_bias_mode),
        signal_bias_mode=str(args.signal_bias_mode),
    )
    plot_lod_contour(
        b_grid=b_grid_zoom,
        v_grid=v_grid_zoom,
        lod=lod_zoom,
        b_opt=b_opt,
        v_opt=v_opt,
        out_path=out_dir / "lod_zoom_region_torch_mlp",
        levels_filled=int(args.levels_filled),
        levels_lines=int(args.levels_lines),
        title="LOD Around Optimum (Torch MLPs)",
        mirror_bias_negative_axis=bool(args.mirror_bias_negative_axis),
        cmap=str(args.cmap),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        colorbar_top=bool(args.colorbar_top),
        colorbar_nbins=int(args.colorbar_nbins),
        zoom_box=None,
    )

    print(f"[INFO] device: {device}")
    print(f"[INFO] noise_ckpt: {Path(args.noise_ckpt).resolve()}")
    print(f"[INFO] noise_bias_mode: {args.noise_bias_mode}")
    print(f"[INFO] signal_bias_mode: {args.signal_bias_mode}")
    signal_source = result.get("signal_artifacts", {}).get("source", "unknown")
    print(f"[INFO] signal_source: {signal_source}")
    if signal_source == "torch_checkpoint":
        print(f"[INFO] signal_ckpt: {result['signal_artifacts'].get('checkpoint')}")
    else:
        print(f"[INFO] signal_run_dir: {result['signal_artifacts'].get('run_dir')}")
        print(f"[INFO] signal_model: {result['signal_artifacts'].get('model_path')}")
    print(f"[INFO] wrote: {out_json}")
    print(f"[INFO] figures written under: {out_dir}")
    print(
        "[OK] optimum: "
        f"bias={b_opt:.6f} mT, voltage={v_opt:.6f} V, "
        f"LOD={float(result['lod_opt_final_nT_per_sqrtHz']):.6g} nT/sqrt(Hz)"
    )


if __name__ == "__main__":
    main()
