"""Per-bias-field LOD vs U_ex single figures (measurement vs ANN prediction).

One small Illustrator-friendly figure per bias variant, written into a
dedicated subfolder under ``--out-dir``. Each panel shows:

- measured mean LOD with the measured σ (``LOD_Error`` from the MAT,
  fallback to std across ``LOD_5Hz`` repeats),
- ANN-predicted LOD from the noise + signal surrogates at the same
  operating points.

The companion script :mod:`me_sensor.lod.plot_vs_uex_all_bias` plots all
variants as a grid in one figure with Taylor-propagated σ; this script
is the paper-figure variant (one file per bias, no grid) and uses the
MAT-stored ``LOD_Error`` directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.lod import plot as lod_models
from me_sensor.lod.measurement import (
    default_mat_file,
    load_exp_data,
    parse_bias_from_variant,
)

apply_illustrator_style()


def _default_noise_ckpt() -> Path:
    return lod_models._default_noise_ckpt()


def _default_signal_runs_root() -> Path:
    return lod_models._default_old_signal_runs_root()


def _default_out_dir() -> Path:
    return Path("outputs/lod")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Single LOD-vs-U_ex plots per bias field: measured mean +/- sigma and "
            "ANN prediction (no ANN error bars)."
        )
    )
    p.add_argument("--mat-file", type=Path, default=default_mat_file())
    p.add_argument("--noise-ckpt", type=Path, default=_default_noise_ckpt())
    p.add_argument(
        "--signal-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional PyTorch signal checkpoint override. If omitted, the latest "
            "Keras signal run under --signal-runs-root is auto-selected."
        ),
    )
    p.add_argument("--signal-runs-root", type=Path, default=_default_signal_runs_root())
    p.add_argument(
        "--signal-run-name",
        type=str,
        default=None,
        help="Optional fixed signal run folder name under --signal-runs-root.",
    )
    p.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help=(
            "Optional explicit variant list (e.g. exp_data_0075 exp_data_01). "
            "If omitted, all valid variants by ascending bias are used."
        ),
    )
    p.add_argument(
        "--n-bias",
        type=int,
        default=0,
        help="Number of bias fields if --variants is omitted. Use 0 for all (default).",
    )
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
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--yscale", type=str, choices=["linear", "log"], default="linear")
    p.add_argument("--fig-width", type=float, default=2.5)
    p.add_argument("--fig-height", type=float, default=2.0)
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument(
        "--out-name",
        type=str,
        default="plot_lod_vs_uex_single_bias",
    )
    p.add_argument(
        "--single-out-subdir",
        type=str,
        default=None,
        help="Subfolder (inside --out-dir) for figures. Default: <out-name>__single_bias",
    )
    return p.parse_args()


def _extract_measured_lod_and_sigma(
    exp_obj: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    voltage = np.ravel(np.asarray(exp_obj["Voltage"], dtype=float))
    if "meanLOD_5Hz" in exp_obj:
        lod_mean_t = np.ravel(np.asarray(exp_obj["meanLOD_5Hz"], dtype=float))
    else:
        lod = np.atleast_2d(np.asarray(exp_obj["LOD_5Hz"], dtype=float))
        lod_mean_t = np.mean(lod, axis=1)
    if "LOD_Error" in exp_obj:
        lod_sigma_t = np.ravel(np.asarray(exp_obj["LOD_Error"], dtype=float))
    else:
        lod = np.atleast_2d(np.asarray(exp_obj["LOD_5Hz"], dtype=float))
        lod_sigma_t = np.std(lod, axis=1, ddof=0)
    return voltage, lod_mean_t, lod_sigma_t


def _pick_variants(
    exp_data: dict,
    requested: list[str] | None,
    n_bias: int,
) -> list[tuple[str, float, dict]]:
    entries: list[tuple[str, float, dict]] = []
    for variant, obj in exp_data.items():
        if not isinstance(obj, dict) or "Voltage" not in obj:
            continue
        try:
            bias = parse_bias_from_variant(str(variant))
        except Exception:
            continue
        entries.append((str(variant), float(bias), obj))

    if requested:
        req_set = {str(v) for v in requested}
        selected = [e for e in entries if e[0] in req_set]
        missing = sorted(req_set - {e[0] for e in selected})
        if missing:
            raise ValueError(f"Requested variants not found in exp_data: {missing}")
        selected.sort(key=lambda t: t[1])
        return selected if int(n_bias) <= 0 else selected[: int(max(1, n_bias))]

    entries.sort(key=lambda t: t[1])
    return entries if int(n_bias) <= 0 else entries[: int(max(1, n_bias))]


def main() -> None:
    args = parse_args()
    if not Path(args.mat_file).exists():
        raise FileNotFoundError(f"MAT file not found: {args.mat_file}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    single_subdir = (
        str(args.single_out_subdir)
        if args.single_out_subdir is not None
        else f"{args.out_name}__single_bias"
    )
    single_dir = out_dir / single_subdir
    single_dir.mkdir(parents=True, exist_ok=True)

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
    selected = _pick_variants(exp_data=exp_data, requested=args.variants, n_bias=int(args.n_bias))
    if not selected:
        raise ValueError("No valid variants found to plot.")

    rows: list[dict] = []
    for idx, (variant, bias_mT, obj) in enumerate(selected, start=1):
        voltage, lod_mean_t, lod_sigma_t = _extract_measured_lod_and_sigma(obj)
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
            b_ac_t=float(args.b_ac_t),
            eps=float(args.eps),
        )
        lod_meas_nT = np.asarray(lod_mean_t, dtype=float) * 1e9
        lod_sigma_nT = np.asarray(lod_sigma_t, dtype=float) * 1e9

        fig_i, ax_i = plt.subplots(figsize=(float(args.fig_width), float(args.fig_height)))
        pred_col = "#1f77b4"
        meas_col = "#ff7f0e"
        ax_i.scatter(
            voltage,
            lod_pred_nT,
            marker="s",
            s=36,
            color=pred_col,
            label="LOD ANN prediction",
            zorder=2,
        )
        ax_i.errorbar(
            voltage,
            lod_meas_nT,
            yerr=np.maximum(0.0, lod_sigma_nT),
            fmt="o",
            linestyle="none",
            color=meas_col,
            ecolor=meas_col,
            elinewidth=1.0,
            capsize=2.5,
            markersize=4.8,
            label="Measured LOD mean +/- sigma",
            zorder=3,
        )
        if args.yscale == "log":
            ax_i.set_yscale("log")
        ax_i.set_xlabel("Excitation voltage U_ex [V]")
        ax_i.set_ylabel("LOD [nT/sqrt(Hz)]")
        ax_i.set_title(f"{variant} | B = {bias_mT:.3f} mT")
        ax_i.grid(False)

        x_min, x_max = float(np.min(voltage)), float(np.max(voltage))
        x_pad = max((x_max - x_min) * 0.02, 1e-6)
        ax_i.set_xlim(x_min - x_pad, x_max + x_pad)
        yerr = np.maximum(0.0, lod_sigma_nT)
        y_low = lod_meas_nT - yerr
        y_high = lod_meas_nT + yerr
        y_all_low = np.concatenate([y_low, lod_pred_nT])
        y_all_high = np.concatenate([y_high, lod_pred_nT])
        y_min = float(np.nanmin(y_all_low))
        y_max = float(np.nanmax(y_all_high))
        if args.yscale == "log":
            y_pos = np.concatenate([y_all_low, y_all_high])
            y_pos = y_pos[np.isfinite(y_pos) & (y_pos > 0.0)]
            if y_pos.size > 0:
                y_min = float(np.min(y_pos))
                y_max = float(np.max(y_pos))
                ax_i.set_ylim(y_min * 0.9, y_max * 1.12)
        else:
            y_pad = max((y_max - y_min) * 0.12, 1e-6)
            ax_i.set_ylim(y_min - y_pad, y_max + y_pad)
        fig_i.tight_layout(pad=0.25)

        safe_variant = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(variant)
        )
        out_base = single_dir / f"{idx:02d}__{safe_variant}__B_{bias_mT:.4f}mT"
        save_figure_formats(fig_i, out_base, dpi=600)
        plt.close(fig_i)

        for i, v in enumerate(voltage):
            rows.append(
                {
                    "variant": variant,
                    "bias_field_mT": float(bias_mT),
                    "voltage_idx": int(i + 1),
                    "voltage_V": float(v),
                    "lod_measured_mean_nT_per_sqrtHz": float(lod_meas_nT[i]),
                    "lod_measured_sigma_nT_per_sqrtHz": float(lod_sigma_nT[i]),
                    "signal_pred_V": float(sig_pred[i]),
                    "noise_pred_V_per_sqrtHz": float(noi_pred[i]),
                    "lod_pred_nT_per_sqrtHz": float(lod_pred_nT[i]),
                }
            )

    table_csv = out_dir / f"{args.out_name}__table.csv"
    pd.DataFrame(rows).sort_values(["bias_field_mT", "voltage_V"]).to_csv(table_csv, index=False)

    print(f"[INFO] device: {device}")
    print(f"[INFO] noise_ckpt: {Path(args.noise_ckpt).resolve()}")
    print(f"[INFO] signal_source: {signal_source}")
    print(f"[INFO] selected_variants: {[v for v, _, _ in selected]}")
    print(f"[INFO] wrote single-bias figures in: {single_dir}")
    print(f"[INFO] wrote: {table_csv}")


if __name__ == "__main__":
    main()
