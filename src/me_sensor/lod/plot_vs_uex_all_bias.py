"""LOD vs excitation voltage table -- measurement vs ANN prediction, all bias fields.

For every variant in ``exp_data.mat`` (one per static bias field),
compute the measured mean LOD with Taylor-propagated σ and the LOD
predicted by the noise + signal surrogates at the same operating
points, and write the full point-wise comparison table to CSV.

Inputs:

- raw MAT archive (``data/experimental/exp_data.mat`` by default) --
  supplies measurement side (Signal and NSD repeat spectra plus the
  pre-aggregated ``meanLOD_5Hz`` / ``LOD_Error`` tables).
- noise surrogate checkpoint (``outputs/noise/mlp_model.pt`` by default).
- signal surrogate -- either a PyTorch checkpoint via ``--signal-ckpt``
  or, by default, the newest Keras AI-Modelling signal run under
  ``outputs/signal/runs/``.
"""

from __future__ import annotations

import argparse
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
    sigma_lod_taylor,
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
            "Point-wise LOD vs U_ex for all bias fields: measurement (with sigma) "
            "vs ANN prediction (full operating-point set)."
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
    p.add_argument("--f-noise-hz", type=float, default=5.0)
    p.add_argument("--b-ac-t", type=float, default=500e-9)
    p.add_argument("--eps", type=float, default=1e-15)
    p.add_argument(
        "--noise-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="neg_abs",
        help="Bias transform before noise model inference.",
    )
    p.add_argument(
        "--signal-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="abs",
        help="Bias transform before signal model inference.",
    )
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument("--out-name", type=str, default="plot_lod_vs_uex_all_bias_points_meas_vs_pred")
    return p.parse_args()


def main() -> None:
    args = parse_args()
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

    rows: list[dict] = []

    for variant, obj in sorted(exp_data.items(), key=lambda kv: str(kv[0])):
        if not isinstance(obj, dict):
            continue
        required = {"Voltage", "Signal", "Signal_f", "Noise", "Noise_f"}
        if not required.issubset(obj.keys()):
            continue

        bias_mT = parse_bias_from_variant(str(variant))
        voltage, lod_meas_mean_t = extract_measured_lod(obj)
        sig_mean, sig_std, noi_mean, noi_std, cov_sn = extract_signal_noise_repeat_stats(
            exp_obj=obj,
            freq_hz=float(args.f_noise_hz),
        )
        lod_sigma_t = sigma_lod_taylor(
            sig_mean=sig_mean,
            sig_std=sig_std,
            noi_mean=noi_mean,
            noi_std=noi_std,
            cov_sn=cov_sn,
            b_ac_t=float(args.b_ac_t),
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
            b_ac_t=float(args.b_ac_t),
            eps=float(args.eps),
        )

        lod_meas_nT = np.asarray(lod_meas_mean_t, dtype=float) * 1e9
        lod_sigma_nT = np.asarray(lod_sigma_t, dtype=float) * 1e9

        for i, v in enumerate(voltage):
            rows.append(
                {
                    "variant": str(variant),
                    "bias_field_mT": float(bias_mT),
                    "voltage_V": float(v),
                    "lod_measured_mean_nT_per_sqrtHz": float(lod_meas_nT[i]),
                    "lod_measured_sigma_nT_per_sqrtHz": float(lod_sigma_nT[i]),
                    "signal_pred_V": float(sig_pred[i]),
                    "noise_pred_V_per_sqrtHz": float(noi_pred[i]),
                    "lod_pred_nT_per_sqrtHz": float(lod_pred_nT[i]),
                }
            )

    if not rows:
        raise ValueError("No valid rows could be built from MAT file.")

    table_csv = out_dir / f"{args.out_name}__table.csv"
    pd.DataFrame(rows).sort_values(["bias_field_mT", "voltage_V"]).to_csv(table_csv, index=False)

    print(f"[INFO] device: {device}")
    print(f"[INFO] noise_ckpt: {Path(args.noise_ckpt).resolve()}")
    print(f"[INFO] signal_source: {signal_source}")
    print(f"[INFO] noise_bias_mode: {args.noise_bias_mode}")
    print(f"[INFO] signal_bias_mode: {args.signal_bias_mode}")
    print(f"[INFO] wrote: {table_csv}")


if __name__ == "__main__":
    main()
