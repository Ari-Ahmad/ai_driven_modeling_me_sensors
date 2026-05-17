"""Measurement-only LOD vs voltage table with Taylor-propagated uncertainty.

For every variant in ``exp_data.mat`` writes a CSV row per voltage
containing the mean LOD at 5 Hz, the σ stored in the MAT file
(``LOD_Error``), and σ Taylor-propagated from Signal/NSD repeat
statistics (including the Signal-NSD covariance term).

No surrogate models are involved -- this is a pure measurement
diagnostic. The companion script ``me_sensor.lod.plot_vs_uex_all_bias``
adds the ANN prediction comparison on top of the same measurement
pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from me_sensor.lod.measurement import (
    default_mat_file,
    load_exp_data,
    sigma_lod_taylor_scalar,
)


def _default_out_dir() -> Path:
    return Path("outputs/lod")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Tabulate measured LOD vs voltage with Taylor-propagated "
            "uncertainty from Signal/NSD repeat statistics."
        )
    )
    p.add_argument("--mat-file", type=Path, default=default_mat_file())
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument(
        "--freq-hz",
        type=float,
        default=5.0,
        help="Target frequency for Signal/Noise uncertainty extraction.",
    )
    p.add_argument(
        "--b-ac-nt",
        type=float,
        default=500.0,
        help="Applied AC magnetic field B_ac in nT.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.b_ac_nt <= 0:
        raise ValueError("--b-ac-nt must be > 0.")
    if not args.mat_file.exists():
        raise FileNotFoundError(f"MAT file not found: {args.mat_file}")

    exp_data = load_exp_data(args.mat_file)
    b_ac_t = float(args.b_ac_nt) * 1e-9
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[str] = [
        "variant,voltage_v,lod_mean_nT_per_sqrtHz,lod_std_file_nT_per_sqrtHz,"
        "lod_sigma_taylor_nT_per_sqrtHz,cov_signal_nsd,n_repeats_used"
    ]

    for variant, obj in sorted(exp_data.items(), key=lambda kv: kv[0]):
        if not isinstance(obj, dict):
            continue
        required = {"LOD_5Hz", "Voltage", "Signal", "Signal_f", "Noise", "Noise_f"}
        missing = sorted(required - set(obj.keys()))
        if missing:
            raise ValueError(f"{variant}: missing fields {missing}")

        voltage = np.ravel(np.asarray(obj["Voltage"], dtype=float))
        lod = np.asarray(obj["LOD_5Hz"], dtype=float)  # (n_voltage, n_repeat)
        signal = np.asarray(obj["Signal"], dtype=float)
        signal_f = np.asarray(obj["Signal_f"], dtype=float)
        noise = np.asarray(obj["Noise"], dtype=float)
        noise_f = np.asarray(obj["Noise_f"], dtype=float)

        lod_mean_file = np.ravel(
            np.asarray(obj.get("meanLOD_5Hz", np.mean(lod, axis=1)), dtype=float)
        )
        lod_std_file = np.ravel(
            np.asarray(obj.get("LOD_Error", np.std(lod, axis=1, ddof=0)), dtype=float)
        )

        n_voltage = lod.shape[0]
        lod_sigma_taylor = np.zeros(n_voltage, dtype=float)
        cov_sn = np.zeros(n_voltage, dtype=float)
        n_used = np.zeros(n_voltage, dtype=int)
        for vidx in range(n_voltage):
            sig_vals: list[float] = []
            noi_vals: list[float] = []
            for rid in range(signal.shape[2]):
                fvec = signal_f[:, vidx, rid]
                i = int(np.argmin(np.abs(fvec - float(args.freq_hz))))
                sig_vals.append(float(signal[i, vidx, rid]))
            for rid in range(noise.shape[2]):
                fvec = noise_f[:, vidx, rid]
                i = int(np.argmin(np.abs(fvec - float(args.freq_hz))))
                noi_vals.append(float(noise[i, vidx, rid]))

            lod_sigma_taylor[vidx], cov_sn[vidx] = sigma_lod_taylor_scalar(
                np.asarray(sig_vals, dtype=float),
                np.asarray(noi_vals, dtype=float),
                b_ac_t=b_ac_t,
            )
            n_used[vidx] = min(len(sig_vals), len(noi_vals))

        for i in range(n_voltage):
            summary_rows.append(
                f"{variant},{voltage[i]:.12g},{lod_mean_file[i] * 1e9:.12g},"
                f"{lod_std_file[i] * 1e9:.12g},{lod_sigma_taylor[i] * 1e9:.12g},"
                f"{cov_sn[i]:.12g},{int(n_used[i])}"
            )

    summary_path = out_dir / "lod_vs_voltage_error_summary.csv"
    summary_path.write_text("\n".join(summary_rows) + "\n", encoding="utf-8")

    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
