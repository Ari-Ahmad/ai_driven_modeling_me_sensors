"""Stage 02: remove the 500 Hz lock-in carrier spike from every spectrum."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from me_sensor.common.mat_io import load_mat_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export cleaned noise spectra from exp_data.mat by removing "
            "carrier-peak region (default: 0-1 Hz)."
        )
    )
    parser.add_argument(
        "--mat-file",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Experimental data" / "exp_data.mat",
        help="Path to exp_data.mat",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_cleaned_no_carrier_0_to_1_hz.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="CSV delimiter, e.g. ';' or ','.",
    )
    parser.add_argument(
        "--remove-min-hz",
        type=float,
        default=0.0,
        help="Lower bound of frequency band to remove.",
    )
    parser.add_argument(
        "--remove-max-hz",
        type=float,
        default=1.0,
        help="Upper bound of frequency band to remove.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variants (default: all variants in exp_data).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory for diagnostic before/after plots (one per variant+voltage).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary without writing file.",
    )
    return parser.parse_args()


def _sanitize_voltage(v: float) -> str:
    return f"{v:.6g}".replace(".", "p").replace("-", "m")


def _plot_carrier_diagnostic(
    plots_dir: Path,
    variant: str,
    vidx: int,
    voltage_v: float,
    noise_2d: np.ndarray,
    freq_2d: np.ndarray,
    remove_min: float,
    remove_max: float,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    eps = np.finfo(float).tiny
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    n_freq, n_repeat = noise_2d.shape
    for r in range(n_repeat):
        ax.semilogy(
            np.clip(freq_2d[:, r], 1e-3, None),
            np.clip(noise_2d[:, r], eps, None),
            color="gray", lw=0.7, alpha=0.4,
            label="Repeats" if r == 0 else None,
        )
    mean_noise = np.mean(np.clip(noise_2d, eps, None), axis=1)
    mean_freq = np.mean(freq_2d, axis=1)
    ax.semilogy(np.clip(mean_freq, 1e-3, None), mean_noise, color="tab:blue", lw=1.6, label="Mean")
    ax.axvspan(max(remove_min, 1e-3), remove_max, color="tab:red", alpha=0.20,
               label=f"Removed: {remove_min:g}-{remove_max:g} Hz")
    ax.set_xscale("log")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Noise [V/sqrt(Hz)]")
    ax.set_title(f"{variant} | V={voltage_v:.6g} V | carrier removal (stage 1)")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = plots_dir / f"{variant}__vidx_{vidx}__V_{_sanitize_voltage(voltage_v)}__carrier.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _to_3d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected array with 2 or 3 dimensions, got {arr.shape}")
    return arr


def main() -> None:
    args = parse_args()
    if args.remove_max_hz < args.remove_min_hz:
        raise ValueError("--remove-max-hz must be >= --remove-min-hz")

    data = load_mat_dict(args.mat_file)
    exp_data = data["exp_data"]
    if not isinstance(exp_data, dict):
        raise TypeError("exp_data.mat has unexpected structure.")

    all_variants = sorted(exp_data.keys())
    selected_variants = args.variants if args.variants else all_variants
    for variant in selected_variants:
        if variant not in exp_data:
            raise KeyError(f"Unknown variant '{variant}'. Available: {all_variants}")

    header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "freq_idx_raw",
        "freq_hz",
        "noise_v_per_sqrt_hz",
    ]

    rows_written = 0
    rows_removed = 0
    preview_rows: list[list[str]] = []

    writer = None
    file_handle = None
    try:
        if not args.dry_run:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            file_handle = args.output.open("w", newline="", encoding="utf-8")
            writer = csv.writer(file_handle, delimiter=args.delimiter)
            writer.writerow(header)

        for variant in selected_variants:
            variant_data = exp_data[variant]
            voltage = np.asarray(variant_data["Voltage"], dtype=float)
            noise = _to_3d(variant_data["Noise"])
            noise_f = _to_3d(variant_data["Noise_f"])

            if noise.shape != noise_f.shape:
                raise ValueError(
                    f"Shape mismatch for {variant}: Noise{noise.shape} vs Noise_f{noise_f.shape}"
                )
            if noise.shape[1] != len(voltage):
                raise ValueError(
                    f"Voltage axis mismatch for {variant}: "
                    f"len(Voltage)={len(voltage)} vs Noise axis={noise.shape[1]}"
                )

            n_freq, n_voltage, n_repeat = noise.shape
            for vidx in range(n_voltage):
                v = float(voltage[vidx])
                if args.plots_dir is not None and not args.dry_run:
                    _plot_carrier_diagnostic(
                        plots_dir=Path(args.plots_dir),
                        variant=variant,
                        vidx=vidx + 1,
                        voltage_v=v,
                        noise_2d=noise[:, vidx, :],
                        freq_2d=noise_f[:, vidx, :],
                        remove_min=float(args.remove_min_hz),
                        remove_max=float(args.remove_max_hz),
                    )
                for ridx in range(n_repeat):
                    for fidx in range(n_freq):
                        freq_hz = float(noise_f[fidx, vidx, ridx])
                        if args.remove_min_hz <= freq_hz <= args.remove_max_hz:
                            rows_removed += 1
                            continue

                        row = [
                            variant,
                            str(vidx + 1),
                            f"{v:.12g}",
                            str(ridx + 1),
                            str(fidx + 1),
                            f"{freq_hz:.12g}",
                            f"{float(noise[fidx, vidx, ridx]):.12g}",
                        ]
                        rows_written += 1
                        if len(preview_rows) < 5:
                            preview_rows.append(row)
                        if writer is not None:
                            writer.writerow(row)
    finally:
        if file_handle is not None:
            file_handle.close()

    print("Variants:", ", ".join(selected_variants))
    print(
        "Removed frequency band:",
        f"{args.remove_min_hz:g} to {args.remove_max_hz:g} Hz (inclusive)",
    )
    print("Rows written:", rows_written)
    print("Rows removed:", rows_removed)
    if args.dry_run:
        print("Dry-run: no file written")
    else:
        print("Saved:", args.output)

    print("Preview:")
    print(args.delimiter.join(header))
    for row in preview_rows:
        print(args.delimiter.join(row))


if __name__ == "__main__":
    main()
