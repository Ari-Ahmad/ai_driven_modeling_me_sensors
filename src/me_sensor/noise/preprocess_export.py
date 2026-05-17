"""Stage 01: unpack the MATLAB measurement archive into a long-form CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from me_sensor.common.mat_io import load_mat_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export noise spectra from exp_data.mat to a single CSV."
    )
    parser.add_argument(
        "--mat-file",
        type=Path,
        default=Path("data/experimental/exp_data.mat"),
        help="Path to exp_data.mat",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/noise/csv/noise_spectra_all_variants.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="CSV delimiter, e.g. ';' or ','",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variants (default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print summary; do not write output file.",
    )
    return parser.parse_args()


def _normalize_noise_shape(arr: np.ndarray) -> np.ndarray:
    """Ensure shape is (n_freq, n_voltage, n_repeat)."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")
    return arr


def main() -> None:
    args = parse_args()

    data = load_mat_dict(args.mat_file)
    exp_data = data["exp_data"]
    if not isinstance(exp_data, dict):
        raise TypeError("exp_data.mat has unexpected structure: expected struct with variants.")

    all_variants = sorted(exp_data.keys())
    selected_variants = args.variants if args.variants else all_variants

    for variant in selected_variants:
        if variant not in exp_data:
            raise KeyError(f"Variant '{variant}' not found. Available: {all_variants}")

    header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "freq_idx",
        "freq_hz",
        "noise_v_per_sqrt_hz",
        "noise_mean_v_per_sqrt_hz",
    ]

    total_rows = 0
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
            noise = _normalize_noise_shape(variant_data["Noise"])
            noise_f = _normalize_noise_shape(variant_data["Noise_f"])

            if noise.shape != noise_f.shape:
                raise ValueError(
                    f"Shape mismatch in {variant}: Noise{noise.shape} vs Noise_f{noise_f.shape}"
                )
            if noise.shape[1] != len(voltage):
                raise ValueError(
                    f"Voltage length mismatch in {variant}: "
                    f"{len(voltage)} vs Noise voltage axis {noise.shape[1]}"
                )

            noise_mean = np.mean(noise, axis=2)
            n_freq, n_voltage, n_repeat = noise.shape

            for vidx in range(n_voltage):
                v = float(voltage[vidx])
                for ridx in range(n_repeat):
                    for fidx in range(n_freq):
                        row = [
                            variant,
                            str(vidx + 1),
                            f"{v:.12g}",
                            str(ridx + 1),
                            str(fidx + 1),
                            f"{float(noise_f[fidx, vidx, ridx]):.12g}",
                            f"{float(noise[fidx, vidx, ridx]):.12g}",
                            f"{float(noise_mean[fidx, vidx]):.12g}",
                        ]
                        total_rows += 1
                        if len(preview_rows) < 5:
                            preview_rows.append(row)
                        if writer is not None:
                            writer.writerow(row)
    finally:
        if file_handle is not None:
            file_handle.close()

    print("Variants:", ", ".join(selected_variants))
    print("Rows:", total_rows)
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
