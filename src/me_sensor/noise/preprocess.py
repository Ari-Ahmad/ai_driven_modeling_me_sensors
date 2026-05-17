#!/usr/bin/env python3
"""Top-level orchestrator for the noise-preprocessing chain (stages 01-04 + 1/f fit)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class StepResult:
    name: str
    command: list[str]
    returncode: int
    log_file: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end preprocessing pipeline for NSD data: raw export -> carrier removal -> "
            "systematic artifact removal -> multiline-v2 cleanup -> 1/f fitting. "
            "Produces fit_1overf_curves.csv for training."
        )
    )
    parser.add_argument(
        "--mat-file",
        type=Path,
        default=Path("data/experimental/exp_data.mat"),
        help="Path to exp_data.mat.",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="CSV delimiter for all stages.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/noise/preprocessing"),
        help="Root output directory for full preprocessing runs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run folder name (default: timestamp).",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variants (e.g. exp_data_01 exp_data_015).",
    )
    parser.add_argument(
        "--voltages",
        nargs="*",
        type=float,
        default=None,
        help="Optional subset of voltages [V] for stages that support it.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="DPI passed to fit plot generation.",
    )
    parser.add_argument(
        "--skip-raw-export",
        action="store_true",
        help="Skip optional raw export CSV stage.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _extend_opt_list(cmd: list[str], flag: str, values: Sequence[str] | None) -> None:
    if values:
        cmd.append(flag)
        cmd.extend(str(v) for v in values)


def run_step(name: str, cmd: Sequence[str], workdir: Path, log_dir: Path) -> StepResult:
    log_path = log_dir / f"{name}.log"
    proc = subprocess.run(
        list(cmd),
        cwd=str(workdir),
        text=True,
        capture_output=True,
        check=False,
    )
    log_text = (
        f"$ {' '.join(cmd)}\n\n"
        f"[returncode] {proc.returncode}\n\n"
        f"[stdout]\n{proc.stdout}\n\n"
        f"[stderr]\n{proc.stderr}\n"
    )
    _write_text(log_path, log_text)
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{name}' failed with code {proc.returncode}. See {log_path}")
    return StepResult(
        name=name,
        command=list(cmd),
        returncode=proc.returncode,
        log_file=str(log_path),
    )


def main() -> None:
    args = parse_args()
    here = Path(__file__).resolve().parent
    py = sys.executable

    args.mat_file = Path(args.mat_file).resolve()
    args.output_root = Path(args.output_root).resolve()

    run_id = args.run_name if args.run_name else datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.output_root) / run_id
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    stage_raw = run_dir / "00_raw_export"
    stage_carrier = run_dir / "01_carrier_removed"
    stage_systematic = run_dir / "02_systematic_artifact"
    stage_multiline = run_dir / "03_multiline_v2"
    stage_fit = run_dir / "04_fit_1overf"
    for d in (stage_raw, stage_carrier, stage_systematic, stage_multiline, stage_fit):
        d.mkdir(parents=True, exist_ok=True)

    raw_csv = stage_raw / "noise_spectra_all_variants.csv"
    carrier_csv = stage_carrier / "noise_spectra_cleaned_no_carrier_0_to_1_hz.csv"
    systematic_csv = (
        stage_systematic / "noise_spectra_cleaned_no_carrier_and_systematic_artifact_removed.csv"
    )
    systematic_audit_csv = stage_systematic / "noise_spectra_systematic_artifact_audit.csv"
    multiline_csv = stage_multiline / "noise_spectra_cleaned_v2_multiline_removed.csv"
    multiline_peak_audit_csv = stage_multiline / "noise_spectra_v2_peak_audit.csv"
    multiline_line_library_csv = stage_multiline / "noise_spectra_v2_line_library.csv"
    multiline_summary_csv = stage_multiline / "noise_spectra_v2_summary.csv"
    multiline_metadata_json = stage_multiline / "noise_spectra_v2_metadata.json"
    fit_output_dir = stage_fit / "fit_output"
    fit_output_dir.mkdir(parents=True, exist_ok=True)
    fit_curves_csv = fit_output_dir / "fit_1overf_curves.csv"
    fit_summary_csv = fit_output_dir / "fit_1overf_summary.csv"

    steps: list[StepResult] = []

    if not args.skip_raw_export:
        cmd_export = [
            py,
            "-m",
            "me_sensor.noise.preprocess_export",
            "--mat-file",
            str(args.mat_file),
            "--output",
            str(raw_csv),
            "--delimiter",
            str(args.delimiter),
        ]
        _extend_opt_list(cmd_export, "--variants", args.variants)
        steps.append(run_step("01_export_raw", cmd_export, workdir=here, log_dir=logs_dir))

    cmd_carrier = [
        py,
        "-m",
        "me_sensor.noise.preprocess_carrier_peak",
        "--mat-file",
        str(args.mat_file),
        "--output",
        str(carrier_csv),
        "--delimiter",
        str(args.delimiter),
        "--plots-dir",
        str(stage_carrier / "plots"),
    ]
    _extend_opt_list(cmd_carrier, "--variants", args.variants)
    steps.append(run_step("02_remove_carrier", cmd_carrier, workdir=here, log_dir=logs_dir))

    cmd_systematic = [
        py,
        "-m",
        "me_sensor.noise.preprocess_systematic_peak",
        "--input-csv",
        str(carrier_csv),
        "--output-csv",
        str(systematic_csv),
        "--audit-csv",
        str(systematic_audit_csv),
        "--delimiter",
        str(args.delimiter),
        "--plots-dir",
        str(stage_systematic / "plots"),
    ]
    _extend_opt_list(cmd_systematic, "--variants", args.variants)
    steps.append(run_step("03_remove_systematic", cmd_systematic, workdir=here, log_dir=logs_dir))

    cmd_multiline = [
        py,
        "-m",
        "me_sensor.noise.preprocess_multiline_artifacts",
        "--input-csv",
        str(systematic_csv),
        "--output-csv",
        str(multiline_csv),
        "--peak-audit-csv",
        str(multiline_peak_audit_csv),
        "--line-library-csv",
        str(multiline_line_library_csv),
        "--summary-csv",
        str(multiline_summary_csv),
        "--metadata-json",
        str(multiline_metadata_json),
        "--delimiter",
        str(args.delimiter),
        "--plots-dir",
        str(stage_multiline / "plots"),
    ]
    _extend_opt_list(cmd_multiline, "--variants", args.variants)
    if args.voltages:
        _extend_opt_list(cmd_multiline, "--voltages", [f"{v:.12g}" for v in args.voltages])
    steps.append(run_step("04_remove_multiline_v2", cmd_multiline, workdir=here, log_dir=logs_dir))

    cmd_fit = [
        py,
        "-m",
        "me_sensor.noise.fit_1overf",
        "--input-csv",
        str(multiline_csv),
        "--output-dir",
        str(fit_output_dir),
        "--delimiter",
        str(args.delimiter),
        "--fit-column",
        "noise_despiked_v_per_sqrt_hz",
        "--dpi",
        str(int(args.dpi)),
    ]
    _extend_opt_list(cmd_fit, "--variants", args.variants)
    if args.voltages:
        _extend_opt_list(cmd_fit, "--voltages", [f"{v:.12g}" for v in args.voltages])
    steps.append(run_step("05_fit_1overf", cmd_fit, workdir=here, log_dir=logs_dir))

    manifest = {
        "created": datetime.now().isoformat(),
        "run_id": run_id,
        "inputs": {
            "mat_file": str(args.mat_file),
            "delimiter": str(args.delimiter),
            "variants": args.variants,
            "voltages": args.voltages,
            "skip_raw_export": bool(args.skip_raw_export),
        },
        "steps": [
            {
                "name": s.name,
                "command": s.command,
                "returncode": s.returncode,
                "log_file": s.log_file,
            }
            for s in steps
        ],
        "artifacts": {
            "raw_export_csv": str(raw_csv) if not args.skip_raw_export else "",
            "carrier_removed_csv": str(carrier_csv),
            "systematic_removed_csv": str(systematic_csv),
            "systematic_audit_csv": str(systematic_audit_csv),
            "multiline_v2_csv": str(multiline_csv),
            "multiline_v2_peak_audit_csv": str(multiline_peak_audit_csv),
            "multiline_v2_line_library_csv": str(multiline_line_library_csv),
            "multiline_v2_summary_csv": str(multiline_summary_csv),
            "multiline_v2_metadata_json": str(multiline_metadata_json),
            "fit_output_dir": str(fit_output_dir),
            "fit_summary_csv": str(fit_summary_csv),
            "fit_curves_csv_for_training": str(fit_curves_csv),
        },
    }
    manifest_path = run_dir / "manifest.json"
    _write_text(manifest_path, json.dumps(manifest, indent=2))

    readme = (
        "# Preprocessing of NSD Data\n\n"
        "This run contains the full preprocessing pipeline from raw `exp_data.mat` "
        "to the final training CSV.\n\n"
        "## Pipeline order\n\n"
        "1. Raw export (optional)\n"
        "2. Carrier peak removal (0-1 Hz)\n"
        "3. Systematic artifact removal\n"
        "4. Multiline artifact removal v2\n"
        "5. 1/f fitting (fit column: `noise_despiked_v_per_sqrt_hz`)\n\n"
        "## Training CSV\n\n"
        f"- `{fit_curves_csv}`\n\n"
        "## Logs and metadata\n\n"
        f"- Logs: `{logs_dir}`\n"
        f"- Manifest: `{manifest_path}`\n"
    )
    _write_text(run_dir / "README.md", readme)

    print("Pipeline completed.")
    print("Run directory:", run_dir.resolve())
    print("Training CSV:", fit_curves_csv.resolve())
    print("Manifest:", manifest_path.resolve())


if __name__ == "__main__":
    main()
