"""Run all noise analyze + plot scripts in sequence.

Mirrors the signal/admittance orchestrators: creates one figures session
under ``<output-dir>/figures/<ts>/`` and forwards the resolved checkpoint
dir plus per-plot output subfolders to each underlying CLI.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from me_sensor.noise.plot_common import pick_run_dir

_STAGES: tuple[tuple[str, str], ...] = (
    ("me_sensor.noise.plot_parity", "parity"),
    ("me_sensor.noise.plot_nrmse", "nrmse"),
    ("me_sensor.noise.plot_heatmap", "heatmap"),
    ("me_sensor.noise.plot_examples", "examples"),
    ("me_sensor.noise.plot_contour", "contour"),
    ("me_sensor.noise.plot_loss_curve", "loss"),
    ("me_sensor.noise.plot_worst_curves", "worst"),
)

_SPLIT_AWARE_MODULES = {
    "me_sensor.noise.plot_parity",
    "me_sensor.noise.plot_nrmse",
    "me_sensor.noise.plot_examples",
    "me_sensor.noise.plot_worst_curves",
}

_DELIMITER_AWARE_MODULES = {
    "me_sensor.noise.plot_parity",
    "me_sensor.noise.plot_nrmse",
    "me_sensor.noise.plot_heatmap",
    "me_sensor.noise.plot_examples",
    "me_sensor.noise.plot_worst_curves",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run all plot scripts for the noise surrogate training outputs."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/noise"),
        help="Surrogate output root (contains checkpoints/ and figures/).",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run dir. Default: latest under <output-dir>/checkpoints/.",
    )
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--pred-delimiter", type=str, default=";")
    return p.parse_args()


def _run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()

    if args.run_dir is not None:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = pick_run_dir(output_dir)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    figures_session = (output_dir / "figures" / ts).resolve()
    figures_session.mkdir(parents=True, exist_ok=True)

    for module, subfolder in _STAGES:
        out_dir = figures_session / subfolder
        cmd = [
            sys.executable,
            "-m",
            module,
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(out_dir),
        ]
        if module in _SPLIT_AWARE_MODULES:
            cmd += ["--split", str(args.split)]
        if module in _DELIMITER_AWARE_MODULES:
            cmd += ["--pred-delimiter", str(args.pred_delimiter)]
        _run(cmd)

    print(f"All noise plot scripts completed -> {figures_session}")


if __name__ == "__main__":
    main()
