"""Run all admittance analyze + plot scripts in sequence.

Thin orchestrator over the per-script CLIs:

1. ``me_sensor.admittance.analyze`` -- curve-level metrics, parity tables.
2. ``me_sensor.admittance.plot_parity`` -- parity figures.
3. ``me_sensor.admittance.plot_nrmse`` -- nRMSE distribution figures.
4. ``me_sensor.admittance.plot_examples`` -- per-curve example figures.
5. ``me_sensor.admittance.plot_loss_curve`` -- training-history figure.

Each step is invoked via ``python -m`` so a crash surfaces per-stage
rather than tearing down the whole orchestrator. When ``--run-dir`` is
omitted, each underlying script auto-discovers the latest run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_STAGES = (
    "me_sensor.admittance.analyze",
    "me_sensor.admittance.plot_parity",
    "me_sensor.admittance.plot_nrmse",
    "me_sensor.admittance.plot_examples",
    "me_sensor.admittance.plot_loss_curve",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory to analyze. If omitted, each sub-script auto-discovers.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/admittance"),
        help="Surrogate output root (contains checkpoints/ and figures/).",
    )
    return p.parse_args()


def _run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise SystemExit(rc)


def main() -> None:
    args = parse_args()
    extra: list[str] = []
    if args.run_dir is not None:
        extra += ["--run-dir", str(Path(args.run_dir).resolve())]

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    figures_session = (args.output_dir / "figures" / ts).resolve()
    figures_session.mkdir(parents=True, exist_ok=True)
    extra += ["--figures-dir", str(figures_session), "--output-dir", str(args.output_dir.resolve())]

    for module in _STAGES:
        _run([sys.executable, "-m", module, *extra])

    print(f"All admittance analyze + plot scripts completed -> {figures_session}")


if __name__ == "__main__":
    main()
