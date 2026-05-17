"""Run all learning-curve analyzer scripts in sequence.

Thin orchestrator that invokes the per-surrogate learning-curve
analyzer after ``me_sensor.studies.learning_curve`` has produced the
raw learning-curve outputs:

1. ``me_sensor.admittance.learning_curve_analyzer``
2. ``me_sensor.signal.learning_curve_analyzer``
3. ``me_sensor.noise.learning_curve_analyzer``

Each step uses its own auto-discovery defaults for the learning-curve
run directory.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

_STAGES = (
    "me_sensor.admittance.learning_curve_analyzer",
    "me_sensor.signal.learning_curve_analyzer",
    "me_sensor.noise.learning_curve_analyzer",
)


def _run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise SystemExit(rc)


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    ).parse_args()
    for module in _STAGES:
        _run([sys.executable, "-m", module])
    print("All learning-curve analyzer scripts completed.")


if __name__ == "__main__":
    main()
