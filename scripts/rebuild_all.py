#!/usr/bin/env python3
"""End-to-end reproducibility orchestrator.

Runs the full pipeline starting from the training CSVs shipped in
``data/``:

1. Surrogate training (noise, signal, admittance).
2. Per-surrogate analyze + plots.
3. LOD contour with minimum annotation.
3b. LOD measurement-vs-prediction plots
    (consume ``data/experimental/exp_data.mat``).
4. Applications I, II, IIb, III.
5. Learning-curve study + analyzer plots.

Each stage is executed as ``python -m me_sensor.<pkg>.<module>`` so
the orchestrator never imports heavy ML frameworks itself; a failing
stage aborts the run with that stage's exit code.

The raw-to-CSV noise preprocessing (``me_sensor.noise.preprocess``)
is **not** part of this orchestrator: the training CSV
``data/fit_1overf_curves.csv`` is the shipped artefact it would
produce, and the raw ``exp_data.mat`` source is not part of this
repository. Run preprocessing directly if you have the raw file.

Use ``--only`` / ``--skip`` to run a subset of stages.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGE_GROUPS: dict[str, list[str]] = {
    "training": ["noise_train", "signal_train", "admittance_train"],
    "surrogate_plots": ["noise_plot", "signal_plot", "admittance_plot"],
    "lod_estimation": [
        "lod_plot",
        "lod_measurement_error",
        "lod_measurement_vs_prediction",
        "lod_single_bias_plots",
        "lod_analyze_all_ops",
        "lod_analyze_test_preds",
    ],
    "applications": ["app1_global", "app2_constrained", "app3_pareto"],
    "learning": ["learning_study", "learning_study_analyze"],
}


def _expand_groups(names: set[str]) -> set[str]:
    out: set[str] = set()
    for n in names:
        out.update(STAGE_GROUPS.get(n, [n]))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--skip",
        nargs="*",
        default=[],
        metavar="STAGE",
        help=(
            "Stage names to skip, e.g. --skip noise_train signal_train. "
            "Group names are also accepted (see --list-groups)."
        ),
    )
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        metavar="STAGE",
        help=(
            "If given, run only these stages and nothing else. "
            "Group names are also accepted (e.g. --only lod_estimation)."
        ),
    )
    p.add_argument(
        "--list-groups",
        action="store_true",
        help="Print the available stage groups and exit.",
    )
    return p.parse_args()


def run_stage(name: str, argv: Sequence[str], *, env: dict[str, str]) -> None:
    print(f"\n[rebuild_all] ===== {name} =====")
    print(f"[rebuild_all] exec: {' '.join(argv)}")
    t0 = time.perf_counter()
    result = subprocess.run(argv, env=env, cwd=REPO_ROOT)
    dt = time.perf_counter() - t0
    if result.returncode != 0:
        print(
            f"[rebuild_all] stage '{name}' failed with exit {result.returncode} after {dt:.1f}s",
            file=sys.stderr,
        )
        sys.exit(result.returncode)
    print(f"[rebuild_all] stage '{name}' OK in {dt:.1f}s")


def main() -> None:
    args = parse_args()
    if args.list_groups:
        for name, members in STAGE_GROUPS.items():
            print(f"{name}: {', '.join(members)}")
        return
    only = _expand_groups(set(args.only)) if args.only else None
    skip = _expand_groups(set(args.skip))
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(REPO_ROOT / "src"))

    stages: list[tuple[str, list[str]]] = [
        # 1. Surrogate training -- independent, could run in parallel but
        #    kept sequential to keep GPU memory predictable.
        ("noise_train", [sys.executable, "-m", "me_sensor.noise.train"]),
        ("signal_train", [sys.executable, "-m", "me_sensor.signal.train"]),
        ("admittance_train", [sys.executable, "-m", "me_sensor.admittance.train"]),
        # 2. Per-surrogate analyze + plots (depend on the matching *_train).
        ("noise_plot", [sys.executable, "-m", "me_sensor.noise.plot_all"]),
        ("signal_plot", [sys.executable, "-m", "me_sensor.signal.plot_all"]),
        ("admittance_plot", [sys.executable, "-m", "me_sensor.admittance.plot_all"]),
        # 3. LOD minimum optimisation (depends on noise + signal surrogates).
        ("lod_plot", [sys.executable, "-m", "me_sensor.lod.plot"]),
        # 3b. LOD measurement-vs-prediction outputs (need data/experimental/exp_data.mat).
        (
            "lod_measurement_error",
            [sys.executable, "-m", "me_sensor.lod.plot_vs_voltage_error"],
        ),
        (
            "lod_measurement_vs_prediction",
            [sys.executable, "-m", "me_sensor.lod.plot_vs_uex_all_bias"],
        ),
        (
            "lod_single_bias_plots",
            [sys.executable, "-m", "me_sensor.lod.plot_vs_uex_single_bias"],
        ),
        (
            "lod_analyze_all_ops",
            [sys.executable, "-m", "me_sensor.lod.analyze_all_operating_points"],
        ),
        (
            "lod_analyze_test_preds",
            [sys.executable, "-m", "me_sensor.lod.analyze_from_test_predictions"],
        ),
        # 4. Applications (depend on noise + signal surrogates).
        ("app1_global", [sys.executable, "-m", "me_sensor.applications.global_opt"]),
        ("app2_constrained", [sys.executable, "-m", "me_sensor.applications.constrained"]),
        ("app3_pareto", [sys.executable, "-m", "me_sensor.applications.pareto_nsga2"]),
        # 5. Learning-curve study (retrains each surrogate N times; dominates runtime).
        ("learning_study", [sys.executable, "-m", "me_sensor.studies.learning_curve"]),
        ("learning_study_analyze", [sys.executable, "-m", "me_sensor.studies.analyze_all"]),
    ]

    for name, argv in stages:
        if only is not None and name not in only:
            continue
        if name in skip:
            print(f"[rebuild_all] skip '{name}' (per --skip)")
            continue
        run_stage(name, argv, env=env)

    print("\n[rebuild_all] all requested stages completed.")


if __name__ == "__main__":
    main()
