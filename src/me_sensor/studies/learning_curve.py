"""Cross-surrogate learning-curve dispatcher (paper section IV.D).

Each surrogate runner is launched as a separate subprocess (``python -m ...``);
this keeps the TF/Keras admittance + signal runners isolated from the PyTorch
noise runner so neither framework's CUDA / plugin init contaminates the other.
Per-surrogate ``--<surrogate>-config`` and ``--<surrogate>-extra`` flags are
forwarded verbatim -- the dispatcher does not rewrite them.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_ADMITTANCE_CONFIG = Path("configs/studies/datareduction_admittance.yaml")
DEFAULT_SIGNAL_CONFIG = Path("configs/studies/datareduction_signal.yaml")
DEFAULT_NOISE_CONFIG = Path("configs/studies/datareduction_noise.yaml")

SURROGATES = ("admittance", "signal", "noise")

_MODULE_FOR = {
    "admittance": "me_sensor.admittance.learning_curve",
    "signal": "me_sensor.signal.learning_curve",
    "noise": "me_sensor.noise.learning_curve",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="me_sensor.studies.learning_curve",
        description=(
            "Run the learning-curve study across all three surrogates. "
            "Each surrogate is launched as a separate subprocess to keep "
            "TensorFlow (admittance, signal) and PyTorch (noise) isolated."
        ),
    )

    p.add_argument(
        "--surrogate",
        action="append",
        default=None,
        choices=("all",) + SURROGATES,
        help=(
            "Which surrogate(s) to run. Repeat the flag to run several, "
            "or pass 'all' (default when omitted) to run all three."
        ),
    )

    p.add_argument(
        "--admittance-config",
        type=Path,
        default=DEFAULT_ADMITTANCE_CONFIG,
        help=f"YAML preset forwarded to the admittance runner "
        f"(default: {DEFAULT_ADMITTANCE_CONFIG}).",
    )
    p.add_argument(
        "--signal-config",
        type=Path,
        default=DEFAULT_SIGNAL_CONFIG,
        help=f"YAML preset forwarded to the signal runner (default: {DEFAULT_SIGNAL_CONFIG}).",
    )
    p.add_argument(
        "--noise-config",
        type=Path,
        default=DEFAULT_NOISE_CONFIG,
        help=f"YAML preset forwarded to the noise runner (default: {DEFAULT_NOISE_CONFIG}).",
    )

    p.add_argument(
        "--admittance-extra",
        type=str,
        default="",
        help="Extra CLI args forwarded verbatim to the admittance runner "
        "(quoted string, shell-split).",
    )
    p.add_argument(
        "--signal-extra",
        type=str,
        default="",
        help="Extra CLI args forwarded verbatim to the signal runner.",
    )
    p.add_argument(
        "--noise-extra",
        type=str,
        default="",
        help="Extra CLI args forwarded verbatim to the noise runner.",
    )

    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print each child command without launching it.",
    )
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep dispatching subsequent surrogates after one fails.",
    )

    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config file for the dispatcher itself.",
    )
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a dispatcher config key. Repeatable.",
    )

    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from me_sensor.common.config import resolve

    return resolve(_build_parser(), argv)


def _resolve_surrogate_list(selected: list[str] | None) -> list[str]:
    if not selected:
        return list(SURROGATES)
    if "all" in selected:
        return list(SURROGATES)
    seen = []
    for s in selected:
        if s not in seen:
            seen.append(s)
    return seen


def _build_child_cmd(surrogate: str, args: argparse.Namespace) -> list[str]:
    module = _MODULE_FOR[surrogate]
    cfg = getattr(args, f"{surrogate}_config")
    extra = shlex.split(getattr(args, f"{surrogate}_extra") or "")
    cmd = [sys.executable, "-m", module, "--config", str(cfg), *extra]
    return cmd


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    targets = _resolve_surrogate_list(args.surrogate)

    print(f"[studies.learning_curve] dispatching: {', '.join(targets)}", flush=True)
    failed: list[str] = []
    for surrogate in targets:
        cmd = _build_child_cmd(surrogate, args)
        printable = " ".join(shlex.quote(tok) for tok in cmd)
        print(f"\n[studies.learning_curve] >>> {surrogate}\n    {printable}", flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(cmd)
        if rc != 0:
            failed.append(f"{surrogate} (exit {rc})")
            if not args.continue_on_error:
                print(
                    f"[studies.learning_curve] {surrogate} failed with "
                    f"exit code {rc}; aborting (pass --continue-on-error "
                    f"to keep going).",
                    flush=True,
                )
                return rc

    if failed:
        print(f"\n[studies.learning_curve] FAILED: {'; '.join(failed)}", flush=True)
        return 1
    print("\n[studies.learning_curve] all surrogates finished OK.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
