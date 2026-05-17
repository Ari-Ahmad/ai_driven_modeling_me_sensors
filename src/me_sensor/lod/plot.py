#!/usr/bin/env python3
"""LOD optimisation CLI driver.

Computes ``LOD [nT/sqrt(Hz)] = noise[V/sqrt(Hz)] * B_ac[T] / |signal[V]| * 1e9``
at a fixed frequency (default 5 Hz), minimises over (bias, voltage), and
writes ``lod_optimum_torch.json``. The numerical primitives live in
``me_sensor.lod.estimator`` -- this module is the argparse + IO shell.

Re-exports every public estimator symbol so legacy
``import me_sensor.lod.plot as lod_models`` call sites keep working.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from me_sensor.lod.estimator import (  # noqa: F401  (public re-exports)
    DEFAULT_OLD_SIGNAL_MODEL_NAME,
    DEFAULT_OLD_SIGNAL_SCALER_X,
    DEFAULT_OLD_SIGNAL_SCALER_Y,
    MLP,
    KerasSignalRegressor,
    RegressorLike,
    TorchRegressor,
    _default_noise_ckpt,
    _default_old_signal_runs_root,
    _default_out_dir,
    _transform_bias,
    choose_device,
    evaluate_lod_grid,
    load_old_signal_keras_regressor,
    load_regressor,
    lod_from_signal_noise,
    optimize_operating_point,
    resolve_old_signal_single_run_dir,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "LOD optimization and contour maps using new NSD PyTorch checkpoint "
            "and (by default) old AI-2026 signal Keras model."
        )
    )
    p.add_argument(
        "--config", type=Path, default=None, help="YAML config file. Flag values on the CLI win."
    )
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config key. Repeatable (e.g. --override de-seed=99).",
    )
    p.add_argument("--noise-ckpt", type=Path, default=_default_noise_ckpt())
    p.add_argument(
        "--signal-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional PyTorch signal checkpoint override. If omitted, the old AI-2026 "
            "Keras signal model is auto-selected."
        ),
    )
    p.add_argument(
        "--signal-runs-root",
        type=Path,
        default=_default_old_signal_runs_root(),
        help="Root searched recursively for AI-2026 signal runs (default: outputs/signal).",
    )
    p.add_argument(
        "--signal-run-name",
        type=str,
        default=None,
        help="Optional fixed AI-2026 signal run folder name (e.g. run_20260227_140454_seed42).",
    )
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())

    p.add_argument("--f-noise-hz", type=float, default=5.0)
    p.add_argument(
        "--b-ac-t", type=float, default=500e-9, help="AC magnetic field amplitude in Tesla."
    )
    p.add_argument("--eps", type=float, default=1e-15)
    p.add_argument(
        "--noise-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="neg_abs",
        help="How bias values are transformed before noise model inference.",
    )
    p.add_argument(
        "--signal-bias-mode",
        type=str,
        choices=["as_is", "abs", "neg_abs"],
        default="abs",
        help="How bias values are transformed before signal model inference.",
    )

    p.add_argument("--bias-min", type=float, default=0.075)
    p.add_argument("--bias-max", type=float, default=0.175)
    p.add_argument("--volt-min", type=float, default=0.005)
    p.add_argument("--volt-max", type=float, default=0.45)

    p.add_argument("--de-popsize", type=int, default=15)
    p.add_argument("--de-maxiter", type=int, default=200)
    p.add_argument("--de-seed", type=int, default=1234)
    p.add_argument("--no-polish", action="store_true")

    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=4096)
    return p


def parse_args() -> argparse.Namespace:
    from me_sensor.common.config import resolve

    return resolve(_build_parser())


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    noise_reg = load_regressor(Path(args.noise_ckpt), device=device)
    if args.signal_ckpt is not None:
        signal_reg = load_regressor(Path(args.signal_ckpt), device=device)
        args._signal_artifacts = {
            "source": "torch_checkpoint",
            "checkpoint": str(Path(args.signal_ckpt).resolve()),
        }
    else:
        signal_reg, signal_info = load_old_signal_keras_regressor(
            runs_root=Path(args.signal_runs_root),
            run_name=args.signal_run_name,
        )
        args._signal_artifacts = signal_info

    result = optimize_operating_point(noise_reg=noise_reg, signal_reg=signal_reg, args=args)
    out_json = out_dir / "lod_optimum_torch.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    b_opt = float(result["b_opt_final_mT"])
    v_opt = float(result["v_opt_final_V"])

    print(f"[INFO] device: {device}")
    print(f"[INFO] noise_ckpt: {Path(args.noise_ckpt).resolve()}")
    print(f"[INFO] noise_bias_mode: {args.noise_bias_mode}")
    print(f"[INFO] signal_bias_mode: {args.signal_bias_mode}")
    signal_source = result.get("signal_artifacts", {}).get("source", "unknown")
    print(f"[INFO] signal_source: {signal_source}")
    if signal_source == "torch_checkpoint":
        print(f"[INFO] signal_ckpt: {result['signal_artifacts'].get('checkpoint')}")
    else:
        print(f"[INFO] signal_run_dir: {result['signal_artifacts'].get('run_dir')}")
        print(f"[INFO] signal_model: {result['signal_artifacts'].get('model_path')}")
    print(f"[INFO] wrote: {out_json}")
    print(
        "[OK] optimum: "
        f"bias={b_opt:.6f} mT, voltage={v_opt:.6f} V, "
        f"LOD={float(result['lod_opt_final_nT_per_sqrtHz']):.6g} nT/sqrt(Hz)"
    )


if __name__ == "__main__":
    main()
