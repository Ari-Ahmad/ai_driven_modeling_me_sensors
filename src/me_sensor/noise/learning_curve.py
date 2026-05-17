"""Data-reduction study driver for the NSD surrogate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from me_sensor.common.repro import seed_torch
from me_sensor.noise.train import (
    DEFAULT_REQUIRED_TEST_FREQ_HZ,
    DEFAULT_REQUIRED_TEST_OPERATING_POINTS_TEXT,
    build_features,
    build_forced_test_mask_from_operating_points,
    build_targets,
    choose_device,
    exclude_variants_from_dataset,
    load_dataset,
    make_splits,
    parse_group_cols,
    parse_hidden_layers,
    parse_operating_points,
    predict_linear,
    regression_metrics,
    save_history_csv,
    split_counts_two,
    train_model,
)

def _default_input_csv() -> Path:
    # Two legacy run-output locations are kept as fallbacks for users still on the older defaults.
    here = Path(__file__).resolve().parent
    candidates = [
        Path("data/fit_1overf_curves.csv"),
        here / "out" / "fit_1overf" / "fit_1overf_curves.csv",
        here / "out" / "fit_1overf_ann_mlp" / "repro_bundle" / "fit_1overf_curves.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def parse_fraction_list(text: str) -> list[float]:
    out: list[float] = []
    for part in [p.strip() for p in str(text).split(",") if p.strip()]:
        x = float(part)
        if not (0.0 < x <= 1.0):
            raise ValueError(f"Invalid fraction '{part}'. Expected 0 < f <= 1.")
        out.append(x)
    if not out:
        raise ValueError("--fractions must contain at least one value.")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Data-reduction / learning-curve study for the NEW fit_1overf MLP noise model. "
            "Uses the same split/feature/target logic as train_fit_1overf_mlp.py."
        )
    )
    p.add_argument("--input-csv", type=Path, default=_default_input_csv())
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/learn_study/noise"),
    )
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--delimiter", type=str, default=";")
    p.add_argument("--target-column", type=str, default="fit_selected_v_per_sqrt_hz")

    p.add_argument("--split-mode", type=str, choices=["row", "group"], default="row")
    p.add_argument("--group-cols", type=str, default="variant,voltage_idx")
    p.add_argument("--train-ratio", type=float, default=0.80)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--exclude-variants", nargs="*", default=None)
    p.add_argument("--test-only-variants", nargs="*", default=None)
    p.add_argument(
        "--required-test-operating-points",
        type=str,
        default=DEFAULT_REQUIRED_TEST_OPERATING_POINTS_TEXT,
    )

    p.add_argument("--fractions", type=str, default="0.05,0.25,0.50,0.75,1.0")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--hidden-layers", type=str, default="256,256,256")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-reduce-factor", type=float, default=0.5)
    p.add_argument("--lr-reduce-patience", type=int, default=10)
    p.add_argument("--lr-reduce-min-lr", type=float, default=1e-6)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min-delta", type=float, default=1e-6)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument(
        "--log-target",
        dest="log_target",
        action="store_true",
        help="Train on log10(target).",
    )
    p.add_argument(
        "--no-log-target",
        dest="log_target",
        action="store_false",
        help="Train on linear target.",
    )
    p.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Enable deterministic behavior.",
    )
    p.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable deterministic behavior.",
    )
    p.set_defaults(log_target=True, deterministic=True)

    p.add_argument(
        "--save-model-per-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save model.pt in each fraction/repeat folder.",
    )
    p.add_argument(
        "--save-test-predictions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save y_pred_test_linear.npy for each fraction/repeat.",
    )

    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config file. Flag values on the CLI win.",
    )
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config key. Repeatable.",
    )

    from me_sensor.common.config import resolve

    return resolve(p)


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2)


def _save_test_predictions_csv(
    path: Path,
    ds,
    idx_test: np.ndarray,
    y_pred_all: np.ndarray,
    delimiter: str,
) -> None:
    eps = 1e-30
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(
            [
                "global_row_index",
                "variant",
                "bias_field_mT",
                "voltage_idx",
                "voltage_v",
                "freq_hz",
                "y_true_v_per_sqrt_hz",
                "y_pred_v_per_sqrt_hz",
                "abs_error",
                "residual_log10",
            ]
        )
        for i in idx_test.tolist():
            y_t = float(ds.target_linear[i])
            y_p = float(y_pred_all[i])
            res_log10 = math.log10(max(y_t, eps)) - math.log10(max(y_p, eps))
            w.writerow(
                [
                    int(i),
                    str(ds.variant[i]),
                    f"{float(ds.bias_field_mt[i]):.12g}",
                    str(ds.voltage_idx[i]),
                    f"{float(ds.voltage_v[i]):.12g}",
                    f"{float(ds.freq_hz[i]):.12g}",
                    f"{y_t:.12g}",
                    f"{y_p:.12g}",
                    f"{abs(y_p - y_t):.12g}",
                    f"{res_log10:.12g}",
                ]
            )


def main() -> None:
    args = parse_args()
    seed_torch(int(args.seed), deterministic=bool(args.deterministic))

    hidden_layers = parse_hidden_layers(args.hidden_layers)
    group_cols = parse_group_cols(args.group_cols)
    fractions = parse_fraction_list(args.fractions)
    required_test_ops = parse_operating_points(args.required_test_operating_points)

    ratios = (float(args.train_ratio), float(args.val_ratio), float(args.test_ratio))
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {sum(ratios):.6g}.")
    if (
        float(args.train_ratio) <= 0.0
        or float(args.val_ratio) <= 0.0
        or float(args.test_ratio) <= 0.0
    ):
        raise ValueError("train-ratio, val-ratio and test-ratio must all be > 0.")
    if required_test_ops and str(args.split_mode) != "row":
        raise ValueError(
            "--required-test-operating-points enforce row-level test rows; use --split-mode row."
        )

    ds = load_dataset(
        csv_path=Path(args.input_csv),
        delimiter=str(args.delimiter),
        target_col=str(args.target_column),
        group_cols=group_cols,
    )
    ds, missing_excluded = exclude_variants_from_dataset(ds, args.exclude_variants)

    forced_test_mask_ops, missing_required_ops = build_forced_test_mask_from_operating_points(
        ds=ds,
        required_ops=required_test_ops,
        required_freq_hz=DEFAULT_REQUIRED_TEST_FREQ_HZ,
    )
    if missing_required_ops:
        missing_text = ", ".join(f"{b:.12g}:{v:.12g}" for b, v in missing_required_ops)
        raise ValueError(
            "Required test operating points not found at "
            f"{DEFAULT_REQUIRED_TEST_FREQ_HZ:.12g} Hz (abs bias mT:voltage V): {missing_text}"
        )

    idx_train_base, idx_val_base, idx_test = make_splits(
        n_rows=len(ds.variant),
        variants=ds.variant.tolist(),
        group_keys=ds.group_keys,
        split_mode=str(args.split_mode),
        ratios=ratios,
        seed=int(args.seed),
        test_only_variants=args.test_only_variants,
        forced_test_mask_extra=forced_test_mask_ops,
    )
    idx_pool = np.unique(np.concatenate([idx_train_base, idx_val_base]).astype(int))

    run_stamp = str(args.run_name).strip() or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.output_root).resolve() / run_stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    np.save(run_dir / "idx_pool.npy", idx_pool.astype(np.int64))
    np.save(run_dir / "idx_test.npy", idx_test.astype(np.int64))
    np.save(run_dir / "idx_train_base.npy", idx_train_base.astype(np.int64))
    np.save(run_dir / "idx_val_base.npy", idx_val_base.astype(np.int64))

    meta = {
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "input_csv": str(Path(args.input_csv).resolve()),
        "rows_total": int(len(ds.variant)),
        "rows_pool_non_test": int(len(idx_pool)),
        "rows_test_fixed": int(len(idx_test)),
        "forced_test_rows_count": int(np.count_nonzero(forced_test_mask_ops)),
        "required_test_ops_absbias_voltage": [(float(b), float(v)) for b, v in required_test_ops],
        "required_test_freq_hz": float(DEFAULT_REQUIRED_TEST_FREQ_HZ),
        "missing_excluded_variants": missing_excluded,
        "args": vars(args),
        "features": ["bias_field_mT", "voltage_v", "freq_hz"],
    }
    _save_json(run_dir / "learning_curve_meta.json", meta)

    print("Run dir:", run_dir)
    print("Device:", choose_device(str(args.device)))
    print("Rows total/pool/test:", f"{len(ds.variant)}/{len(idx_pool)}/{len(idx_test)}")
    if required_test_ops:
        print(
            f"Required test operating points at {DEFAULT_REQUIRED_TEST_FREQ_HZ:.12g} Hz:",
            ", ".join(f"{b:.12g}:{v:.12g}" for b, v in required_test_ops),
        )

    rows: list[dict[str, Any]] = []
    raw_csv = run_dir / "results_raw.csv"
    device = choose_device(str(args.device))

    train_val_ratio = (float(args.train_ratio), float(args.val_ratio))

    for frac in fractions:
        pct = int(round(float(frac) * 100.0))
        frac_dir = run_dir / f"fraction_{pct:03d}pc"
        frac_dir.mkdir(parents=True, exist_ok=True)

        n_subset = int(math.floor(float(frac) * len(idx_pool)))
        if n_subset < 2:
            print(f"[WARN] fraction={frac:.4g} -> subset={n_subset} too small, skipping.")
            continue

        for rep in range(int(args.repeats)):
            rep_name = f"fraction{pct:03d}_repeat{rep:02d}"
            rep_dir = frac_dir / rep_name
            rep_dir.mkdir(parents=True, exist_ok=True)

            rng = np.random.default_rng(int(args.seed) + int(pct) * 1000 + int(rep))
            idx_subset = rng.choice(idx_pool, size=n_subset, replace=False).astype(int)
            rng.shuffle(idx_subset)

            n_tr, n_va = split_counts_two(len(idx_subset), train_val_ratio)
            idx_train = np.sort(idx_subset[:n_tr])
            idx_val = np.sort(idx_subset[n_tr : n_tr + n_va])

            t0 = time.perf_counter()

            x_all, x_mean, x_std = build_features(ds=ds, idx_train=idx_train)
            y_all_norm, y_mean, y_std = build_targets(
                y_linear=ds.target_linear,
                idx_train=idx_train,
                log_target=bool(args.log_target),
            )

            model, history, best_epoch = train_model(
                x_train=x_all[idx_train],
                y_train=y_all_norm[idx_train],
                x_val=x_all[idx_val],
                y_val=y_all_norm[idx_val],
                in_dim=x_all.shape[1],
                hidden_layers=hidden_layers,
                batch_size=int(args.batch_size),
                epochs=int(args.epochs),
                lr=float(args.lr),
                lr_reduce_factor=float(args.lr_reduce_factor),
                lr_reduce_patience=int(args.lr_reduce_patience),
                lr_reduce_min_lr=float(args.lr_reduce_min_lr),
                patience=int(args.patience),
                min_delta=float(args.min_delta),
                log_every=int(args.log_every),
                device=device,
                seed=int(args.seed) + int(pct) + int(rep),
            )

            y_pred_all = predict_linear(
                model=model,
                x=x_all,
                y_mean=float(y_mean),
                y_std=float(y_std),
                log_target=bool(args.log_target),
                device=device,
                batch_size=int(args.batch_size),
            )

            m_train = regression_metrics(ds.target_linear[idx_train], y_pred_all[idx_train])
            m_val = regression_metrics(ds.target_linear[idx_val], y_pred_all[idx_val])
            m_test = regression_metrics(ds.target_linear[idx_test], y_pred_all[idx_test])

            elapsed = float(time.perf_counter() - t0)
            best_val_mse = float(np.min(history["val_mse"])) if history["val_mse"] else float("nan")

            row = {
                "train_fraction": float(frac),
                "train_fraction_percent": float(pct),
                "repeat": int(rep),
                "subset_size_non_test": int(n_subset),
                "n_train": int(len(idx_train)),
                "n_val": int(len(idx_val)),
                "n_test_fixed": int(len(idx_test)),
                "best_epoch": int(best_epoch),
                "best_val_mse": best_val_mse,
                "runtime_s": elapsed,
                "train_rmse": float(m_train["rmse"]),
                "train_nrmse_percent": float(m_train["nrmse_percent"]),
                "train_r2_linear": float(m_train["r2"]),
                "train_r2_log10": float(m_train["r2_log10"]),
                "val_rmse": float(m_val["rmse"]),
                "val_nrmse_percent": float(m_val["nrmse_percent"]),
                "val_r2_linear": float(m_val["r2"]),
                "val_r2_log10": float(m_val["r2_log10"]),
                "test_rmse": float(m_test["rmse"]),
                "test_nrmse_percent": float(m_test["nrmse_percent"]),
                "test_r2_linear": float(m_test["r2"]),
                "test_r2_log10": float(m_test["r2_log10"]),
                "run_dir": str(rep_dir),
            }
            rows.append(row)

            pd.DataFrame(rows).to_csv(raw_csv, index=False)

            save_history_csv(rep_dir / "training_history.csv", history)
            np.save(rep_dir / "idx_train.npy", idx_train.astype(np.int64))
            np.save(rep_dir / "idx_val.npy", idx_val.astype(np.int64))
            if bool(args.save_test_predictions):
                np.save(rep_dir / "y_pred_test_linear.npy", y_pred_all[idx_test].astype(np.float64))
            _save_test_predictions_csv(
                path=rep_dir / "test_predictions.csv",
                ds=ds,
                idx_test=idx_test,
                y_pred_all=y_pred_all,
                delimiter=str(args.delimiter),
            )

            per_run_metrics = {
                "fraction": float(frac),
                "fraction_percent": int(pct),
                "repeat": int(rep),
                "subset_size_non_test": int(n_subset),
                "n_train": int(len(idx_train)),
                "n_val": int(len(idx_val)),
                "n_test_fixed": int(len(idx_test)),
                "best_epoch": int(best_epoch),
                "best_val_mse": best_val_mse,
                "runtime_s": elapsed,
                "metrics": {"train": m_train, "val": m_val, "test": m_test},
                "normalization": {
                    "x_mean": x_mean.tolist(),
                    "x_std": x_std.tolist(),
                    "y_mean": float(y_mean),
                    "y_std": float(y_std),
                },
                "paths": {"run_dir": str(rep_dir)},
            }

            if bool(args.save_model_per_run):
                model_path = rep_dir / "model.pt"
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "feature_columns": ["bias_field_mT", "voltage_v", "freq_hz"],
                        "x_mean": x_mean.tolist(),
                        "x_std": x_std.tolist(),
                        "y_mean": float(y_mean),
                        "y_std": float(y_std),
                        "hidden_layers": hidden_layers,
                        "log_target": bool(args.log_target),
                    },
                    model_path,
                )
                per_run_metrics["paths"]["model"] = str(model_path)

            _save_json(rep_dir / "metrics.json", per_run_metrics)

            print(
                f"[DONE] frac={pct:3d}% rep={rep:02d} | "
                f"test nRMSE={m_test['nrmse_percent']:.3f}% | "
                f"test R2={m_test['r2']:.4f} | time={elapsed:.1f}s"
            )

    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        raise RuntimeError("No study runs completed. Check fractions/repeats and split settings.")

    summary = (
        raw_df.groupby("train_fraction_percent", as_index=False)
        .agg(
            n_runs=("repeat", "count"),
            n_train_mean=("n_train", "mean"),
            n_val_mean=("n_val", "mean"),
            test_nrmse_percent_mean=("test_nrmse_percent", "mean"),
            test_nrmse_percent_std=("test_nrmse_percent", "std"),
            test_r2_linear_mean=("test_r2_linear", "mean"),
            test_r2_linear_std=("test_r2_linear", "std"),
            test_r2_log10_mean=("test_r2_log10", "mean"),
            test_r2_log10_std=("test_r2_log10", "std"),
            runtime_s_mean=("runtime_s", "mean"),
        )
        .sort_values("train_fraction_percent")
        .reset_index(drop=True)
    )
    summary.to_csv(run_dir / "results_summary_by_fraction.csv", index=False)

    # Plot generation is intentionally not done here; the dedicated
    # ``me_sensor.noise.learning_curve_analyzer`` reads results_raw.csv
    # and writes the publication-quality figures under publication_figures/.

    print("Saved:", run_dir / "results_raw.csv")
    print("Saved:", run_dir / "results_summary_by_fraction.csv")


if __name__ == "__main__":
    main()
