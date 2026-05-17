"""Example-curve overlays at selected nRMSE percentiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import (
    compute_curve_level_table,
    default_output_root,
    default_run_dir,
    load_split_predictions,
    make_output_dir,
    parse_float_list,
)

apply_illustrator_style()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Example curves plot for train_fit_1overf_mlp.")
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument("--predictions-csv", type=Path, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--pred-delimiter", type=str, default=";")
    p.add_argument(
        "--nrmse-table",
        type=Path,
        default=None,
        help=(
            "Optional path to nrmse_with_percentiles__sorted.csv used for selecting example "
            "operating points by percentile. If not set, tries default nrmse output path."
        ),
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--basename", type=str, default="noise_example_curves_percentiles")
    p.add_argument(
        "--percentiles",
        type=str,
        default="5,40,95",
        help="Comma-separated nRMSE percentiles (default: 5,40,95).",
    )
    p.add_argument(
        "--plot-full-curves",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Plot full curves from all splits for selected operating points (default: false).",
    )
    p.add_argument(
        "--show-test-points",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlay test points used for selection (default: false).",
    )
    p.add_argument(
        "--show-measurement-background",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show measured values as subtle background points for selected example curves (default: true).",
    )
    p.add_argument(
        "--measured-repeats-csv",
        type=Path,
        default=None,
        help=(
            "Optional CSV with repeat-wise measured spectra (contains repeat_idx). "
            "If omitted, auto-detect latest preprocessing output."
        ),
    )
    p.add_argument(
        "--measured-repeats-delimiter",
        type=str,
        default=";",
        help="Delimiter for --measured-repeats-csv (default: ';', with fallback auto-try).",
    )
    p.add_argument(
        "--prefer-higher-from-percentile",
        type=float,
        default=90.0,
        help=(
            "For requested percentiles >= this threshold, choose the first available row "
            "with nRMSE percentile >= target (default: 90)."
        ),
    )
    p.add_argument(
        "--percentile-ranks",
        type=str,
        default=None,
        help=(
            "Comma-separated rank offsets per percentile (0=closest, 1=second closest, ...). "
            "Length must match --percentiles. Example: '0,1,0' picks the 2nd closest curve "
            "for the middle percentile. Default: all 0."
        ),
    )
    p.add_argument(
        "--add-worst",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Always include the worst-case curve (highest nRMSE) in the plot (default: true).",
    )
    return p.parse_args()


def _curve_from_row(df_split: pd.DataFrame, variant: str, voltage_idx: int):
    m = (df_split["variant"].astype(str) == str(variant)) & (
        df_split["voltage_idx"].to_numpy(dtype=int) == int(voltage_idx)
    )
    sub = df_split.loc[m].copy().sort_values("freq_hz")
    return sub


def _find_default_measured_repeats_csv(run_dir: Path) -> Path | None:
    run_dir = Path(run_dir).resolve()
    repo_root = Path(__file__).resolve().parent

    search_roots: list[Path] = [repo_root, repo_root / "out", run_dir, run_dir.parent]
    search_roots.extend(list(run_dir.parents)[:5])

    uniq_roots: list[Path] = []
    seen_roots: set[str] = set()
    for root in search_roots:
        root_res = root.resolve()
        key = str(root_res).lower()
        if key in seen_roots:
            continue
        if not root_res.exists():
            continue
        seen_roots.add(key)
        uniq_roots.append(root_res)

    target_files = [
        "noise_spectra_cleaned_no_carrier_and_systematic_artifact_removed.csv",
        "noise_spectra_cleaned_no_carrier_0_to_1_hz.csv",
        "noise_spectra_all_variants.csv",
        "noise_spectra_cleaned_v2_multiline_removed.csv",
    ]

    found: list[Path] = []
    seen_paths: set[str] = set()
    for root in uniq_roots:
        for fname in target_files:
            for p in root.rglob(fname):
                rp = p.resolve()
                key = str(rp).lower()
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                found.append(rp)

    if not found:
        return None

    def _score(path: Path) -> tuple[int, float]:
        s = str(path).replace("\\", "/").lower()
        # Prefer repeat-level measured data before fitting artifacts.
        # Highest: 0-1 Hz removed + systematic artifact removal.
        if "/02_systematic_artifact/" in s:
            stage = 400
        elif s.endswith("/noise_spectra_cleaned_no_carrier_and_systematic_artifact_removed.csv"):
            stage = 390
        elif "/01_carrier_removed/" in s:
            stage = 320
        elif s.endswith("/noise_spectra_cleaned_no_carrier_0_to_1_hz.csv"):
            stage = 310
        elif "/00_raw_export/" in s or "/00_raw/" in s:
            stage = 250
        elif s.endswith("/noise_spectra_all_variants.csv"):
            stage = 240
        elif "/03_multiline_v2/" in s:
            stage = 200
        else:
            stage = 100

        # Prefer preprocessing outputs over loose fallbacks.
        if "/preprocessing_of_nsd_data/" in s:
            stage += 40
        elif "/preprocessing_trace/" in s:
            stage += 30
        elif "/artifcat_removal_noise/" in s:
            stage += 20

        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (stage, mtime)

    found.sort(key=_score, reverse=True)
    return found[0]


def _read_csv_with_fallback(path: Path, delimiter: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=delimiter)
    if df.shape[1] <= 1 and delimiter != ";":
        df = pd.read_csv(path, sep=";")
    if df.shape[1] <= 1 and delimiter != ",":
        df = pd.read_csv(path, sep=",")
    return df


def _load_measured_repeats_df(path: Path, delimiter: str) -> pd.DataFrame:
    df = _read_csv_with_fallback(path, delimiter)
    required = {"variant", "voltage_idx", "repeat_idx", "freq_hz"}
    missing = sorted(list(required.difference(set(df.columns))))
    if missing:
        raise ValueError(f"Measured-repeats CSV missing columns {missing}: {path}")

    noise_candidates = [
        "noise_clean_v2_v_per_sqrt_hz",
        "noise_clean_v_per_sqrt_hz",
        "noise_v_per_sqrt_hz",
    ]
    noise_col = next((c for c in noise_candidates if c in df.columns), None)
    if noise_col is None:
        raise ValueError(
            f"Measured-repeats CSV needs one of {noise_candidates}, but found: {list(df.columns)}"
        )

    out = df[["variant", "voltage_idx", "repeat_idx", "freq_hz", noise_col]].copy()
    out = out.rename(columns={noise_col: "noise_repeat_v_per_sqrt_hz"})
    out["variant"] = out["variant"].astype(str)
    out["voltage_idx"] = pd.to_numeric(out["voltage_idx"], errors="coerce")
    out["repeat_idx"] = pd.to_numeric(out["repeat_idx"], errors="coerce")
    out["freq_hz"] = pd.to_numeric(out["freq_hz"], errors="coerce")
    out["noise_repeat_v_per_sqrt_hz"] = pd.to_numeric(
        out["noise_repeat_v_per_sqrt_hz"], errors="coerce"
    )
    out = out.dropna(
        subset=["variant", "voltage_idx", "repeat_idx", "freq_hz", "noise_repeat_v_per_sqrt_hz"]
    )
    out["voltage_idx"] = out["voltage_idx"].astype(int)
    out["repeat_idx"] = out["repeat_idx"].astype(int)
    return out.sort_values(["variant", "voltage_idx", "repeat_idx", "freq_hz"]).reset_index(
        drop=True
    )


def _repeat_curves_from_row(df_repeats: pd.DataFrame, variant: str, voltage_idx: int):
    m = (df_repeats["variant"].astype(str) == str(variant)) & (
        df_repeats["voltage_idx"].to_numpy(dtype=int) == int(voltage_idx)
    )
    sub = df_repeats.loc[m].copy()
    if sub.empty:
        return []
    curves = []
    for rid, g in sub.groupby("repeat_idx", sort=True):
        gg = g.sort_values("freq_hz")
        curves.append(
            (
                int(rid),
                gg["freq_hz"].to_numpy(dtype=float),
                gg["noise_repeat_v_per_sqrt_hz"].to_numpy(dtype=float),
            )
        )
    return curves


def _select_rows_percentiles_prefer_higher(
    curve_df: pd.DataFrame,
    percentiles: list[float],
    prefer_higher_from_percentile: float,
    ranks: list[int] | None = None,
) -> pd.DataFrame:
    if curve_df.empty:
        return curve_df.iloc[0:0].copy()

    work = curve_df.sort_values("nrmse_percentile", ascending=True).reset_index(drop=True)
    pct = work["nrmse_percentile"].to_numpy(dtype=float)
    if ranks is None:
        ranks = [0] * len(percentiles)
    picks: list[int] = []

    for p, rank in zip(percentiles, ranks):
        pval = float(p)
        rank = max(0, int(rank))
        if pval >= float(prefer_higher_from_percentile):
            hi = np.where(pct >= pval)[0]
            if hi.size > 0:
                picks.append(int(hi[min(rank, hi.size - 1)]))
                continue
        order = np.argsort(np.abs(pct - pval))
        picks.append(int(order[min(rank, len(order) - 1)]))

    unique_picks: list[int] = []
    seen: set[int] = set()
    for i in picks:
        if i not in seen:
            unique_picks.append(i)
            seen.add(i)
    return work.iloc[unique_picks].copy().reset_index(drop=True)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "examples").resolve()
    )
    make_output_dir(out_dir)

    percentiles = parse_float_list(args.percentiles)
    if not percentiles:
        percentiles = [5.0, 40.0, 95.0]

    ranks: list[int] = [0] * len(percentiles)
    if args.percentile_ranks is not None:
        parsed_ranks = [int(float(x)) for x in args.percentile_ranks.split(",") if x.strip()]
        for i, r in enumerate(parsed_ranks):
            if i < len(ranks):
                ranks[i] = r

    df = load_split_predictions(
        run_dir=run_dir,
        predictions_csv=args.predictions_csv,
        split=args.split,
        delimiter=args.pred_delimiter,
    )
    curve_df = compute_curve_level_table(df)
    if curve_df.empty:
        raise ValueError("Curve table is empty.")

    # Selection source: prefer explicit/available nRMSE percentile table from nrmse script.
    if args.nrmse_table is not None:
        nrmse_table_path = Path(args.nrmse_table).resolve()
    else:
        nrmse_table_path = (
            default_output_root(run_dir) / "nrmse" / "nrmse_with_percentiles__sorted.csv"
        ).resolve()
    if nrmse_table_path.exists():
        curve_df_sel = pd.read_csv(nrmse_table_path)
        needed = {"variant", "voltage_idx", "nrmse_percentile", "nrmse_percent", "voltage_v_mean"}
        missing = sorted(list(needed.difference(set(curve_df_sel.columns))))
        if missing:
            raise ValueError(
                f"NRMSE selection table is missing columns {missing}: {nrmse_table_path}"
            )
    else:
        curve_df_sel = curve_df

    pred_path = (
        Path(args.predictions_csv).resolve()
        if args.predictions_csv is not None
        else (run_dir / "predictions_all.csv").resolve()
    )
    df_all = pd.read_csv(pred_path, sep=args.pred_delimiter)
    needed_cols = {
        "variant",
        "voltage_idx",
        "freq_hz",
        "y_true_v_per_sqrt_hz",
        "y_pred_v_per_sqrt_hz",
    }
    miss = sorted(list(needed_cols.difference(set(df_all.columns))))
    if miss:
        raise ValueError(f"Missing required columns in {pred_path}: {miss}")

    pick_df = _select_rows_percentiles_prefer_higher(
        curve_df=curve_df_sel,
        percentiles=percentiles,
        prefer_higher_from_percentile=float(args.prefer_higher_from_percentile),
        ranks=ranks,
    )
    if pick_df.empty:
        raise ValueError("No curves selected for example plot.")

    if bool(args.add_worst) and not curve_df_sel.empty:
        worst_idx = int(curve_df_sel["nrmse_percent"].to_numpy(dtype=float).argmax())
        worst_row = curve_df_sel.iloc[[worst_idx]]
        already_selected = (
            (pick_df["variant"].astype(str) == str(worst_row["variant"].iloc[0]))
            & (pick_df["voltage_idx"].to_numpy(dtype=int) == int(worst_row["voltage_idx"].iloc[0]))
        ).any()
        if not already_selected:
            pick_df = pd.concat([pick_df, worst_row], ignore_index=True)

    measured_repeats_df: pd.DataFrame | None = None
    measured_repeats_path: Path | None = (
        Path(args.measured_repeats_csv).resolve()
        if args.measured_repeats_csv is not None
        else _find_default_measured_repeats_csv(run_dir)
    )
    if bool(args.show_measurement_background) and measured_repeats_path is not None:
        try:
            measured_repeats_df = _load_measured_repeats_df(
                measured_repeats_path, delimiter=str(args.measured_repeats_delimiter)
            )
            n_rep = int(measured_repeats_df["repeat_idx"].nunique())
            print(f"[INFO] Using measured repeats CSV: {measured_repeats_path} (repeats={n_rep})")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Could not load measured repeats CSV '{measured_repeats_path}': {exc}")
    elif bool(args.show_measurement_background):
        print("[WARN] No measured repeats CSV found; falling back to background points.")

    # Match original example-plot style: measured curves in distinct colors,
    # ANN prediction in orange dashed.
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    meas_colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#E69F00"]
    ann_color = "#E69F00"
    ann_legend_added = False
    repeat_legend_added = False

    worst_key: tuple[str, int] | None = None
    if bool(args.add_worst) and not curve_df_sel.empty:
        worst_idx = int(curve_df_sel["nrmse_percent"].to_numpy(dtype=float).argmax())
        _wr = curve_df_sel.iloc[worst_idx]
        worst_key = (str(_wr["variant"]), int(_wr["voltage_idx"]))

    for j, row in enumerate(pick_df.itertuples(index=False)):
        source_df = df_all if bool(args.plot_full_curves) else df
        sub = _curve_from_row(source_df, str(row.variant), int(row.voltage_idx))
        if sub.empty:
            continue
        f = sub["freq_hz"].to_numpy(dtype=float)
        yt = sub["y_true_v_per_sqrt_hz"].to_numpy(dtype=float)
        yp = sub["y_pred_v_per_sqrt_hz"].to_numpy(dtype=float)
        c = meas_colors[j % len(meas_colors)]
        is_worst = worst_key is not None and (
            str(row.variant) == worst_key[0] and int(row.voltage_idx) == worst_key[1]
        )
        tag = (
            f"{'worst | ' if is_worst else ''}p~{float(row.nrmse_percentile):.1f}%"
            f" | B={float(row.bias_field_mT_mean):.3f} mT"
            f" | V={float(row.voltage_v_mean):.3f} V"
        )
        if bool(args.show_measurement_background):
            repeat_drawn = False
            if measured_repeats_df is not None:
                rep_curves = _repeat_curves_from_row(
                    measured_repeats_df, str(row.variant), int(row.voltage_idx)
                )
                for _, f_rep, y_rep in rep_curves:
                    ax.semilogy(
                        f_rep,
                        np.maximum(y_rep, np.finfo(float).tiny),
                        color="#B3B3B3",
                        linewidth=0.9,
                        alpha=0.65,
                        zorder=1,
                        label="Measured repeats (n=5)" if not repeat_legend_added else None,
                    )
                    repeat_legend_added = True
                repeat_drawn = len(rep_curves) > 0
            if not repeat_drawn:
                ax.semilogy(
                    f,
                    np.maximum(yt, np.finfo(float).tiny),
                    linestyle="None",
                    marker="o",
                    markersize=2.0,
                    color="#8A8A8A",
                    alpha=0.35,
                    zorder=1,
                )
        ax.semilogy(
            f,
            np.maximum(yt, np.finfo(float).tiny),
            color=c,
            linewidth=1.3,
            zorder=2,
            label=tag,
        )
        if not ann_legend_added:
            ax.semilogy(
                f,
                np.maximum(yp, np.finfo(float).tiny),
                color=ann_color,
                linewidth=1.3,
                linestyle="--",
                zorder=3,
                label="ANN prediction",
            )
            ann_legend_added = True
        else:
            ax.semilogy(
                f,
                np.maximum(yp, np.finfo(float).tiny),
                color=ann_color,
                linewidth=1.3,
                linestyle="--",
                zorder=3,
            )
        if bool(args.show_test_points):
            sub_test = _curve_from_row(df, str(row.variant), int(row.voltage_idx))
            if not sub_test.empty:
                f_t = sub_test["freq_hz"].to_numpy(dtype=float)
                yt_t = sub_test["y_true_v_per_sqrt_hz"].to_numpy(dtype=float)
                yp_t = sub_test["y_pred_v_per_sqrt_hz"].to_numpy(dtype=float)
                ax.semilogy(
                    f_t,
                    np.maximum(yt_t, np.finfo(float).tiny),
                    linestyle="None",
                    marker="o",
                    markersize=2.2,
                    color=c,
                    alpha=0.85,
                )
                ax.semilogy(
                    f_t,
                    np.maximum(yp_t, np.finfo(float).tiny),
                    linestyle="None",
                    marker="x",
                    markersize=2.6,
                    color=c,
                    alpha=0.85,
                )

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Noise Spectral Density [V/sqrt(Hz)]")
    ax.set_xlim(0.0, 50.0)
    mode_txt = "full curves" if bool(args.plot_full_curves) else f"{args.split} rows only"
    ax.set_title(f"Example curves ({mode_txt})")
    ax.grid(False)
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_dir / args.basename, dpi=600)
    plt.close(fig)

    selected_csv = out_dir / "selected_example_curves.csv"
    pick_df.to_csv(selected_csv, index=False)
    print(f"Saved: {selected_csv}")
    print(f"Saved: {out_dir / (args.basename + '.png')}")
    print(f"Saved: {out_dir / (args.basename + '.svg')}")
    print(f"Saved: {out_dir / (args.basename + '.pdf')}")


if __name__ == "__main__":
    main()
