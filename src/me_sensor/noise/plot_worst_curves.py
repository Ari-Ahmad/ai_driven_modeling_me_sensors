"""Grid of the N worst-nRMSE curves as measured-vs-predicted overlays."""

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
)

apply_illustrator_style()

MEAS_COLOR = "#0072B2"
ANN_COLOR = "#E69F00"
REPEAT_COLOR = "#B3B3B3"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot the N worst NSD curves individually (test split only)."
    )
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument("--predictions-csv", type=Path, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--pred-delimiter", type=str, default=";")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--n-worst", type=int, default=8, help="Number of worst curves to plot.")
    p.add_argument(
        "--measured-repeats-csv",
        type=Path,
        default=None,
        help="Optional CSV with repeat-wise measured spectra (contains repeat_idx).",
    )
    p.add_argument("--measured-repeats-delimiter", type=str, default=";")
    return p.parse_args()


def _find_default_measured_repeats_csv(run_dir: Path) -> Path | None:
    repo_root = Path(__file__).resolve().parent
    search_roots = [repo_root, repo_root / "out", run_dir, run_dir.parent]
    search_roots.extend(list(run_dir.parents)[:5])

    uniq_roots: list[Path] = []
    seen: set[str] = set()
    for root in search_roots:
        r = root.resolve()
        key = str(r).lower()
        if key not in seen and r.exists():
            seen.add(key)
            uniq_roots.append(r)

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
            for path in root.rglob(fname):
                rp = path.resolve()
                key = str(rp).lower()
                if key not in seen_paths:
                    seen_paths.add(key)
                    found.append(rp)

    if not found:
        return None

    def _score(path: Path) -> tuple[int, float]:
        s = str(path).replace("\\", "/").lower()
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


def _load_measured_repeats(path: Path, delimiter: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=delimiter)
    if df.shape[1] <= 1 and delimiter != ";":
        df = pd.read_csv(path, sep=";")
    if df.shape[1] <= 1 and delimiter != ",":
        df = pd.read_csv(path, sep=",")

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
            f"Measured-repeats CSV needs one of {noise_candidates}, found: {list(df.columns)}"
        )

    out = df[["variant", "voltage_idx", "repeat_idx", "freq_hz", noise_col]].copy()
    out = out.rename(columns={noise_col: "noise_repeat_v_per_sqrt_hz"})
    out["variant"] = out["variant"].astype(str)
    out["voltage_idx"] = pd.to_numeric(out["voltage_idx"], errors="coerce").astype("Int64")
    out["repeat_idx"] = pd.to_numeric(out["repeat_idx"], errors="coerce").astype("Int64")
    out["freq_hz"] = pd.to_numeric(out["freq_hz"], errors="coerce")
    out["noise_repeat_v_per_sqrt_hz"] = pd.to_numeric(
        out["noise_repeat_v_per_sqrt_hz"], errors="coerce"
    )
    out = out.dropna()
    out["voltage_idx"] = out["voltage_idx"].astype(int)
    out["repeat_idx"] = out["repeat_idx"].astype(int)
    return out.sort_values(["variant", "voltage_idx", "repeat_idx", "freq_hz"]).reset_index(
        drop=True
    )


def _get_repeats(df_rep: pd.DataFrame, variant: str, voltage_idx: int) -> list[tuple]:
    m = (df_rep["variant"].astype(str) == str(variant)) & (
        df_rep["voltage_idx"].to_numpy(dtype=int) == int(voltage_idx)
    )
    sub = df_rep.loc[m].copy()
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


def _plot_single_curve(
    rank: int,
    row: pd.Series,
    df_test: pd.DataFrame,
    df_rep: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    variant = str(row["variant"])
    voltage_idx = int(row["voltage_idx"])
    bias_mT = float(row["bias_field_mT_mean"])
    volt_V = float(row["voltage_v_mean"])
    nrmse_pct = float(row["nrmse_percent"])
    pct_rank = float(row["nrmse_percentile"])

    m = (df_test["variant"].astype(str) == variant) & (
        df_test["voltage_idx"].to_numpy(dtype=int) == voltage_idx
    )
    sub = df_test.loc[m].copy().sort_values("freq_hz")
    if sub.empty:
        print(f"[WARN] No test rows for {variant} | voltage_idx={voltage_idx} -- skipping.")
        return

    f = sub["freq_hz"].to_numpy(dtype=float)
    yt = sub["y_true_v_per_sqrt_hz"].to_numpy(dtype=float)
    yp = sub["y_pred_v_per_sqrt_hz"].to_numpy(dtype=float)
    eps = np.finfo(float).tiny

    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    # Background: measured repeats (gray) or fallback to measured scatter
    repeat_drawn = False
    if df_rep is not None:
        rep_curves = _get_repeats(df_rep, variant, voltage_idx)
        rep_legend_added = False
        for _, f_rep, y_rep in rep_curves:
            ax.semilogy(
                f_rep,
                np.maximum(y_rep, eps),
                color=REPEAT_COLOR,
                linewidth=0.9,
                alpha=0.65,
                zorder=1,
                label="Measured repeats" if not rep_legend_added else None,
            )
            rep_legend_added = True
        repeat_drawn = len(rep_curves) > 0

    if not repeat_drawn:
        ax.semilogy(
            f,
            np.maximum(yt, eps),
            linestyle="None",
            marker="o",
            markersize=2.0,
            color="#8A8A8A",
            alpha=0.35,
            zorder=1,
        )

    # Measured (fitted) curve
    ax.semilogy(
        f,
        np.maximum(yt, eps),
        color=MEAS_COLOR,
        linewidth=1.3,
        zorder=2,
        label="Measured",
    )

    # ANN prediction
    ax.semilogy(
        f,
        np.maximum(yp, eps),
        color=ANN_COLOR,
        linewidth=1.3,
        linestyle="--",
        zorder=3,
        label="ANN prediction",
    )

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("NSD [V/\u221aHz]")
    ax.set_xlim(0.0, 50.0)
    ax.grid(False)
    ax.set_title(
        f"Rank {rank} | p~{pct_rank:.1f}% | B={bias_mT:.3f} mT | V={volt_V:.3f} V | nRMSE={nrmse_pct:.2f}%",
        fontsize=7,
    )
    ax.legend(loc="best", frameon=False, fontsize=7)
    fig.tight_layout(pad=0.2)

    safe_variant = variant.replace("/", "_").replace("\\", "_")
    fname = (
        f"worst_{rank:02d}__p{pct_rank:.1f}__nrmse{nrmse_pct:.2f}__{safe_variant}_vidx{voltage_idx}"
    )
    save_figure_formats(fig, out_dir / fname, dpi=600)
    plt.close(fig)
    print(f"Saved: {out_dir / (fname + '.png')}")

    # --- Second figure: test points + per-point error panel ---
    abs_rel_err = 100.0 * np.abs(yp - yt) / np.maximum(np.abs(yt), eps)

    fig2, (ax2, ax_err) = plt.subplots(
        2,
        1,
        figsize=(3.5, 3.8),
        gridspec_kw={"height_ratios": [2, 1], "hspace": 0.08},
        sharex=True,
    )

    # Background: lighter continuous lines of 1/f fit and ANN prediction
    ax2.semilogy(
        f,
        np.maximum(yt, eps),
        color=MEAS_COLOR,
        linewidth=1.0,
        alpha=0.5,
        zorder=1,
        label="1/f fit (line)",
    )
    ax2.semilogy(
        f,
        np.maximum(yp, eps),
        color=ANN_COLOR,
        linewidth=1.0,
        linestyle="--",
        alpha=0.5,
        zorder=1,
        label="ANN (line)",
    )

    ax2.semilogy(
        f,
        np.maximum(yt, eps),
        linestyle="None",
        marker="o",
        markersize=4.0,
        color=MEAS_COLOR,
        zorder=2,
        label="Measured (test points)",
    )
    ax2.semilogy(
        f,
        np.maximum(yp, eps),
        linestyle="None",
        marker="x",
        markersize=4.5,
        color=ANN_COLOR,
        zorder=3,
        label="ANN prediction (test points)",
    )
    ax2.set_ylabel("NSD [V/\u221aHz]")
    ax2.set_xlim(0.0, 50.0)
    ax2.grid(False)
    ax2.set_title(
        f"Rank {rank} | p~{pct_rank:.1f}% | B={bias_mT:.3f} mT | V={volt_V:.3f} V | nRMSE={nrmse_pct:.2f}%",
        fontsize=7,
    )
    ax2.legend(loc="best", frameon=False, fontsize=7)
    ax2.tick_params(labelbottom=False)

    # Error panel
    ax_err.bar(
        f,
        abs_rel_err,
        width=np.diff(f).min() * 0.7 if len(f) > 1 else 1.0,
        color=ANN_COLOR,
        alpha=0.75,
        zorder=2,
    )
    ax_err.axhline(
        float(np.mean(abs_rel_err)),
        color="k",
        linewidth=0.8,
        linestyle="--",
        zorder=3,
        label=f"mean={np.mean(abs_rel_err):.2f}%",
    )
    ax_err.set_xlabel("Frequency [Hz]")
    ax_err.set_ylabel("Abs. rel. err. [%]")
    ax_err.set_ylim(bottom=0.0)
    ax_err.grid(False)
    ax_err.legend(loc="upper right", frameon=False, fontsize=6)

    fig2.tight_layout(pad=0.2)

    fname2 = fname + "__points"
    save_figure_formats(fig2, out_dir / fname2, dpi=600)
    plt.close(fig2)
    print(f"Saved: {out_dir / (fname2 + '.png')}")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "worst_curves").resolve()
    )
    make_output_dir(out_dir)

    df_test = load_split_predictions(
        run_dir=run_dir,
        predictions_csv=args.predictions_csv,
        split=args.split,
        delimiter=args.pred_delimiter,
    )
    curve_df = compute_curve_level_table(df_test)
    if curve_df.empty:
        raise ValueError("Curve table is empty.")

    n_worst = max(1, int(args.n_worst))
    worst = (
        curve_df.sort_values("nrmse_percent", ascending=False).head(n_worst).reset_index(drop=True)
    )
    print(f"[INFO] Plotting {len(worst)} worst curves (split='{args.split}'):")
    for i, row in worst.iterrows():
        print(
            f"  Rank {i + 1}: {row['variant']} | voltage_idx={row['voltage_idx']} "
            f"| p~{row['nrmse_percentile']:.1f}% | nRMSE={row['nrmse_percent']:.2f}%"
        )

    rep_path: Path | None = (
        Path(args.measured_repeats_csv).resolve()
        if args.measured_repeats_csv is not None
        else _find_default_measured_repeats_csv(run_dir)
    )
    df_rep: pd.DataFrame | None = None
    if rep_path is not None:
        try:
            df_rep = _load_measured_repeats(
                rep_path, delimiter=str(args.measured_repeats_delimiter)
            )
            n_rep = int(df_rep["repeat_idx"].nunique())
            print(f"[INFO] Loaded measured repeats: {rep_path} (repeats={n_rep})")
        except Exception as exc:
            print(f"[WARN] Could not load measured repeats '{rep_path}': {exc}")
    else:
        print("[WARN] No measured repeats CSV found -- using measured scatter fallback.")

    for rank, (_, row) in enumerate(worst.iterrows(), start=1):
        _plot_single_curve(
            rank=rank,
            row=row,
            df_test=df_test,
            df_rep=df_rep,
            out_dir=out_dir,
        )

    summary_csv = out_dir / "worst_curves_summary.csv"
    worst.to_csv(summary_csv, index=False)
    print(f"Saved: {summary_csv}")


if __name__ == "__main__":
    main()
