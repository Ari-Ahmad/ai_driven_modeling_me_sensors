"""Sorted-nRMSE overview plot for the admittance surrogate."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "nature", "bright", "no-latex"])
except Exception:
    pass


DEFAULT_OUTPUT_DIR = Path("outputs/admittance")
DEFAULT_AUTO_RUN = "latest"
DEFAULT_RESULTS_NAME = "curve_level_errors__nrmse_multi.csv"
CSV_GLOB_PATTERN = "curve_level_errors__nrmse_multi*.csv"

QUICK = False
SAVE_SVG = True

LABELSIZE = 11
LEGENDSIZE = 9
FIGSIZE_SMALL = (2.6, 2)
FIGSIZE_CURVE = (3, 3)
DPI_FINAL = 600 if not QUICK else 150
MINOR_TICKS = 4


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create overview plots from curve-level CSV.")
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run directory (e.g., outputs/admittance/checkpoints/<ts>).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root (contains checkpoints/ and figures/).",
    )
    ap.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Figures session directory; defaults to latest existing <output-dir>/figures/<ts>/.",
    )
    ap.add_argument(
        "--auto-run",
        type=str,
        default=DEFAULT_AUTO_RUN,
        choices=["latest", "best_val_loss"],
        help="If --run-dir is not provided: selects which run is used from output-dir.",
    )
    ap.add_argument(
        "--save-svg",
        action="store_true",
        help="If set, also saves SVG + PDF. (Default in this script: enabled)",
    )
    ap.add_argument("--no-save-svg", action="store_true", help="If set, exports PNG only.")
    ap.add_argument(
        "--quick", action="store_true", help="Quick preview mode (lower DPI, larger figures)."
    )
    return ap.parse_args()


def latest_by_mtime(paths: list[Path]) -> Path | None:
    ex = [p for p in paths if p.exists()]
    if not ex:
        return None
    ex.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return ex[0]


def read_best_val_loss(run_dir: Path) -> float | None:
    hist = latest_by_mtime(list(run_dir.glob("history_*.json")))
    if not hist:
        return None
    try:
        with open(hist, encoding="utf-8") as f:
            h = json.load(f)
        meta = h.get("_meta", {})
        v = meta.get("best_val_loss", None)
        return float(v) if v is not None else None
    except Exception:
        return None


def pick_run_dir(output_dir: Path, mode: str) -> Path:
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No checkpoints/ directory in: {output_dir}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint runs in: {ckpt_root}")

    if mode == "latest":
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    if mode == "best_val_loss":
        best = None
        best_loss = float("inf")
        for rd in candidates:
            v = read_best_val_loss(rd)
            if v is not None and v < best_loss:
                best_loss = v
                best = rd
        if best is not None:
            return best
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    raise ValueError("mode must be 'latest' or 'best_val_loss'.")


def safe_save_csv(df: pd.DataFrame, path: Path, max_tries: int = 5) -> Path:
    base = path.with_suffix("")
    ext = path.suffix or ".csv"
    for i in range(max_tries):
        try_path = path if i == 0 else Path(f"{base}_v{i}{ext}")
        try:
            df.to_csv(try_path, index=False)
            return try_path
        except PermissionError:
            if i == max_tries - 1:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                final_path = Path(f"{base}_{ts}{ext}")
                df.to_csv(final_path, index=False)
                return final_path
    return path


def _ensure_no_rasterization(fig):
    for ax in fig.axes:
        for coll in getattr(ax, "collections", []):
            try:
                coll.set_rasterized(False)
            except Exception:
                pass
        for art in ax.get_children():
            try:
                art.set_rasterized(False)
            except Exception:
                pass


def save_figure(fig, outpath_no_ext: Path, dpi: int, save_svg: bool):
    _ensure_no_rasterization(fig)
    outpath_no_ext = outpath_no_ext.with_suffix("")

    png_path = outpath_no_ext.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    print(f"[INFO] Saved PNG: {png_path}")

    if save_svg:
        svg_path = outpath_no_ext.with_suffix(".svg")
        fig.savefig(
            svg_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            metadata={"Creator": "Matplotlib editable SVG export"},
        )
        print(f"[INFO] Saved SVG: {svg_path}")

        pdf_path = outpath_no_ext.with_suffix(".pdf")
        fig.savefig(
            pdf_path,
            format="pdf",
            bbox_inches="tight",
            pad_inches=0.02,
            metadata={"Creator": "Matplotlib editable PDF export"},
        )
        print(f"[INFO] Saved PDF: {pdf_path}")


def find_results_csv(tables_dir: Path) -> Path:
    default_path = tables_dir / DEFAULT_RESULTS_NAME
    if default_path.exists():
        print(f"[INFO] Using default CSV: {default_path}")
        return default_path

    candidates = sorted(
        tables_dir.glob(CSV_GLOB_PATTERN), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not candidates:
        raise FileNotFoundError(
            f"No results CSV found under {tables_dir} with pattern {CSV_GLOB_PATTERN}"
        )
    chosen = candidates[0]
    print(f"[INFO] Default CSV not found. Using latest detected file: {chosen}")
    return chosen


def find_voltage_column(df: pd.DataFrame) -> str | None:
    if "u_ex_V" in df.columns:
        return "u_ex_V"
    candidates = [c for c in df.columns if "volt" in c.lower()]
    if not candidates:
        return None
    for pref in ["voltage_mV", "voltage_mv", "voltage", "volt"]:
        for c in candidates:
            if pref.lower() == c.lower():
                return c
    return candidates[0]


def make_overview_plots(
    results_df: pd.DataFrame,
    col_nrmse: str,
    curve_name: str,
    out_dir: Path,
    fname_sorted: str,
    show_90pct: bool,
    dpi: int,
    save_svg: bool,
    buckets_targets=((0, 10), (30, 50), (90, 100)),
):
    """Sorted-nRMSE plot with bucket markers and shaded worst-10% band."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if col_nrmse not in results_df.columns:
        raise KeyError(f"Column '{col_nrmse}' is missing in results_df.")
    vals = results_df[col_nrmse].dropna().values
    if vals.size == 0:
        print(f"[WARN] No nRMSE values available in column {col_nrmse} - skipping.")
        return

    vals_sorted = np.sort(vals)
    n_curves = vals_sorted.size

    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)
    x = np.arange(n_curves)
    ax.plot(x, vals_sorted, linewidth=1.4, label="sorted nRMSE", zorder=2)

    target_colors = ["tab:green", "tab:orange", "tab:red"]
    for i, (p_low, p_high) in enumerate(buckets_targets):
        target_p = (p_low + p_high) / 2.0
        target_val = float(np.nanpercentile(vals_sorted, target_p))
        idx_t = int(np.argmin(np.abs(vals_sorted - target_val)))
        y_t = float(vals_sorted[idx_t])

        ax.scatter(
            [idx_t],
            [y_t],
            s=55,
            color=target_colors[i % len(target_colors)],
            edgecolor="k",
            linewidth=0.5,
            zorder=6,
            label=f"Target {target_p:.0f}th pct ({int(p_low)}-{int(p_high)})",
        )
        ax.annotate(
            f"{target_p:.0f}%",
            xy=(idx_t, y_t),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color=target_colors[i % len(target_colors)],
            zorder=7,
        )

    ax.tick_params(which="major", direction="in", top=True, right=True, labelsize=9)
    ax.xaxis.set_minor_locator(AutoMinorLocator(MINOR_TICKS))
    ax.yaxis.set_minor_locator(AutoMinorLocator(MINOR_TICKS))
    ax.tick_params(which="minor", direction="in", top=True, right=True, labelsize=8)

    if show_90pct and n_curves > 0:
        q90 = float(np.nanpercentile(vals_sorted, 90.0))
        idx90 = int(np.searchsorted(vals_sorted, q90, side="left"))
        ax.axvspan(idx90, n_curves - 1, alpha=0.12, label="worst 10%")

    ax.set_ylabel("nRMSE [%]", fontsize=LABELSIZE)

    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize=LEGENDSIZE, frameon=False, loc="upper left")

    ax.grid(False)
    ax.margins(x=0)
    fig.tight_layout(pad=0.1)

    save_figure(fig, out_dir / fname_sorted, dpi=dpi, save_svg=save_svg)
    plt.close(fig)


def select_examples_for_buckets(
    df: pd.DataFrame,
    col_nrmse: str,
    buckets=((0, 10), (30, 50), (90, 100)),
    groupby: str | None = "BiasField_mT",
    keep_columns=None,
) -> pd.DataFrame:
    if keep_columns is None:
        keep_columns = []

    if col_nrmse not in df.columns:
        raise KeyError(f"col_nrmse '{col_nrmse}' not found in DataFrame.")

    records = []
    groups = (
        sorted(df[groupby].dropna().unique().tolist())
        if (groupby and groupby in df.columns)
        else [None]
    )

    for g in groups:
        if g is None:
            sub = df[[col_nrmse] + keep_columns].dropna(subset=[col_nrmse]).copy()
            group_label = "GLOBAL"
        else:
            sub = df[df[groupby] == g][[col_nrmse] + keep_columns].dropna(subset=[col_nrmse]).copy()
            group_label = g

        if sub.empty:
            continue

        values = sub[col_nrmse].values
        for p_low, p_high in buckets:
            target_p = (p_low + p_high) / 2.0
            target_val = float(np.nanpercentile(values, target_p)) if values.size else float("nan")
            if np.isnan(target_val):
                target_val = float(np.nanmedian(values))

            sub["_diff_to_target"] = np.abs(sub[col_nrmse] - target_val)
            chosen_idx = sub["_diff_to_target"].idxmin()
            chosen_row = sub.loc[chosen_idx].to_dict()
            chosen_row["group"] = group_label
            chosen_row["bucket_percentile_range"] = f"{int(p_low)}-{int(p_high)}"
            chosen_row["bucket_target_percentile"] = target_p
            chosen_row["bucket_target_value"] = target_val
            records.append(chosen_row)
            sub = sub.drop(columns=["_diff_to_target"])

    if not records:
        cols = [
            "group",
            "bucket_percentile_range",
            "bucket_target_percentile",
            "bucket_target_value",
            col_nrmse,
        ] + (keep_columns or [])
        return pd.DataFrame(columns=cols)
    return pd.DataFrame.from_records(records)


def main():
    global QUICK, SAVE_SVG, FIGSIZE_SMALL, FIGSIZE_CURVE, DPI_FINAL

    args = parse_args()

    if args.no_save_svg:
        save_svg = False
    elif args.save_svg:
        save_svg = True
    else:
        save_svg = SAVE_SVG

    if args.quick:
        QUICK = True
        FIGSIZE_SMALL = (4, 4)
        FIGSIZE_CURVE = (4, 4)
        DPI_FINAL = 150

    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"RUN_DIR does not exist: {run_dir}")
        surrogate_root = run_dir.parent.parent
    else:
        surrogate_root = args.output_dir.resolve()
        if not surrogate_root.exists():
            raise FileNotFoundError(f"OUTPUT_DIR does not exist: {surrogate_root}")
        run_dir = pick_run_dir(surrogate_root, mode=args.auto_run)

    if args.figures_dir is not None:
        figures_session = args.figures_dir.resolve()
    else:
        figs_root = surrogate_root / "figures"
        if not figs_root.is_dir():
            raise FileNotFoundError(f"No figures/ directory in {surrogate_root}")
        sessions = [p for p in figs_root.iterdir() if p.is_dir() and (p / "tables").is_dir()]
        if not sessions:
            raise FileNotFoundError(
                f"No figures session with tables/ in {figs_root}. "
                "Run me_sensor.admittance.analyze first."
            )
        sessions.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        figures_session = sessions[0]

    analysis_root = figures_session
    tables_dir = analysis_root / "tables"
    overview_dir = analysis_root / "overview_sorted"
    overview_dir.mkdir(parents=True, exist_ok=True)

    if not tables_dir.exists():
        raise FileNotFoundError(
            f"tables directory does not exist: {tables_dir}\n"
            "Ensure the analyzer was run beforehand (curve_level_errors__nrmse_multi.csv)."
        )

    results_csv = find_results_csv(tables_dir)
    print(f"[INFO] Loading: {results_csv}")
    df = pd.read_csv(results_csv)

    volt_col = find_voltage_column(df)
    if volt_col == "u_ex_V":
        print("[INFO] Using u_ex_V as voltage column.")
    elif volt_col:
        print(f"[WARN] u_ex_V not found. Fallback voltage column: {volt_col}")
    else:
        print("[WARN] No voltage column found (u_ex_V or '*volt*').")

    metrics = [("NRMSE_pct_adm", "Admittance"), ("NRMSE_pct_phase", "Phase")]
    buckets = [(0, 10), (30, 50), (90, 100)]

    keep_cols = []
    if "BiasField_mT" in df.columns:
        keep_cols.append("BiasField_mT")
    if volt_col:
        keep_cols.append(volt_col)
    for cand in ["curve_id", "CurveID", "Curve_Id", "id", "ID"]:
        if cand in df.columns and cand not in keep_cols:
            keep_cols.append(cand)

    for col_nrmse, name in metrics:
        try:
            print(f"[INFO] Example selection for {col_nrmse} ({name}) ...")

            per_bias_df = select_examples_for_buckets(
                df, col_nrmse, buckets=buckets, groupby="BiasField_mT", keep_columns=keep_cols
            )
            saved = safe_save_csv(
                per_bias_df, tables_dir / f"selected_examples_perBias__{col_nrmse}.csv"
            )
            print(f"[INFO] Saved: {saved}  (rows: {len(per_bias_df)})")

            global_df = select_examples_for_buckets(
                df, col_nrmse, buckets=buckets, groupby=None, keep_columns=keep_cols
            )
            saved_g = safe_save_csv(
                global_df, tables_dir / f"selected_examples_global__{col_nrmse}.csv"
            )
            print(f"[INFO] Saved: {saved_g}  (rows: {len(global_df)})")

        except KeyError as e:
            print(f"[ERROR] Cannot perform selection for {col_nrmse}: {e}")

    make_overview_plots(
        df,
        "NRMSE_pct_adm",
        "Admittance",
        overview_dir,
        fname_sorted="nrmse_per_curve__adm_sorted_percent",
        show_90pct=True,
        dpi=DPI_FINAL,
        save_svg=save_svg,
        buckets_targets=buckets,
    )

    make_overview_plots(
        df,
        "NRMSE_pct_phase",
        "Phase",
        overview_dir,
        fname_sorted="nrmse_per_curve__phase_sorted_percent",
        show_90pct=True,
        dpi=DPI_FINAL,
        save_svg=save_svg,
        buckets_targets=buckets,
    )

    print(f"[DONE] Plots saved in: {overview_dir}")
    print(f"[DONE] Tables saved in: {tables_dir}")
    print(f"[DONE] Source: {results_csv}")


if __name__ == "__main__":
    main()
