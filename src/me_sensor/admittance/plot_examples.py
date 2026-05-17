"""Per-curve admittance and phase figures from a trained checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tensorflow.keras.models import load_model

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "nature", "bright", "no-latex"])
except Exception:
    pass


DEFAULT_OUTPUT_DIR = Path("outputs/admittance")
DEFAULT_DATA_PATH = Path("data/admittance_curves.csv")

DEFAULT_COMBOS_PHASE = [(-5.0, 0.35), (1.5, 0.05), (-0.2, 0.025)]
DEFAULT_COMBOS_ADM = [(-5.0, 0.35), (1.5, 0.05), (-0.2, 0.025)]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Plot multiple (Bias, u_ex) combinations for BOTH phase and admittance."
    )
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
        default="latest",
        choices=["latest", "best_val_loss"],
        help="If --run-dir is not provided: selects which run is used from output-dir.",
    )
    ap.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="CSV for measured curves. If not provided: use config.json[data_path] or default data path.",
    )

    # Prediction flags (global for both plots)
    ap.add_argument(
        "--include-prediction",
        action="store_true",
        help="If set: include ANN prediction as dashed curve (for both plots).",
    )
    ap.add_argument(
        "--no-include-prediction",
        action="store_true",
        help="If set: disable prediction curves (for both plots).",
    )

    ap.add_argument(
        "--bending-mode",
        type=float,
        default=2.0,
        help="Default BendingMode value (if this feature is used).",
    )
    ap.add_argument("--min-freq", type=float, default=7907.0, help="Minimum frequency (Hz).")
    ap.add_argument("--max-freq", type=float, default=8045.0, help="Maximum frequency (Hz).")

    ap.add_argument(
        "--combo-phase",
        nargs=2,
        action="append",
        metavar=("BIAS_mT", "U_EX_V"),
        help="One (Bias_mT, u_ex_V) combination for PHASE. Can be passed multiple times.",
    )
    ap.add_argument(
        "--combo-adm",
        nargs=2,
        action="append",
        metavar=("BIAS_mT", "U_EX_V"),
        help="One (Bias_mT, u_ex_V) combination for ADMITTANCE. Can be passed multiple times.",
    )
    ap.add_argument(
        "--worst-n",
        type=int,
        default=0,
        help="If >0: automatically select the N worst curves by nRMSE (default: 0, disabled).",
    )
    ap.add_argument(
        "--worst-col",
        type=str,
        default="NRMSE_pct_adm",
        help="Column used to rank worst curves for --worst-n (default: NRMSE_pct_adm).",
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
        v = h.get("_meta", {}).get("best_val_loss", None)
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


def find_model_file(run_dir: Path) -> Path:
    model = latest_by_mtime(
        list(run_dir.glob("model_*.keras"))
        + list(run_dir.glob("model_*.h5"))
        + list(run_dir.glob("*.keras"))
        + list(run_dir.glob("*.h5"))
    )
    if model is None:
        raise FileNotFoundError(f"No model (.keras/.h5) found in: {run_dir}")
    return model


def set_illustrator_rcparams(dpi: int, label_font: int, tick_font: int, legend_font: int):
    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans", "Helvetica"],
            "font.size": tick_font,
            "axes.titlesize": label_font,
            "axes.labelsize": label_font,
            "legend.fontsize": legend_font,
            "xtick.labelsize": tick_font,
            "ytick.labelsize": tick_font,
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "rm",
            "text.usetex": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.pad_inches": 0.02,
        }
    )


def save_png_svg_pdf(fig, out_path_png: Path, ax=None, dpi: int = 600, pad_inches: float = 0.02):
    fig.canvas.draw()
    out_path_png = out_path_png.with_suffix(".png")
    base = out_path_png.with_suffix("")
    svg_path = base.with_suffix(".svg")
    pdf_path = base.with_suffix(".pdf")

    if ax is None:
        fig.savefig(out_path_png, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=pad_inches)
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    else:
        renderer = fig.canvas.get_renderer()
        try:
            bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(out_path_png, dpi=dpi, bbox_inches=bbox, pad_inches=pad_inches)
            fig.savefig(svg_path, bbox_inches=bbox, pad_inches=pad_inches)
            fig.savefig(pdf_path, bbox_inches=bbox, pad_inches=pad_inches)
        except Exception:
            fig.savefig(out_path_png, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
            fig.savefig(svg_path, bbox_inches="tight", pad_inches=pad_inches)
            fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)


def robust_predict_and_inverse(model, scaler_X, scaler_Y, X: np.ndarray):
    Xs = scaler_X.transform(X)
    pred = model.predict(Xs, verbose=0)
    arr = np.asarray(pred)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    try:
        inv = scaler_Y.inverse_transform(arr)
    except Exception:
        if arr.shape[1] == 2:
            col0 = scaler_Y.inverse_transform(np.hstack([arr[:, [0]], np.zeros_like(arr[:, [1]])]))[
                :, 0
            ]
            col1 = scaler_Y.inverse_transform(np.hstack([np.zeros_like(arr[:, [0]]), arr[:, [1]]]))[
                :, 1
            ]
            inv = np.vstack([col0, col1]).T
        else:
            inv = arr

    if inv.shape[1] >= 2:
        return inv[:, 0], inv[:, 1]
    return inv[:, 0], np.full(inv.shape[0], np.nan)


def detect_and_convert_phase_to_deg(arr):
    if arr is None:
        return None, False
    arr = np.asarray(arr, dtype=float)
    max_abs = np.nanmax(np.abs(arr))
    if max_abs <= 2 * np.pi + 1e-8:
        return np.degrees(arr), True
    return arr, False


def build_X_curve(
    feature_names: list[str],
    bias: float,
    u_ex: float,
    freqs_hz: np.ndarray,
    bending_mode: float,
) -> np.ndarray:
    """Build X_curve in the exact order expected by scaler/model (from config.json)."""
    cols = []
    for fn in feature_names:
        if fn == "Biasfeld_mT":
            cols.append(np.full_like(freqs_hz, bias, dtype=float))
        elif fn == "u_ex_V":
            cols.append(np.full_like(freqs_hz, u_ex, dtype=float))
        elif fn == "Frequenz_Hz":
            cols.append(freqs_hz.astype(float))
        elif fn == "BendingMode":
            cols.append(np.full_like(freqs_hz, bending_mode, dtype=float))
        else:
            raise ValueError(
                f"Unknown feature '{fn}' in config.json. "
                "This plotting script can only construct the standard features."
            )
    return np.column_stack(cols)


def plot_multi_combinations(
    df: pd.DataFrame,
    combinations: list[tuple[float, float]],
    model,
    scaler_X,
    scaler_Y,
    feature_names: list[str],
    kind: str,  # "phase" or "admittance"
    include_prediction: bool,
    out_dir: Path,
    bending_mode: float,
    min_freq: float,
    max_freq: float,
    freq_scale: float = 1e3,
    freq_unit: str = "kHz",
    figsize=(3.5, 2.17),
    dpi: int = 600,
):
    EPS = 1e-15
    TOL = 1e-12
    YLOG = False
    XLOG = False

    COLOR_PAIRS = [
        ("#3b2f7f", "#d32f2f"),
        ("#3fb3bd", "#ff7f0e"),
        ("#1f77b4", "#ff7f0e"),
        ("#2ca02c", "#d62728"),
        ("#9467bd", "#e377c2"),
    ]

    fig, ax = plt.subplots(figsize=figsize)
    any_plotted = False

    for i, (bias, u_ex) in enumerate(combinations):
        sel = (np.abs(df["Biasfeld_mT"] - bias) < TOL) & (np.abs(df["u_ex_V"] - u_ex) < TOL)
        if "BendingMode" in df.columns:
            sel = sel & (df["BendingMode"] == bending_mode)

        sub = df.loc[sel].sort_values("Frequenz_Hz")
        if sub.empty:
            print(f"[WARN] No measured data for B={bias}, u={u_ex} (skip).")
            continue

        f_hz = sub["Frequenz_Hz"].values.astype(float)
        mask = (f_hz >= min_freq - TOL) & (f_hz <= max_freq + TOL)
        if not np.any(mask):
            print(
                f"[WARN] No frequencies in range {min_freq}..{max_freq} Hz for B={bias}, u={u_ex} (skip)."
            )
            continue

        f_hz_m = f_hz[mask]
        f_x = f_hz_m / freq_scale
        meas_col, pred_col = COLOR_PAIRS[i % len(COLOR_PAIRS)]

        if kind == "admittance":
            y_meas = sub["Ymeas"].values.astype(float)[mask]
            y_meas_plot = (np.clip(y_meas, a_min=EPS, a_max=None) if YLOG else y_meas) * 1e6
            ax.plot(f_x, y_meas_plot, color=meas_col, linestyle="-", linewidth=1.8)

            if include_prediction:
                X_curve = build_X_curve(feature_names, bias, u_ex, f_hz_m, bending_mode)
                y_pred_adm, _ = robust_predict_and_inverse(model, scaler_X, scaler_Y, X_curve)
                y_pred_plot = (
                    np.clip(y_pred_adm, a_min=EPS, a_max=None) if YLOG else y_pred_adm
                ) * 1e6
                ax.plot(f_x, y_pred_plot, color=pred_col, linestyle="--", linewidth=1.6)

        else:  # phase
            y_meas_phase = sub["Phase_rad"].values.astype(float)[mask]
            y_meas_deg, conv = detect_and_convert_phase_to_deg(y_meas_phase)
            if conv:
                print(f"[INFO] Phase (B={bias}, u={u_ex}) was in radians -> converted to degrees.")
            ax.plot(f_x, y_meas_deg, color=meas_col, linestyle="-", linewidth=1.8)

            if include_prediction:
                X_curve = build_X_curve(feature_names, bias, u_ex, f_hz_m, bending_mode)
                _, y_pred_phase = robust_predict_and_inverse(model, scaler_X, scaler_Y, X_curve)
                if y_pred_phase is not None and not np.all(np.isnan(y_pred_phase)):
                    y_pred_deg, conv2 = detect_and_convert_phase_to_deg(y_pred_phase)
                    if conv2:
                        print(
                            f"[INFO] ANN-Phase (B={bias}, u={u_ex}) was in radians -> converted to degrees."
                        )
                    ax.plot(f_x, y_pred_deg, color=pred_col, linestyle="--", linewidth=1.6)

        any_plotted = True

    if not any_plotted:
        plt.close(fig)
        raise RuntimeError(
            f"No curves were plotted for kind='{kind}'. Check combinations/frequency range/data."
        )

    if XLOG:
        ax.set_xscale("log")
    if YLOG:
        ax.set_yscale("log")

    ax.autoscale(axis="x", tight=True)
    ax.margins(x=0)
    ax.grid(False)

    if kind == "admittance":
        ax.set_xlabel(f"Frequency ({freq_unit})")
        ax.set_ylabel("Admittance |Y| (uS)")
    else:
        ax.set_xlabel(f"Frequency ({freq_unit})")
        ax.set_ylabel("Phase (deg)")

    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    fig.tight_layout(pad=0.1)

    combos_str = "__".join([f"b{b:.3f}_u{u:.3f}" for b, u in combinations])
    fname = f"multi_combinations__{kind}__{combos_str}__f{int(min_freq)}-{int(max_freq)}Hz"
    out_path = out_dir / fname
    save_png_svg_pdf(fig, out_path.with_suffix(".png"), ax=ax, dpi=dpi)
    print(f"[DONE] saved: {out_path}.png/.svg/.pdf")

    ax.set_xlabel("")
    ax.set_ylabel("")
    out_path2 = out_dir / (fname + "__noaxes_nolegend")
    save_png_svg_pdf(fig, out_path2.with_suffix(".png"), ax=ax, dpi=dpi)
    print(f"[DONE] saved: {out_path2}.png/.svg/.pdf")

    plt.close(fig)


def _parse_combo_args(
    raw: list[list[str]] | None, fallback: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    if raw is None:
        return fallback
    return [(float(b), float(u)) for b, u in raw]


def _filter_valid_combos(
    df: pd.DataFrame,
    combos: list[tuple[float, float]],
    bending_mode: float,
    min_freq: float,
    max_freq: float,
) -> list[tuple[float, float]]:
    TOL = 1e-12
    valid: list[tuple[float, float]] = []
    for b, u in combos:
        sel = (np.abs(df["Biasfeld_mT"] - b) < TOL) & (np.abs(df["u_ex_V"] - u) < TOL)
        if "BendingMode" in df.columns:
            sel = sel & (df["BendingMode"] == bending_mode)

        if not sel.any():
            print(f"[WARN] Combination not present in data: B={b}, u={u} -> skip")
            continue

        freqs = df.loc[sel, "Frequenz_Hz"].values.astype(float)
        mask = (freqs >= min_freq - TOL) & (freqs <= max_freq + TOL)
        if not np.any(mask):
            print(
                f"[WARN] Combination B={b}, u={u} has no points in {min_freq}..{max_freq} Hz -> skip"
            )
            continue

        valid.append((b, u))
    return valid


def _find_tables_dir(run_dir: Path) -> Path:
    """Locate the latest figures session that has a tables/ subfolder."""
    surrogate_root = run_dir.parent.parent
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
    return sessions[0] / "tables"


def _select_percentile_combos(
    run_dir: Path,
    col: str,
    percentiles: list[float] | None = None,
) -> list[tuple[float, float]]:
    """Select curves closest to the given percentiles by `col` from the curve-level errors CSV."""
    if percentiles is None:
        percentiles = [5.0, 40.0, 95.0]
    tbl_dir = _find_tables_dir(run_dir)
    candidates = sorted(
        tbl_dir.glob("curve_level_errors__nrmse_multi*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No curve-level errors CSV found under: {tbl_dir}")

    df = pd.read_csv(candidates[0]).dropna(subset=["BiasField_mT", "u_ex_V", col])
    df = df.sort_values(col).reset_index(drop=True)
    n_curves = len(df)
    combos = []
    for p in percentiles:
        idx = int(round((p / 100.0) * (n_curves - 1)))
        idx = max(0, min(idx, n_curves - 1))
        row = df.iloc[idx]
        combos.append((float(row["BiasField_mT"]), float(row["u_ex_V"])))
        print(
            f"[INFO] P{p:.0f} ({col}): B={row['BiasField_mT']:.3f} mT, "
            f"u={row['u_ex_V']:.3f} V, {col}={row[col]:.4f}%"
        )
    return combos


def _select_worst_combos(
    run_dir: Path,
    n: int,
    col: str,
) -> list[tuple[float, float]]:
    """Select the N worst (highest) curves according to column `col`.

    Expects the analyze.py output: curve_level_errors__nrmse_multi*.csv
    """
    if n <= 0:
        return []

    tbl_dir = _find_tables_dir(run_dir)
    candidates = sorted(
        tbl_dir.glob("curve_level_errors__nrmse_multi*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No curve-level errors CSV found under: {tbl_dir}")

    df = pd.read_csv(candidates[0])
    if col not in df.columns:
        raise KeyError(
            f"Column '{col}' not found in {candidates[0]}. Available: {list(df.columns)}"
        )

    df = df.sort_values(col, ascending=False).dropna(subset=["BiasField_mT", "u_ex_V"])
    df = df.head(n)
    combos = list(zip(df["BiasField_mT"].astype(float), df["u_ex_V"].astype(float)))
    return combos


def main():
    args = parse_args()

    if args.no_include_prediction:
        include_prediction = False
    else:
        include_prediction = True

    if args.min_freq < 0:
        raise ValueError("min-freq must be >= 0.")
    if args.min_freq >= args.max_freq:
        raise ValueError("min-freq must be < max-freq.")

    combos_phase = _parse_combo_args(args.combo_phase, DEFAULT_COMBOS_PHASE) if args.combo_phase else None
    combos_adm = _parse_combo_args(args.combo_adm, DEFAULT_COMBOS_ADM) if args.combo_adm else None

    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"run-dir does not exist: {run_dir}")
        surrogate_root = run_dir.parent.parent
    else:
        surrogate_root = args.output_dir.resolve()
        if not surrogate_root.exists():
            raise FileNotFoundError(f"output-dir does not exist: {surrogate_root}")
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

    cfg_path = latest_by_mtime(list(run_dir.glob("config_*.json")) + [run_dir / "config.json"])
    if cfg_path is None or not cfg_path.exists():
        raise FileNotFoundError(f"No config_*.json found in RUN_DIR: {run_dir}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    feature_names = cfg.get("feature_names") or [
        "Biasfeld_mT",
        "u_ex_V",
        "Frequenz_Hz",
        "BendingMode",
    ]

    model_path = find_model_file(run_dir)

    scaler_x = run_dir / "scaler_X.pkl"
    scaler_y = run_dir / "scaler_Y.pkl"
    if not scaler_x.exists() or not scaler_y.exists():
        raise FileNotFoundError(f"Scalers not found in: {run_dir}")

    model = load_model(model_path)
    scaler_X = joblib.load(scaler_x)
    scaler_Y = joblib.load(scaler_y)

    if args.data_path is not None:
        csv_raw = args.data_path.resolve()
    else:
        cfg_data = cfg.get("data_path")
        csv_raw = Path(cfg_data).resolve() if cfg_data else DEFAULT_DATA_PATH.resolve()

    if not csv_raw.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_raw}\n"
            "Provide --data-path or place data/admittance_curves.csv in data/."
        )

    analysis_root = figures_session
    out_dir_phase = analysis_root / "pairwise_multi_phase"
    out_dir_adm = analysis_root / "pairwise_multi_adm"
    out_dir_phase.mkdir(parents=True, exist_ok=True)
    out_dir_adm.mkdir(parents=True, exist_ok=True)

    set_illustrator_rcparams(dpi=600, label_font=11, tick_font=10, legend_font=10)

    need_cols = ["Biasfeld_mT", "u_ex_V", "Frequenz_Hz", "Ymeas", "Phase_rad"]
    usecols_set = set(need_cols + (["BendingMode"] if "BendingMode" in feature_names else []))

    df = pd.read_csv(csv_raw, usecols=lambda c: c in usecols_set)
    for c in need_cols:
        if c not in df.columns:
            df[c] = np.nan

    if "BendingMode" in feature_names and "BendingMode" not in df.columns:
        df["BendingMode"] = float(args.bending_mode)

    df = df.dropna(subset=["Biasfeld_mT", "u_ex_V", "Frequenz_Hz"]).reset_index(drop=True)

    test_idx_path = run_dir / "test_idx_multi_bm2.npy"
    if test_idx_path.exists():
        try:
            test_idx = np.load(test_idx_path)
            df = df.iloc[test_idx].reset_index(drop=True)
            print(f"[INFO] Restricted plotting data to test indices ({test_idx_path}).")
        except Exception as e:
            print(f"[WARN] Could not restrict to test indices ({test_idx_path}): {e}")

    if combos_phase is None:
        combos_phase = _select_percentile_combos(run_dir, col="NRMSE_pct_phase")
    if combos_adm is None:
        combos_adm = _select_percentile_combos(run_dir, col="NRMSE_pct_adm")

    if args.worst_n > 0:
        combos = _select_worst_combos(
            run_dir=run_dir,
            n=args.worst_n,
            col=args.worst_col,
        )
        if not combos:
            raise RuntimeError("No worst curves found to plot (check the curve-level errors CSV).")
        combos_phase = combos_adm = combos

    valid_phase = _filter_valid_combos(
        df,
        combos_phase,
        bending_mode=float(args.bending_mode),
        min_freq=float(args.min_freq),
        max_freq=float(args.max_freq),
    )
    valid_adm = _filter_valid_combos(
        df,
        combos_adm,
        bending_mode=float(args.bending_mode),
        min_freq=float(args.min_freq),
        max_freq=float(args.max_freq),
    )

    if not valid_phase:
        raise RuntimeError("No valid PHASE combinations found (check data/frequency range).")
    if not valid_adm:
        raise RuntimeError("No valid ADMITTANCE combinations found (check data/frequency range).")

    plot_multi_combinations(
        df=df,
        combinations=valid_phase,
        model=model,
        scaler_X=scaler_X,
        scaler_Y=scaler_Y,
        feature_names=feature_names,
        kind="phase",
        include_prediction=include_prediction,
        out_dir=out_dir_phase,
        bending_mode=float(args.bending_mode),
        min_freq=float(args.min_freq),
        max_freq=float(args.max_freq),
        figsize=(3.5, 2.17),
        dpi=600,
    )

    plot_multi_combinations(
        df=df,
        combinations=valid_adm,
        model=model,
        scaler_X=scaler_X,
        scaler_Y=scaler_Y,
        feature_names=feature_names,
        kind="admittance",
        include_prediction=include_prediction,
        out_dir=out_dir_adm,
        bending_mode=float(args.bending_mode),
        min_freq=float(args.min_freq),
        max_freq=float(args.max_freq),
        figsize=(3.5, 2.17),
        dpi=600,
    )

    print("Completed: phase and admittance figures were generated.")


if __name__ == "__main__":
    main()
