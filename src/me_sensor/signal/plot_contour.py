#!/usr/bin/env python3
"""Predicted-signal contour map over a Biasfield x Voltage grid."""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings("ignore")

USE_TF = True
try:
    from tensorflow.keras.models import load_model as keras_load_model  # type: ignore
except Exception:
    USE_TF = False


DEFAULT_DATA_CSV = Path("data/signal_training_data.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/signal")
DEFAULT_OUT_SUBDIR = "contour"
DEFAULT_OUT_BASENAME = "pred_signal_contour_pub_illustrator"

DEFAULT_BIAS_MIN = 0.075
DEFAULT_BIAS_MAX = 0.175
DEFAULT_BIAS_STEP = 0.0025

DEFAULT_VOLT_MIN = 0.005
DEFAULT_VOLT_MAX = 0.45
DEFAULT_VOLT_STEP = 0.005

DEFAULT_N_LEVELS = 15
DEFAULT_DRAW_CONTOUR_LINES = True

DEFAULT_FIXED_COLOR_SCALE = True
DEFAULT_VMIN_PCTL = 0.0
DEFAULT_VMAX_PCTL = 100.0

DEFAULT_COLORBAR_ON_TOP = True
DEFAULT_COLORBAR_NBINS = 3
DEFAULT_COLORBAR_LABEL = "Predicted Signal [V]"

plt.rcParams.update(
    {
        "text.usetex": False,
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "figure.dpi": 300,
    }
)

FIGSIZE = (2.0, 2.5)


def save_figure_formats(fig, path_base: Path, dpi: int = 600) -> None:
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_base) + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(str(path_base) + ".svg", bbox_inches="tight")
    fig.savefig(str(path_base) + ".pdf", bbox_inches="tight")
    print(f"[INFO] Exported: {path_base}.(png|svg|pdf)")


def pick_run_dir(output_dir: Path) -> Path:
    ckpt_root = Path(output_dir) / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No checkpoints/ directory in: {output_dir}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint runs in: {ckpt_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_model_generic(model_run_dir: Path) -> tuple[str | None, Any]:
    model_run_dir = Path(model_run_dir)
    model_keras_path = model_run_dir / "mlp_signal_model.keras"
    model_skl_path = model_run_dir / "mlp_signal_model_sklearn.joblib"

    if model_skl_path.exists():
        try:
            m = joblib.load(str(model_skl_path))
            print("[INFO] Loaded sklearn model:", model_skl_path)
            return "sklearn", m
        except Exception as e:
            print("[WARN] Could not load sklearn model:", e)

    if model_keras_path.exists():
        if not USE_TF:
            print("[WARN] Keras model exists but TensorFlow is not available in this env.")
        else:
            try:
                m = keras_load_model(str(model_keras_path), compile=False)
                print("[INFO] Loaded keras model:", model_keras_path)
                return "keras", m
            except Exception as e:
                print("[WARN] Could not load keras model:", e)

    return None, None


def load_scalers(model_run_dir: Path):
    model_run_dir = Path(model_run_dir)
    scaler_X = None
    scaler_y = None

    pX = model_run_dir / "scaler_X.pkl"
    pY = model_run_dir / "scaler_y.pkl"
    if pX.exists():
        try:
            scaler_X = joblib.load(str(pX))
            print("[INFO] Loaded scaler_X:", pX)
        except Exception as e:
            print("[WARN] Could not load scaler_X:", e)
    if pY.exists():
        try:
            scaler_y = joblib.load(str(pY))
            print("[INFO] Loaded scaler_y:", pY)
        except Exception as e:
            print("[WARN] Could not load scaler_y:", e)

    return scaler_X, scaler_y


def predict_with_model(model_type: str, model, X_in: np.ndarray) -> np.ndarray:
    if model_type == "keras":
        return model.predict(X_in.astype(np.float32), verbose=0).ravel()
    return np.array(model.predict(X_in)).ravel()


def build_grid(bmin: float, bmax: float, bstep: float, vmin: float, vmax: float, vstep: float):
    b_vals = np.round(np.arange(bmin, bmax + 1e-12, bstep), 6)
    v_vals = np.round(np.arange(vmin, vmax + 1e-12, vstep), 6)
    B, V = np.meshgrid(b_vals, v_vals, indexing="ij")
    return b_vals, v_vals, B, V


def predict_signal_grid(
    model_type: str, model, scaler_X, scaler_y, B: np.ndarray, V: np.ndarray
) -> np.ndarray:
    X_raw = np.stack([B.ravel(), V.ravel()], axis=1).astype(np.float32)
    X_in = scaler_X.transform(X_raw) if scaler_X is not None else X_raw
    preds = predict_with_model(model_type, model, X_in)

    if scaler_y is not None:
        try:
            preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        except Exception:
            pass

    return preds.reshape(B.shape)


def add_colorbar_top(
    fig,
    ax,
    mappable,
    on_top: bool,
    nbins: int,
    label: str,
):
    if on_top:
        try:
            cbar = fig.colorbar(
                mappable,
                ax=ax,
                orientation="horizontal",
                location="top",
                pad=0.10,
                fraction=0.08,
                aspect=30,
            )
        except TypeError:
            # `location="top"` was added later; fall back to manual axis placement.
            cbar = fig.colorbar(
                mappable,
                ax=ax,
                orientation="horizontal",
                pad=0.10,
                fraction=0.08,
                aspect=30,
            )
            cbar.ax.xaxis.set_ticks_position("top")
            cbar.ax.xaxis.set_label_position("top")
    else:
        cbar = fig.colorbar(mappable, ax=ax)

    cbar.set_label(label, labelpad=6)
    cbar.locator = MaxNLocator(nbins=int(max(1, nbins)))
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=9)
    return cbar


def plot_pred_signal_contour(
    B: np.ndarray,
    V: np.ndarray,
    S_pred: np.ndarray,
    out_base: Path,
    n_levels: int,
    draw_contour_lines: bool,
    fixed_color_scale: bool,
    vmin_pctl: float,
    vmax_pctl: float,
    colorbar_on_top: bool,
    colorbar_nbins: int,
    colorbar_label: str,
    cmap: str = "viridis",
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)

    if fixed_color_scale:
        vmin = float(np.nanpercentile(S_pred, vmin_pctl))
        vmax = float(np.nanpercentile(S_pred, vmax_pctl))
        norm = plt.Normalize(vmin, vmax)
        cf = ax.contourf(B, V, S_pred, levels=int(n_levels), cmap=cmap, norm=norm)
    else:
        cf = ax.contourf(B, V, S_pred, levels=int(n_levels), cmap=cmap)

    if draw_contour_lines:
        ax.contour(B, V, S_pred, levels=int(n_levels), colors="k", linewidths=0.6, alpha=0.6)

    add_colorbar_top(
        fig,
        ax,
        cf,
        on_top=bool(colorbar_on_top),
        nbins=int(colorbar_nbins),
        label=str(colorbar_label),
    )

    ax.set_xlabel("Biasfield [mT]")
    ax.set_ylabel("Voltage [V]")
    ax.invert_xaxis()

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax.grid(False)

    fig.tight_layout(pad=0.3)
    save_figure_formats(fig, out_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Create predicted signal contour map (Biasfield x Voltage) (repo-friendly)."
    )

    ap.add_argument(
        "--data-csv",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help="Optional data CSV path (default: data/signal_training_data.csv). Only checked for existence if provided.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Surrogate output root (default: outputs/signal)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Specific checkpoint run dir. Default: latest under <output-dir>/checkpoints/.",
    )
    ap.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Specific figures session dir. Default: latest under <output-dir>/figures/.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"Optional output directory. Default: <figures-dir>/{DEFAULT_OUT_SUBDIR}",
    )
    ap.add_argument(
        "--out-basename",
        type=str,
        default=DEFAULT_OUT_BASENAME,
        help=f"Base filename without extension (default: {DEFAULT_OUT_BASENAME})",
    )

    ap.add_argument("--bias-min", type=float, default=DEFAULT_BIAS_MIN)
    ap.add_argument("--bias-max", type=float, default=DEFAULT_BIAS_MAX)
    ap.add_argument("--bias-step", type=float, default=DEFAULT_BIAS_STEP)

    ap.add_argument("--volt-min", type=float, default=DEFAULT_VOLT_MIN)
    ap.add_argument("--volt-max", type=float, default=DEFAULT_VOLT_MAX)
    ap.add_argument("--volt-step", type=float, default=DEFAULT_VOLT_STEP)

    ap.add_argument("--levels", type=int, default=DEFAULT_N_LEVELS)
    ap.add_argument(
        "--contour-lines", action=argparse.BooleanOptionalAction, default=DEFAULT_DRAW_CONTOUR_LINES
    )

    ap.add_argument(
        "--fixed-color-scale",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FIXED_COLOR_SCALE,
    )
    ap.add_argument("--vmin-pctl", type=float, default=DEFAULT_VMIN_PCTL)
    ap.add_argument("--vmax-pctl", type=float, default=DEFAULT_VMAX_PCTL)

    ap.add_argument(
        "--colorbar-top", action=argparse.BooleanOptionalAction, default=DEFAULT_COLORBAR_ON_TOP
    )
    ap.add_argument("--colorbar-nbins", type=int, default=DEFAULT_COLORBAR_NBINS)
    ap.add_argument("--colorbar-label", type=str, default=DEFAULT_COLORBAR_LABEL)

    ap.add_argument(
        "--cmap", type=str, default="viridis", help="Matplotlib colormap (default: viridis)"
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if args.data_csv is not None:
        p = Path(args.data_csv)
        if not p.exists():
            print(f"[WARN] data-csv not found: {p} (not required for grid prediction, continuing)")

    output_dir = Path(args.output_dir).resolve()
    if args.run_dir is not None:
        model_run_dir = Path(args.run_dir).resolve()
    else:
        model_run_dir = pick_run_dir(output_dir)
    print("[INFO] Using model run dir:", model_run_dir)

    model_type, model = load_model_generic(model_run_dir)
    if model is None or model_type is None:
        raise SystemExit("No model found (neither sklearn nor keras).")

    scaler_X, scaler_y = load_scalers(model_run_dir)

    _, _, B, V = build_grid(
        bmin=float(args.bias_min),
        bmax=float(args.bias_max),
        bstep=float(args.bias_step),
        vmin=float(args.volt_min),
        vmax=float(args.volt_max),
        vstep=float(args.volt_step),
    )
    print(f"[INFO] Grid: {B.shape[0]} x {B.shape[1]}")

    S_pred = predict_signal_grid(model_type, model, scaler_X, scaler_y, B, V)
    print("[INFO] Grid prediction done.")

    if args.out_dir is not None:
        out_dir = Path(args.out_dir).resolve()
    elif args.figures_dir is not None:
        out_dir = Path(args.figures_dir).resolve() / DEFAULT_OUT_SUBDIR
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_dir = (output_dir / "figures" / ts / DEFAULT_OUT_SUBDIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    out_base = out_dir / args.out_basename
    plot_pred_signal_contour(
        B,
        V,
        S_pred,
        out_base=out_base,
        n_levels=int(args.levels),
        draw_contour_lines=bool(args.contour_lines),
        fixed_color_scale=bool(args.fixed_color_scale),
        vmin_pctl=float(args.vmin_pctl),
        vmax_pctl=float(args.vmax_pctl),
        colorbar_on_top=bool(args.colorbar_top),
        colorbar_nbins=int(args.colorbar_nbins),
        colorbar_label=str(args.colorbar_label),
        cmap=str(args.cmap),
    )

    print("\nDone! Contour map saved under:")
    print("   ", out_dir.resolve())


if __name__ == "__main__":
    main()
