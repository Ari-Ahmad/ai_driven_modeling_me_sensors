"""Normalized parity plots (measured vs. predicted) for admittance and phase."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import load_model

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "nature", "bright", "no-latex"])
except Exception:
    pass


DEFAULT_OUTPUT_DIR = Path("outputs/admittance")
DEFAULT_AUTO_RUN = "latest"

XTEST_NAME = "X_test_multi_bm2.npy"
YTEST_NAME = "Y_test_multi_bm2.npy"
SCALER_X_RUN = "scaler_X.pkl"
SCALER_Y_RUN = "scaler_Y.pkl"

# APL one-column figure size (inches).
ONE_COL = 3.37
BASE_FONT_SIZE = 8
LINEWIDTH_JOURNAL = 0.75
R2_FONT_SIZE = BASE_FONT_SIZE

LEGEND_LOC = "lower right"

SCATTER_S = 8
SCATTER_ALPHA = 0.40
SCATTER_MARKER = "o"
SCATTER_EDGE = "none"
SCATTER_RASTERIZED = True

DEFAULT_PHASE_CLIP_DEG = 90.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Create normalized parity plots (measured vs predicted) for admittance & phase."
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
        help="Figures session directory; defaults to <output-dir>/figures/<new-ts>/.",
    )
    ap.add_argument(
        "--auto-run",
        type=str,
        default=DEFAULT_AUTO_RUN,
        choices=["latest", "best_val_loss"],
        help="If --run-dir is not provided: selects which run is used from output-dir.",
    )
    ap.add_argument("--save-svg", action="store_true", help="If set, also saves SVG + PDF.")
    ap.add_argument("--no-save-svg", action="store_true", help="If set, exports PNG only.")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Quick preview mode (lower DPI, optionally larger fonts).",
    )
    ap.add_argument(
        "--phase-clip-deg",
        type=float,
        default=DEFAULT_PHASE_CLIP_DEG,
        help="Phase points are filtered for parity: abs(true)<=clip and abs(pred)<=clip. Default=90.",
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


def find_model_file(run_dir: Path) -> Path:
    candidates = list(run_dir.glob("model_*.keras")) + list(run_dir.glob("model_*.h5"))
    if not candidates:
        candidates = list(run_dir.glob("*.keras")) + list(run_dir.glob("*.h5"))
    m = latest_by_mtime(candidates)
    if not m:
        raise FileNotFoundError(f"No model (.keras/.h5) found in RUN_DIR: {run_dir}")
    return m


def load_test_arrays(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    xt = run_dir / XTEST_NAME
    yt = run_dir / YTEST_NAME
    if not xt.exists() or not yt.exists():
        raise FileNotFoundError(f"X_test/Y_test not found in: {run_dir}")
    return np.load(xt), np.load(yt)


def load_scalers(run_dir: Path):
    sx = run_dir / SCALER_X_RUN
    sy = run_dir / SCALER_Y_RUN
    if not sx.exists() or not sy.exists():
        raise FileNotFoundError(f"Scalers not found in: {run_dir}")
    return joblib.load(sx), joblib.load(sy)


def save_png_svg_pdf(fig, out_base: Path, dpi: int, save_svg: bool) -> None:
    out_base = out_base.with_suffix("")

    png = out_base.with_suffix(".png")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    print(f"[INFO] Saved PNG: {png}")

    if save_svg:
        svg = out_base.with_suffix(".svg")
        fig.savefig(
            svg,
            bbox_inches="tight",
            pad_inches=0.02,
            format="svg",
            metadata={"Creator": "Matplotlib editable SVG export"},
        )
        print(f"[INFO] Saved SVG: {svg}")

        pdf = out_base.with_suffix(".pdf")
        fig.savefig(
            pdf,
            bbox_inches="tight",
            pad_inches=0.02,
            format="pdf",
            dpi=dpi,
            metadata={"Creator": "Matplotlib editable PDF export"},
        )
        print(f"[INFO] Saved PDF: {pdf}")


def nrmse_pct(true: np.ndarray, pred: np.ndarray) -> float:
    mse = mean_squared_error(true, pred)
    rmse = float(np.sqrt(mse))
    rms_true = float(np.sqrt(np.mean(true**2))) if np.any(np.abs(true) > 0) else 1e-15
    return 100.0 * (rmse / max(rms_true, 1e-15))


def normalize_minmax_pair(true: np.ndarray, pred: np.ndarray):
    """Min-max normalize both arrays using limits derived from `true` only."""
    finite_true = np.asarray(true).flatten()
    if not np.any(np.isfinite(finite_true)):
        minv, maxv = 0.0, 1.0
    else:
        minv = float(np.nanmin(finite_true))
        maxv = float(np.nanmax(finite_true))

    if not np.isfinite(minv) or not np.isfinite(maxv):
        minv, maxv = 0.0, 1.0

    if np.isclose(maxv, minv):
        delta = max(abs(minv) * 0.1, 0.5)
        minv -= delta
        maxv += delta

    denom = maxv - minv
    true_n = (true - minv) / denom
    pred_n = (pred - minv) / denom
    return true_n, pred_n, minv, maxv


def pretty_tick_labels(ticks: np.ndarray) -> list[str]:
    labels = []
    for t in ticks:
        if np.isclose(t, 0.0):
            labels.append("0")
        elif np.isclose(t, 1.0):
            labels.append("1")
        else:
            labels.append(f"{t:.2f}".rstrip("0").rstrip("."))
    return labels


def finalize_parity_ax(ax, xlabel: str, ylabel: str, ticks_base: np.ndarray):
    ax.tick_params(axis="both", which="major", labelsize=BASE_FONT_SIZE)
    ax.set_xlabel(xlabel, fontsize=BASE_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=BASE_FONT_SIZE)

    ax.set_xticks(ticks_base)
    ax.set_yticks(ticks_base)
    ax.set_xticklabels(pretty_tick_labels(ticks_base))
    ax.set_yticklabels(pretty_tick_labels(ticks_base))
    ax.grid(False)

    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks_base))
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks_base))


def main():
    args = parse_args()

    if args.no_save_svg:
        save_svg = False
    elif args.save_svg:
        save_svg = True
    else:
        save_svg = True

    dpi = 300
    figsize_panel = (ONE_COL, ONE_COL)
    if args.quick:
        dpi = 150
        figsize_panel = (4.0, 4.0)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": BASE_FONT_SIZE,
            "axes.titlesize": BASE_FONT_SIZE,
            "axes.labelsize": BASE_FONT_SIZE,
            "xtick.labelsize": BASE_FONT_SIZE,
            "ytick.labelsize": BASE_FONT_SIZE,
            "legend.fontsize": BASE_FONT_SIZE,
            "lines.linewidth": LINEWIDTH_JOURNAL,
            "axes.linewidth": LINEWIDTH_JOURNAL,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": dpi,
            "figure.dpi": dpi,
        }
    )

    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"RUN_DIR does not exist: {run_dir}")
        # run_dir is checkpoints/<ts>/; surrogate root is two levels up.
        surrogate_root = run_dir.parent.parent
    else:
        surrogate_root = args.output_dir.resolve()
        if not surrogate_root.exists():
            raise FileNotFoundError(f"OUTPUT_DIR does not exist: {surrogate_root}")
        run_dir = pick_run_dir(surrogate_root, mode=args.auto_run)

    if args.figures_dir is not None:
        figures_session = args.figures_dir.resolve()
    else:
        from datetime import datetime as _dt

        ts = _dt.now().strftime("%Y-%m-%d_%H-%M-%S")
        figures_session = surrogate_root / "figures" / ts
    fig_root = figures_session / "parity"
    fig_root.mkdir(parents=True, exist_ok=True)

    model_path = find_model_file(run_dir)
    model = load_model(model_path)
    scaler_X, scaler_Y = load_scalers(run_dir)
    X_test, Y_test = load_test_arrays(run_dir)

    print("=== Inputs ===")
    print("RUN_DIR     :", run_dir)
    print("MODEL_PATH  :", model_path)
    print("X_test shape:", X_test.shape)
    print("Y_test shape:", Y_test.shape)
    print("FIG_ROOT    :", fig_root)
    print("=============")

    X_test_scaled = scaler_X.transform(X_test)
    pred_scaled = model.predict(X_test_scaled, verbose=0)

    if isinstance(pred_scaled, (list, tuple)):
        adm_pred_scaled = np.asarray(pred_scaled[0]).reshape(-1, 1)
        phase_pred_scaled = np.asarray(pred_scaled[1]).reshape(-1, 1)
        Y_pred_scaled = np.hstack([adm_pred_scaled, phase_pred_scaled])
    else:
        Y_pred_scaled = np.asarray(pred_scaled)
        if Y_pred_scaled.ndim == 1:
            Y_pred_scaled = Y_pred_scaled.reshape(-1, 1)

    try:
        Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
    except Exception:
        arr = np.asarray(Y_pred_scaled)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] == 2:
            Y_pred = scaler_Y.inverse_transform(arr)
        else:
            # Per-dim inverse: zero out non-target columns so the scaler accepts the shape.
            Y_pred = np.zeros((arr.shape[0], 2))
            for i in range(min(arr.shape[1], 2)):
                tmp = np.zeros((arr.shape[0], 2))
                tmp[:, i] = arr[:, i]
                try:
                    inv = scaler_Y.inverse_transform(tmp)[:, i]
                except Exception:
                    inv = arr[:, i]
                Y_pred[:, i] = inv

    Y_test_orig = np.asarray(Y_test).reshape(Y_pred.shape)

    adm_true = Y_test_orig[:, 0].astype(float)
    phase_true = Y_test_orig[:, 1].astype(float)
    adm_pred = Y_pred[:, 0].astype(float)
    phase_pred = Y_pred[:, 1].astype(float)

    r2_adm = float(r2_score(adm_true, adm_pred))
    r2_phase = float(r2_score(phase_true, phase_pred))
    nrmse_adm = float(nrmse_pct(adm_true, adm_pred))
    nrmse_phase = float(nrmse_pct(phase_true, phase_pred))

    print(f"[METRICS] Admittance: R2={r2_adm:.4f}, nRMSE%={nrmse_adm:.3f}")
    print(f"[METRICS] Phase     : R2={r2_phase:.4f}, nRMSE%={nrmse_phase:.3f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticks_base = np.linspace(0.0, 1.0, 5)

    adm_t_n, adm_p_n, _, _ = normalize_minmax_pair(adm_true, adm_pred)

    fig, ax = plt.subplots(figsize=figsize_panel)
    sc = ax.scatter(
        adm_t_n,
        adm_p_n,
        s=SCATTER_S,
        alpha=SCATTER_ALPHA,
        marker=SCATTER_MARKER,
        linewidths=0,
        edgecolors=SCATTER_EDGE,
        rasterized=SCATTER_RASTERIZED,
        zorder=1,
        label="Data points",
    )
    (ln,) = ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="k",
        linewidth=LINEWIDTH_JOURNAL,
        zorder=2,
        label="x=y",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")

    finalize_parity_ax(
        ax, "Normalized Measured |Y|", "Normalized Predicted |Y|", ticks_base=ticks_base
    )
    ax.legend(handles=[sc, ln], loc=LEGEND_LOC, frameon=False, markerscale=0.8)

    ax.text(
        0.05,
        0.95,
        f"$R^2={r2_adm:.4f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=R2_FONT_SIZE,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85),
        zorder=3,
    )

    fig.tight_layout()
    save_png_svg_pdf(
        fig, fig_root / f"parity_admittance_normalized_{ts}", dpi=dpi, save_svg=save_svg
    )
    plt.close(fig)

    clip = float(args.phase_clip_deg)
    mask = (np.abs(phase_true) <= clip) & (np.abs(phase_pred) <= clip)
    kept = int(np.count_nonzero(mask))
    total = int(phase_true.shape[0])

    if kept == 0:
        print(
            f"[WARN] Phase plot skipped: no values within +/-{clip} deg (removed: {total}/{total})."
        )
    else:
        pt = phase_true[mask]
        pp = phase_pred[mask]

        r2_phase_plot = float(r2_score(pt, pp))
        nrmse_phase_plot = float(nrmse_pct(pt, pp))
        print(
            f"[METRICS] Phase (filtered +/-{clip} deg): R2={r2_phase_plot:.4f}, nRMSE%={nrmse_phase_plot:.3f} "
            f"(kept {kept}/{total})"
        )

        pt_n, pp_n, _, _ = normalize_minmax_pair(pt, pp)

        fig, ax = plt.subplots(figsize=figsize_panel)
        sc = ax.scatter(
            pt_n,
            pp_n,
            s=SCATTER_S,
            alpha=SCATTER_ALPHA,
            marker=SCATTER_MARKER,
            linewidths=0,
            edgecolors=SCATTER_EDGE,
            rasterized=SCATTER_RASTERIZED,
            zorder=1,
            label="Data points",
        )
        (ln,) = ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="k",
            linewidth=LINEWIDTH_JOURNAL,
            zorder=2,
            label="x=y",
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")

        finalize_parity_ax(
            ax, "Normalized Measured Phase", "Normalized Predicted Phase", ticks_base=ticks_base
        )
        ax.legend(handles=[sc, ln], loc=LEGEND_LOC, frameon=False, markerscale=0.8)

        ax.text(
            0.05,
            0.95,
            f"$R^2={r2_phase:.4f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=R2_FONT_SIZE,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85),
            zorder=3,
        )

        fig.tight_layout()
        save_png_svg_pdf(
            fig, fig_root / f"parity_phase_normalized_{ts}", dpi=dpi, save_svg=save_svg
        )
        plt.close(fig)

    print(f"[DONE] Files in directory: {fig_root}")


if __name__ == "__main__":
    main()
