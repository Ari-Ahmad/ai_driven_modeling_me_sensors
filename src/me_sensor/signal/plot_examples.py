#!/usr/bin/env python3
"""Plot Signal vs Biasfield/Voltage for selected voltages, comparing measurements and ANN."""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt

from me_sensor.common.parsing import parse_float_list

warnings.filterwarnings("ignore")

USE_TF = True
try:
    from tensorflow.keras.models import load_model as keras_load_model  # type: ignore
except Exception:
    USE_TF = False


DEFAULT_DATA_CSV = Path("data/signal_training_data.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/signal")
DEFAULT_OUT_SUBDIR = "examples"

DEFAULT_OUT_BASENAME = "signal_vs_biasfield_pub_illustrator"

# Empty list means: plot all voltages present in the dataset.
DEFAULT_VOLTAGES = []
DEFAULT_ATOL = 1e-6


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

FIGSIZE = (4.5, 3.2)

MS_MEAS = 120
MS_PRED = 105

ALPHA_MEAS = 0.9
ALPHA_PRED = 0.9
LABELSIZE = 10
LEGENDSIZE = 9


def save_figure_formats(fig, path_base: Path, dpi: int = 600) -> None:
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(str(path_base) + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(str(path_base) + ".svg", bbox_inches="tight")
    fig.savefig(str(path_base) + ".pdf", bbox_inches="tight")
    print(f"[INFO] Saved: {path_base}.(png|svg|pdf)")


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
                m = keras_load_model(str(model_keras_path))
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


def select_voltage(df: pd.DataFrame, v: float, atol: float = 1e-6) -> pd.DataFrame:
    mask = np.isclose(
        pd.to_numeric(df["Voltage_V"], errors="coerce").to_numpy(dtype=float),
        float(v),
        atol=float(atol),
    )
    return df.loc[mask].copy()


def ensure_predictions(
    df: pd.DataFrame, model_run_dir: Path, atol: float, try_load_model_if_no_pred: bool = True
) -> pd.DataFrame:
    """Return df with `pred_Signal_V`, computing predictions on the fly if absent."""
    if "pred_Signal_V" in df.columns:
        df["pred_Signal_V"] = pd.to_numeric(df["pred_Signal_V"], errors="coerce")
        return df

    if not try_load_model_if_no_pred:
        raise ValueError("Column 'pred_Signal_V' missing and model loading disabled.")

    print("[INFO] 'pred_Signal_V' missing -> loading model to compute predictions ...")
    print("[INFO] Using model run dir:", model_run_dir)

    model_type, model = load_model_generic(model_run_dir)
    if model is None or model_type is None:
        raise FileNotFoundError(
            f"No model found. Looked for mlp_signal_model.keras or mlp_signal_model_sklearn.joblib under: {model_run_dir}"
        )

    scaler_X, scaler_y = load_scalers(model_run_dir)

    X_raw = df[["Biasfield_mT", "Voltage_V"]].to_numpy(dtype=np.float32)
    X_in = scaler_X.transform(X_raw) if scaler_X is not None else X_raw

    preds = predict_with_model(model_type, model, X_in)

    if scaler_y is not None:
        try:
            preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
        except Exception:
            pass

    df["pred_Signal_V"] = preds
    return df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Plot Signal vs Biasfield for selected voltages (meas + ANN) (repo-friendly)."
    )

    ap.add_argument(
        "--data-csv",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help="Input CSV with Biasfield_mT, Voltage_V, Signal_V (default: data/signal_training_data.csv)",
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
        help=f"Output directory. Default: <figures-dir>/{DEFAULT_OUT_SUBDIR}",
    )
    ap.add_argument(
        "--out-basename",
        type=str,
        default=DEFAULT_OUT_BASENAME,
        help=f"Base filename without extension (default: {DEFAULT_OUT_BASENAME})",
    )

    ap.add_argument(
        "--voltages",
        type=str,
        default=",".join(str(v) for v in DEFAULT_VOLTAGES),
        help="Comma-separated voltages to plot (default: 0.1,0.075,0.025)",
    )
    ap.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help="Absolute tolerance for Voltage_V matching (default: 1e-6)",
    )
    ap.add_argument(
        "--no-model",
        action="store_true",
        help="Do not load a model when pred_Signal_V is missing (error instead).",
    )
    ap.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["all", "train", "val", "test"],
        help="Which data split to plot (default: test). Requires *_indices.npy in model run dir.",
    )

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    inp = Path(args.data_csv)
    if not inp.exists():
        raise FileNotFoundError(f"Input CSV not found: {inp}")

    voltages = parse_float_list(args.voltages)

    output_dir = Path(args.output_dir).resolve()
    if args.run_dir is not None:
        model_run_dir = Path(args.run_dir).resolve()
    else:
        model_run_dir = pick_run_dir(output_dir)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir).resolve()
    elif args.figures_dir is not None:
        out_dir = Path(args.figures_dir).resolve() / DEFAULT_OUT_SUBDIR
    else:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_dir = (output_dir / "figures" / ts / DEFAULT_OUT_SUBDIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(inp)
    print("[INFO] Loaded CSV:", inp, "shape:", df.shape)

    for col in ["Biasfield_mT", "Voltage_V", "Signal_V"]:
        if col not in df.columns:
            sys.exit(f"Error: required column '{col}' missing. Found: {list(df.columns)}")

    df["Biasfield_mT"] = pd.to_numeric(df["Biasfield_mT"], errors="coerce")
    df["Voltage_V"] = pd.to_numeric(df["Voltage_V"], errors="coerce")
    df["Signal_V"] = pd.to_numeric(df["Signal_V"], errors="coerce")
    df = df.dropna(subset=["Biasfield_mT", "Voltage_V", "Signal_V"]).reset_index(drop=True)
    df["_row_id"] = np.arange(len(df), dtype=int)

    split = str(args.split).lower()
    if split != "all":
        idx_path = model_run_dir / f"{split}_indices.npy"
        if idx_path.exists():
            indices = np.load(str(idx_path)).astype(int)
            df = df[df["_row_id"].isin(indices)].reset_index(drop=True)
            print(f"[INFO] Filtered to split='{split}': {len(df)} samples.")
        else:
            print(f"[WARN] Split indices not found: {idx_path}. Using all data.")

    if not voltages:
        voltages = sorted(df["Voltage_V"].dropna().unique().tolist())
        print(f"[INFO] Using all voltages in dataset: {voltages}")

    df = ensure_predictions(
        df,
        model_run_dir=model_run_dir,
        atol=float(args.atol),
        try_load_model_if_no_pred=(not bool(args.no_model)),
    )

    subsets = [select_voltage(df, v, atol=float(args.atol)) for v in voltages]

    # One numbered entry per plotted row, ordered first by voltage then biasfield.
    numbered_points: list = []
    for sub in subsets:
        if sub.empty:
            continue
        for _, row in sub.sort_values("Biasfield_mT").iterrows():
            numbered_points.append(
                (len(numbered_points) + 1, row["Biasfield_mT"], row["Voltage_V"])
            )

    df_sorted = df.sort_values("Voltage_V").reset_index(drop=True)
    # Keep numbering consistent with the biasfield-axis figure.
    row_to_num = {
        (row["Biasfield_mT"], row["Voltage_V"]): num
        for num, bf, v in numbered_points
        for row in [{"Biasfield_mT": bf, "Voltage_V": v}]
    }

    def _make_figure_vs_voltage(log_scale: bool) -> None:
        fig, ax = plt.subplots(figsize=FIGSIZE)

        COLOR_MEAS = "#4477AA"
        COLOR_PRED = "#E69F00"

        y_meas = df_sorted["Signal_V"].to_numpy(dtype=float)
        y_pred = df_sorted["pred_Signal_V"].to_numpy(dtype=float)
        x = df_sorted["Voltage_V"].to_numpy(dtype=float)
        if log_scale:
            y_meas = np.abs(y_meas)
            y_pred = np.abs(y_pred)

        ax.scatter(
            x, y_meas, marker="o", s=MS_MEAS, alpha=ALPHA_MEAS, color=COLOR_MEAS, label="Measured"
        )
        ax.scatter(
            x,
            y_pred,
            marker="s",
            s=MS_PRED,
            alpha=ALPHA_PRED,
            color=COLOR_PRED,
            edgecolor="none",
            label="ANN",
        )

        for xi, yi, (_, row) in zip(x, y_meas, df_sorted.iterrows()):
            num = row_to_num.get((row["Biasfield_mT"], row["Voltage_V"]))
            if num is not None:
                ax.annotate(
                    str(num),
                    xy=(xi, yi),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=7,
                    ha="left",
                    va="bottom",
                    color="black",
                    zorder=6,
                )

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("|Signal| [V]", fontsize=LABELSIZE)
        else:
            ax.set_ylabel("Signal [V]", fontsize=LABELSIZE)
        ax.set_xlabel("Voltage [V]", fontsize=LABELSIZE)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        ax.grid(False)

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.05),
            frameon=False,
            ncol=3,
            columnspacing=1.4,
            handletextpad=0.6,
            fontsize=LEGENDSIZE,
        )
        plt.subplots_adjust(top=0.82)

        if numbered_points:
            header = "#   Voltage [V]   Biasfield [mT]"
            rows = [header, "-" * len(header)]
            for num, bf, v in numbered_points:
                rows.append(f"{num:<4}{v:<16.4f}{bf:.4f}")
            table_text = "\n".join(rows)
            n_rows = len(rows)
            line_height_inch = 0.115
            table_height_inch = n_rows * line_height_inch + 0.1
            fig_w, fig_h = fig.get_size_inches()
            fig.set_size_inches(fig_w, fig_h + table_height_inch)
            fig.tight_layout(
                pad=0.3, rect=[0, table_height_inch / (fig_h + table_height_inch), 1, 1]
            )
            fig.text(
                0.12,
                0.01,
                table_text,
                fontsize=6.5,
                verticalalignment="bottom",
                fontfamily="monospace",
            )

        suffix = "_log" if log_scale else ""
        save_figure_formats(fig, out_dir / (args.out_basename + "_vs_voltage" + suffix))
        plt.close(fig)

    _make_figure_vs_voltage(log_scale=True)

    print("\nDone! Outputs written to:")
    print("   ", out_dir.resolve())


if __name__ == "__main__":
    main()
