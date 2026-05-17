"""Predicted-vs-true scatter for a chosen split."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from me_sensor.common.plotting import apply_illustrator_style, save_figure_formats
from me_sensor.noise.plot_common import (
    EPS,
    default_output_root,
    default_run_dir,
    load_split_predictions,
    make_output_dir,
)

apply_illustrator_style()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parity plot for train_fit_1overf_mlp predictions.")
    p.add_argument("--run-dir", type=Path, default=default_run_dir())
    p.add_argument("--predictions-csv", type=Path, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--pred-delimiter", type=str, default=";")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--basename", type=str, default="noise_parity_loglog")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (default_output_root(run_dir) / "parity").resolve()
    )
    make_output_dir(out_dir)

    df = load_split_predictions(
        run_dir=run_dir,
        predictions_csv=args.predictions_csv,
        split=args.split,
        delimiter=args.pred_delimiter,
    )

    # Match original parity method:
    # log10 transform -> normalize by truth log10 min/max -> parity on [0,1].
    y_true = np.maximum(df["y_true_v_per_sqrt_hz"].to_numpy(dtype=float), EPS)
    y_pred = np.maximum(df["y_pred_v_per_sqrt_hz"].to_numpy(dtype=float), EPS)
    yt_log = np.log10(y_true)
    yp_log = np.log10(y_pred)

    y_min = float(np.min(yt_log))
    y_max = float(np.max(yt_log))
    rng = max(y_max - y_min, 1e-12)
    yt_norm = (yt_log - y_min) / rng
    yp_norm = (yp_log - y_min) / rng

    ss_res = float(np.sum((yt_log - yp_log) ** 2))
    ss_tot = float(np.sum((yt_log - float(np.mean(yt_log))) ** 2))
    r2_log = float("nan") if ss_tot <= 0 else 1.0 - ss_res / ss_tot

    fig, ax = plt.subplots(figsize=(3.37, 3.37))
    ax.scatter(yt_norm, yp_norm, s=8, alpha=0.40, linewidths=0, edgecolors="none")
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=0.75, zorder=2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Normalized measured NSD")
    ax.set_ylabel("Normalized predicted NSD")
    ax.tick_params(which="major", direction="in", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax.tick_params(which="minor", direction="in", top=True, right=True)
    ax.grid(False)
    ax.text(
        0.05,
        0.95,
        f"$R^2={r2_log:.3f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85),
    )
    fig.tight_layout(pad=0.2)
    save_figure_formats(fig, out_dir / args.basename, dpi=600)
    plt.close(fig)

    print(f"Saved: {out_dir / (args.basename + '.png')}")
    print(f"Saved: {out_dir / (args.basename + '.svg')}")
    print(f"Saved: {out_dir / (args.basename + '.pdf')}")


if __name__ == "__main__":
    main()
