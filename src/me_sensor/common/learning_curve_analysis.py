"""Shared helpers for the per-surrogate learning-curve analyzers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from me_sensor.common.plotting import save_figure_formats

EPS = 1e-12
RAW_CSV_CANDIDATES: tuple[str, ...] = ("results_raw.csv", "learning_curve_raw_results.csv")

FIGSIZE = (2.15, 2.0)
FIGSIZE_WITH_TOP = (FIGSIZE[0], FIGSIZE[1] + 0.2)
LABELSIZE = 10
LEGENDSIZE = 9


def discover_latest_run_dir(out_root: Path) -> Path:
    """Return the most recent run folder under out_root that holds a raw CSV."""
    out_root = Path(out_root)

    if any((out_root / name).exists() for name in RAW_CSV_CANDIDATES):
        return out_root

    if not out_root.exists():
        return out_root

    candidates: list[Path] = []
    for d in out_root.iterdir():
        if d.is_dir() and any((d / name).exists() for name in RAW_CSV_CANDIDATES):
            candidates.append(d)

    if not candidates:
        return out_root

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pick_raw_csv(run_dir: Path) -> Path:
    for name in RAW_CSV_CANDIDATES:
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing raw CSV in {run_dir}. Tried: {', '.join(RAW_CSV_CANDIDATES)}")


def ensure_fraction_percent(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "fraction_percent" in df_raw.columns:
        return df_raw
    if "train_fraction_percent" in df_raw.columns:
        df_raw["fraction_percent"] = df_raw["train_fraction_percent"].astype(float)
        return df_raw
    if "fraction" in df_raw.columns:
        df_raw["fraction_percent"] = df_raw["fraction"].astype(float) * 100.0
        return df_raw
    if "train_fraction" in df_raw.columns:
        df_raw["fraction_percent"] = df_raw["train_fraction"].astype(float) * 100.0
        return df_raw
    if "reduction_pct" in df_raw.columns:
        df_raw["fraction_percent"] = df_raw["reduction_pct"].astype(float)
        return df_raw
    raise ValueError(
        "Could not infer fraction percent. Need one of: "
        "fraction_percent, train_fraction_percent, fraction, train_fraction, reduction_pct."
    )


def plot_metric(
    grouped: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_base: Path,
    color: str = "tab:blue",
    y_limits: tuple[float, float] | None = None,
    y_log: bool = False,
    n_samples: np.ndarray | pd.Series | None = None,
    top_xlabel: str = "Training samples",
) -> None:
    """Mean +/- std errorbar plot vs training fraction.

    If ``n_samples`` is provided, the secondary top x-axis is labelled with
    the corresponding training-sample counts at the same tick positions as
    the bottom axis. Large counts are auto-scaled to engineering form
    (×10³ / ×10⁶ / ×10⁹) and the multiplier is appended to
    ``top_xlabel``. Otherwise the top axis keeps its empty-tick frame look.
    """
    use_top_labels = n_samples is not None and pd.Series(n_samples).notna().any()
    fig, ax = plt.subplots(figsize=FIGSIZE_WITH_TOP if use_top_labels else FIGSIZE)

    x = pd.to_numeric(grouped["fraction_percent"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(grouped[f"{metric}_mean"], errors="coerce").to_numpy(dtype=float)
    yerr = pd.to_numeric(grouped[f"{metric}_std"], errors="coerce").to_numpy(dtype=float)
    yerr = np.nan_to_num(yerr, nan=0.0, posinf=0.0, neginf=0.0)

    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",
        color=color,
        capsize=4,
        elinewidth=1,
        markersize=5,
        markeredgewidth=0.8,
        label="Mean +/- std",
    )

    ax.set_xlabel("Amount of data (%)", fontsize=LABELSIZE)
    ax.set_ylabel(ylabel, fontsize=LABELSIZE)

    xticks = [0, 20, 40, 60, 80, 100]
    ax.set_xticks(xticks)
    ax.tick_params(labelsize=LABELSIZE - 1, direction="in", top=False, right=True)
    ax.legend(fontsize=LEGENDSIZE, frameon=False, loc="best")

    if y_log:
        ax.set_yscale("log")

    if y_limits is not None:
        ax.set_ylim(*y_limits)
    elif not y_log:
        ymin = float(np.nanmin(y - yerr))
        ymax = float(np.nanmax(y + yerr))
        margin = 0.05 * (ymax - ymin) if ymax > ymin else 0.1 * max(1.0, abs(ymax))
        ax.set_ylim(ymin - margin, ymax + margin)

    ax_top = ax.secondary_xaxis("top")
    ax_right = ax.secondary_yaxis("right")

    n_arr = (
        pd.to_numeric(pd.Series(n_samples), errors="coerce").to_numpy(dtype=float)
        if n_samples is not None
        else None
    )
    has_n = n_arr is not None and np.isfinite(n_arr).any() and len(n_arr) == len(x)

    if has_n:
        mask = np.isfinite(n_arr) & np.isfinite(x) & (x > 0)
        if mask.any():
            x_m = x[mask]
            n_m = n_arr[mask]
            at_100 = np.isclose(x_m, 100.0)
            if at_100.any():
                n_total = float(n_m[at_100][0])
            else:
                i_max = int(np.argmax(x_m))
                n_total = float(n_m[i_max] / (x_m[i_max] / 100.0))
        else:
            n_total = float("nan")

        if np.isfinite(n_total) and n_total >= 1e10:
            exp = 9
        elif np.isfinite(n_total) and n_total >= 1e7:
            exp = 6
        elif np.isfinite(n_total) and n_total >= 1e4:
            exp = 3
        else:
            exp = 0
        scale = 10.0**exp
        sup = {0: "", 3: "×10³", 6: "×10⁶", 9: "×10⁹"}[exp]
        full_top_label = top_xlabel + (f" ({sup})" if sup else " (n)")

        def _fmt(v: float) -> str:
            if not np.isfinite(v):
                return ""
            if exp == 0:
                return f"{int(round(v))}"
            # Show one decimal only if it carries information.
            if abs(v - round(v)) < 0.05:
                return f"{int(round(v))}"
            return f"{v:.1f}"

        top_xticks = [0, 50, 100]

        def _n_at(t: float) -> float:
            """Sample count at fraction ``t`` (percent)."""
            if t == 0:
                return 0.0
            if mask.any():
                hits = np.isclose(x_m, float(t), atol=0.5)
                if hits.any():
                    return float(n_m[hits][0])
            return n_total * (float(t) / 100.0) if np.isfinite(n_total) else float("nan")

        ax_top.set_xticks(top_xticks)
        top_labels = (
            [_fmt(_n_at(t) / scale) for t in top_xticks]
            if np.isfinite(n_total)
            else [""] * len(top_xticks)
        )
        ax_top.set_xticklabels(top_labels, fontsize=LABELSIZE - 2, rotation=0)
        ax_top.set_xlabel(full_top_label, fontsize=LABELSIZE)
        ax_top.tick_params(direction="in", labelsize=LABELSIZE - 2)
        top_margin, bottom_margin = 0.863, 0.145
    else:
        ax_top.set_xticks(xticks)
        ax_top.set_xticklabels([""] * len(xticks))
        ax_top.tick_params(direction="in", labelsize=0)
        top_margin, bottom_margin = 0.95, 0.16

    ax_right.set_yticks(ax.get_yticks())
    ax_right.set_yticklabels([""] * len(ax.get_yticks()))
    ax_right.tick_params(direction="in", labelsize=0)

    fig.subplots_adjust(left=0.18, right=0.97, top=top_margin, bottom=bottom_margin)
    save_figure_formats(fig, out_base)
    plt.close(fig)
    print(f"[OK] {metric.upper()} plot saved -> {out_base.name}.(png|svg|pdf)")
