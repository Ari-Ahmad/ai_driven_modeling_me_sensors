"""Shared matplotlib styling and figure-export helpers."""

from __future__ import annotations

from pathlib import Path

ILLUSTRATOR_RC_PARAMS = {
    "text.usetex": False,
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "figure.dpi": 300,
}


def apply_illustrator_style() -> None:
    import matplotlib

    matplotlib.rcParams.update(ILLUSTRATOR_RC_PARAMS)


def save_figure_formats(fig, path_base: Path, dpi: int = 600) -> None:
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_base) + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(str(path_base) + ".svg", bbox_inches="tight")
    fig.savefig(str(path_base) + ".pdf", bbox_inches="tight")
