"""Common plotting style helpers for paper-ready figures."""
from __future__ import annotations

import matplotlib as mpl


_STYLE_APPLIED = False


def set_paper_style() -> None:
    """Apply a lightweight, publication-friendly Matplotlib style."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    params = {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.3,
        "axes.grid": True,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    mpl.rcParams.update(params)
    _STYLE_APPLIED = True
