"""Nature-style figure contract for report and visualization.

The selected backend is Python (saved preference).  This module is the single
place for figure size, typography, palette, panel labels and SVG/PNG export so
analysis figures and report-level figures stay visually consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

# Low-saturation palette from the Nature figure contract; green/red reserved
# for directional cues rather than unrelated categories.
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "green": "#8BCF8B",
    "red": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
}

# Figure width presets (inches).  7.2 in is a compact double-column-ish report
# width; 10 in is used for multi-panel summaries.
FIG_WIDE = (10.0, 4.2)
FIG_COMPOSITE = (10.0, 7.2)
FIG_SMALL = (7.2, 4.0)
DPI = 300


def apply_style(font_size: float = 10.0, axes_linewidth: float = 1.0) -> None:
    """Apply a consistent publication style.

    Latin text uses Arial when available; a CJK font is kept in the fallback
    chain because reports contain Chinese labels.  Text remains editable in SVG.
    """
    font_size = max(font_size, 10)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial",
        "DejaVu Sans",
    ]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.size"] = font_size
    plt.rcParams["axes.titlesize"] = font_size + 1
    plt.rcParams["axes.labelsize"] = font_size
    plt.rcParams["xtick.labelsize"] = font_size - 1
    plt.rcParams["ytick.labelsize"] = font_size - 1
    plt.rcParams["legend.fontsize"] = font_size - 1
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = axes_linewidth
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["savefig.dpi"] = DPI


def panel_label(ax, label: str, x: float = 0.0, y: float = 1.0, color: str = "black") -> None:
    offset = ScaledTranslation(-4 / 72, 3 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        color=color,
        ha="left",
        va="bottom",
    )


def save_figure(
    fig,
    base_path: str | Path,
    formats: Iterable[str] = ("png", "svg"),
    dpi: int = DPI,
    pad: float = 0.4,
) -> dict[str, str]:
    """Save PNG + editable SVG with tight layout; return paths by format."""
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    from matplotlib.text import Text
    if dpi < 300:
        raise ValueError("Report raster resolution must be at least 300 dpi")
    for label in fig.findobj(Text):
        if label.get_fontsize() < 8:
            label.set_fontsize(8)
    fig.tight_layout(pad=max(pad, .9))
    paths: dict[str, str] = {}
    try:
        for fmt in formats:
            path = Path(f"{base}.{fmt}")
            kwargs = {"dpi": dpi, "bbox_inches": "tight", "pad_inches": .12}
            if fmt.lower() == "svg":
                # Keep clip paths and marker IDs stable across Python processes.
                with matplotlib.rc_context({"svg.hashsalt": "biosig"}):
                    fig.savefig(path, metadata={"Date": None}, **kwargs)
            else:
                fig.savefig(path, **kwargs)
            paths[fmt] = str(path)
    finally:
        plt.close(fig)
    return paths