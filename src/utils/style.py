"""Premium visual style for all generated images.

A bold, modern design system inspired by infographic and editorial design:
high contrast, generous whitespace, large typography, dramatic colour, and
small decorative touches (accent rules, soft shadows, value labels) so every
figure reads more like a magazine spread than a default matplotlib chart.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

# Bold, saturated palette - strong contrast against white backgrounds
PALETTE = [
    "#2E5BFF",  # vivid blue
    "#FF6B35",  # bright orange
    "#00C49A",  # emerald
    "#E63946",  # crimson
    "#8338EC",  # vivid purple
    "#06AED5",  # turquoise
    "#FFB400",  # gold
    "#EF476F",  # rose
]

# Severity colours with pop
SEVERITY = {
    "low":    "#00C49A",
    "medium": "#FF8C42",
    "high":   "#E63946",
}
SEVERITY_SOFT = {
    "low":    "#E0F7F1",
    "medium": "#FFE9D9",
    "high":   "#FBE2E5",
}

INK       = "#0B1F3A"
INK_SOFT  = "#5A6B85"
PAPER     = "#FFFFFF"
RULE      = "#E7EBF0"
ACCENT    = "#2E5BFF"

# Cinematic sequential colormap (plasma-like)
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "premium_seq",
    ["#0D0887", "#5B02A3", "#9A179B", "#CB4679", "#EB7556", "#FAA533", "#F0F921"],
)
ACCENT_CMAP = LinearSegmentedColormap.from_list(
    "accent_grad",
    ["#5B8DEF", "#2E5BFF", "#1B3FCC"],
)


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Inter", "Arial",
                            "DejaVu Sans", "sans-serif"],
        "font.size": 12,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "axes.titlepad": 18,
        "axes.labelsize": 12,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": 11,
        "legend.frameon": False,
        "legend.title_fontsize": 12,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "savefig.edgecolor": PAPER,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": True,
        "axes.edgecolor": "#C8D0DA",
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": RULE,
        "grid.linestyle": "-",
        "grid.linewidth": 1.0,
        "grid.alpha": 1.0,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "image.cmap": "viridis",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.4,
        "figure.autolayout": False,
        "figure.figsize": (11, 6.5),
    })


def header(ax, title: str, subtitle: str = "", kicker: str = "") -> None:
    """Magazine-style title block: small KICKER, bold title, soft subtitle."""
    ax.set_title("")
    fig = ax.figure
    if kicker:
        fig.text(0.06, 0.965, kicker.upper(), fontsize=10, fontweight="bold",
                 color=ACCENT, ha="left", va="top")
    fig.add_artist(plt.Line2D(
        [0.06, 0.13], [0.945, 0.945],
        transform=fig.transFigure, color=ACCENT, linewidth=4.0,
    ))
    fig.text(0.06, 0.92, title, fontsize=22, fontweight="bold",
             color=INK, ha="left", va="top")
    if subtitle:
        fig.text(0.06, 0.875, subtitle, fontsize=12,
                 color=INK_SOFT, ha="left", va="top")


def watermark(fig, text: str = "BPI Challenge 2020  -  Travel Declarations") -> None:
    fig.text(0.96, 0.015, text, fontsize=9, color=INK_SOFT,
             ha="right", va="bottom", style="italic", alpha=0.55)


def shadow(alpha: float = 0.25, offset: tuple = (1.5, -1.5)) -> list:
    return [pe.withSimplePatchShadow(offset=offset, alpha=alpha,
                                     shadow_rgbFace="black")]
