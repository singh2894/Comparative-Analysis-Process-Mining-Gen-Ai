"""Render text-based artefacts (LLM reports, Q&A, summaries) as PNG images.

The BPMN Project requirement is that every output be screenshot-ready, so
plain JSON / markdown deliverables from Approach B are converted here into
styled image "cards" via matplotlib — using the shared design system in
src.utils.style for a consistent, human-designed look.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.utils import style as S

S.apply()


def _wrap(text: str, width: int = 95) -> str:
    out = []
    for raw in (text or "").splitlines():
        if not raw.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(raw, width=width) or [""])
    return "\n".join(out)


def render_text_card(
    title: str,
    body: str,
    out_png: Path,
    subtitle: str = "",
    accent: str = None,
    width_in: float = 11.0,
    max_chars_per_line: int = 96,
) -> Path:
    """Render a single titled text block to a PNG card."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    accent = accent or S.ACCENT

    wrapped = _wrap(body or "(empty)", width=max_chars_per_line)
    n_lines = max(8, wrapped.count("\n") + 1)
    height_in = max(5.0, min(38.0, 1.6 + n_lines * 0.22))

    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # outer card
    ax.add_patch(FancyBboxPatch((0.012, 0.012), 0.976, 0.976,
                                boxstyle="round,pad=0.005",
                                linewidth=1.0, edgecolor=S.RULE,
                                facecolor="white", zorder=1))
    # top accent strip
    ax.add_patch(FancyBboxPatch((0.012, 0.945), 0.976, 0.043,
                                boxstyle="round,pad=0.005",
                                linewidth=0, facecolor=accent, zorder=2))
    ax.text(0.04, 0.965, title, fontsize=15, fontweight="bold",
            color="white", ha="left", va="center", zorder=3, family="serif")

    body_top = 0.91
    if subtitle:
        ax.text(0.04, 0.918, subtitle, fontsize=10, color=S.INK_SOFT,
                ha="left", va="top", style="italic", zorder=3)
        body_top = 0.885
    # divider rule
    ax.add_artist(plt.Line2D([0.04, 0.96], [body_top + 0.002, body_top + 0.002],
                             color=S.RULE, linewidth=0.7))
    ax.text(0.04, body_top - 0.01, wrapped, fontsize=10, color=S.INK,
            ha="left", va="top", family="serif", linespacing=1.45, zorder=3)

    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_card_grid(
    cards: list[dict],
    out_png: Path,
    title: str = "",
    ncols: int = 2,
    accent: str = None,
    max_chars_per_line: int = 62,
) -> Path:
    """Render a grid of mini-cards (each with title + body) as one PNG."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    accent = accent or S.ACCENT
    n = len(cards)
    if n == 0:
        return render_text_card(title or "Empty", "(no items)", out_png)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols

    cell_h = 4.6
    fig_w = 6.8 * ncols
    fig_h = 1.0 + nrows * cell_h
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    fig.subplots_adjust(top=0.93 if title else 0.97, bottom=0.02,
                        left=0.02, right=0.98, wspace=0.10, hspace=0.14)
    axes = [axes] if (nrows * ncols == 1) else list(
        axes.flatten() if hasattr(axes, "flatten") else axes)

    if title:
        fig.text(0.04, 0.965, title, fontsize=15, fontweight="bold",
                 color=S.INK, family="serif")
        fig.add_artist(plt.Line2D([0.04, 0.16], [0.948, 0.948],
                                  transform=fig.transFigure,
                                  color=accent, linewidth=2.5))

    for i, ax in enumerate(axes):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        if i >= n:
            continue
        c = cards[i]
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                    boxstyle="round,pad=0.012",
                                    linewidth=1.0, edgecolor=S.RULE,
                                    facecolor="white"))
        ax.add_patch(FancyBboxPatch((0.02, 0.88), 0.96, 0.10,
                                    boxstyle="round,pad=0.012",
                                    linewidth=0, facecolor=accent))
        ax.text(0.04, 0.93, c.get("title", ""),
                fontsize=11, fontweight="bold", color="white",
                ha="left", va="center")
        if c.get("subtitle"):
            ax.text(0.04, 0.84, c["subtitle"],
                    fontsize=8.5, color=S.INK_SOFT, style="italic",
                    ha="left", va="top")
        body_top = 0.80 if c.get("subtitle") else 0.84
        wrapped = _wrap(c.get("body", ""), width=max_chars_per_line)
        ax.text(0.04, body_top, wrapped, fontsize=9, color=S.INK,
                ha="left", va="top", family="serif", linespacing=1.4)

    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_bar_chart(counts: dict, out_png: Path, title: str = "",
                     xlabel: str = "", ylabel: str = "count",
                     color: str = None) -> Path:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    color = color or S.ACCENT
    if not counts:
        return render_text_card(title or "Counts", "(no data)", out_png)
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(10, max(3.2, 0.5 * len(labels) + 1.2)))
    fig.subplots_adjust(left=0.30, right=0.95, top=0.82, bottom=0.12)
    bars = ax.barh(labels[::-1], values[::-1], color=color, edgecolor=S.INK,
                   linewidth=0.6, height=0.65)
    for b, v in zip(bars, values[::-1]):
        ax.text(b.get_width() + max(values) * 0.012,
                b.get_y() + b.get_height() / 2,
                str(v), va="center", fontsize=9.5, color=S.INK)
    ax.set_xlabel(ylabel)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.grid(axis="y", visible=False)
    S.header(ax, title, "")
    S.watermark(fig)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
