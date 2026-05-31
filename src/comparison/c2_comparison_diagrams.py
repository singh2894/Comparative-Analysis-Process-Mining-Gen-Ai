"""Comparison - Step 2: Premium capability radar chart."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from src.comparison.c1_comparison_framework import DIMENSIONS
from src.utils.io_utils import FIG_DIR
from src.utils import style as S

S.apply()

_SCORES = {"none": 0, "no": 0, "low": 1, "medium": 2, "med": 2,
           "high": 3, "present": 1}


def _score(text, dimension):
    t = text.lower()
    for key, val in _SCORES.items():
        if t.startswith(key):
            if dimension == "Hallucination risk" and key == "present": return 1
            if dimension == "Hallucination risk" and key == "none": return 3
            return val
    return 1


def render_radar() -> Path:
    labels = [d[0] for d in DIMENSIONS]
    a = np.array([_score(d[1], d[0]) for d in DIMENSIONS], dtype=float)
    b = np.array([_score(d[2], d[0]) for d in DIMENSIONS], dtype=float)

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    a_loop = a.tolist() + [a[0]]
    b_loop = b.tolist() + [b[0]]
    ang_loop = angles + [angles[0]]

    fig = plt.figure(figsize=(13, 13))
    fig.patch.set_facecolor(S.PAPER)
    ax = fig.add_axes([0.10, 0.06, 0.80, 0.74], projection="polar")
    ax.set_facecolor(S.PAPER)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=12, fontweight="medium", color=S.INK)
    ax.set_ylim(0, 3)
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["LOW", "MEDIUM", "HIGH"], fontsize=9,
                       color=S.INK_SOFT, fontweight="bold")
    ax.grid(color=S.RULE, linestyle="-", linewidth=1.0)
    ax.spines["polar"].set_color(S.RULE)
    ax.spines["polar"].set_linewidth(1.0)

    a_color, b_color = "#2E5BFF", "#FF6B35"
    ax.fill(ang_loop, a_loop, color=a_color, alpha=0.22, zorder=2)
    ax.plot(ang_loop, a_loop, color=a_color, linewidth=3.0, zorder=4,
            marker="o", markersize=9, markerfacecolor=a_color,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.fill(ang_loop, b_loop, color=b_color, alpha=0.22, zorder=3)
    ax.plot(ang_loop, b_loop, color=b_color, linewidth=3.0, zorder=5,
            marker="o", markersize=9, markerfacecolor=b_color,
            markeredgecolor="white", markeredgewidth=1.5)

    fig.text(0.06, 0.965, "COMPARATIVE EVALUATION",
             fontsize=11, fontweight="bold", color=S.ACCENT)
    fig.add_artist(plt.Line2D([0.06, 0.13], [0.945, 0.945],
                              transform=fig.transFigure,
                              color=S.ACCENT, linewidth=4.0))
    fig.text(0.06, 0.92, "Capability Radar  -  Python vs GenAI",
             fontsize=24, fontweight="bold", color=S.INK)
    fig.text(0.06, 0.875,
             "The two approaches occupy complementary regions of the capability space.",
             fontsize=12, color=S.INK_SOFT)

    fig.text(0.30, 0.835, "  Approach A - PM4Py + ML  ",
             fontsize=11, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.45",
                       facecolor=a_color, edgecolor="none"))
    fig.text(0.55, 0.835, "  Approach B - GenAI / Agents  ",
             fontsize=11, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.45",
                       facecolor=b_color, edgecolor="none"))

    S.watermark(fig)
    out = FIG_DIR / "c2_capability_radar.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    print(f"wrote {render_radar()}")


if __name__ == "__main__":
    main()
