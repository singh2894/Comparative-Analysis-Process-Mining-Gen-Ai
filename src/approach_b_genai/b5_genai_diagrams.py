"""Approach B - Step 5: Premium diagram renderings of GenAI findings.

Three flagship figures:
  * b5_risk_matrix.png            - compliance risks (severity x frequency bubbles)
  * b5_kpi_dashboard.png          - 8 KPI tiles with coloured accent bars
  * b5_recommendation_roadmap.png - P0/P1/P2 impact-vs-effort scatter
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.utils.io_utils import GENAI_DIR, FIG_DIR
from src.utils import style as S

S.apply()

# Fallback data (used when no real LLM output is available)
FALLBACK_RISKS = [
    ("Payment handled without permit approval",   3, 15.3),
    ("Multiple rejection-resubmission loops",     2, 25.3),
    ("Skipped supervisor approval",               3, 3.5),
    ("Self-approval / single-person hand-off",    2, 3.4),
    ("Permit approved AFTER travel start",        3, 2.1),
    ("Excessive idle time before submission",     1, 18.5),
    ("Declaration final-approved twice",          1, 0.9),
]
FALLBACK_KPIS = [
    ("Cycle Time",          "<= 5 d",  "median days (approved - submitted)", "Finance Ops",    "#2E5BFF"),
    ("Rejection Rate",      "< 8 %",   "rejected / total cases",             "Finance Ops",    "#E63946"),
    ("Permit Compliance",   ">= 95 %", "cases w/ permit -> submission",      "Compliance",     "#00C49A"),
    ("Rework Rate",         "< 10 %",  "cases with >= 1 resubmission",       "Finance Ops",    "#FF6B35"),
    ("Supervisor SLA",      "<= 2 d",  "median days at supervisor inbox",    "Dept. Head",     "#8338EC"),
    ("Single-Person Ratio", "< 2 %",   "% hand-offs same user A -> B",       "Compliance",     "#06AED5"),
    ("Payment Compliance",  "100 %",   "payments preceded by approval",      "Compliance",     "#FFB400"),
    ("Events / Case",       "<= 11",   "mean(events per case)",              "Process Owner",  "#EF476F"),
]
FALLBACK_RECS = [
    ("Block submission without permit",   "P0", 5, "S"),
    ("SLA timers on supervisor inboxes",  "P0", 4, "M"),
    ("Auto-route low-amount claims",      "P1", 3, "M"),
    ("Dual approval for intl > EUR 5k",   "P1", 4, "M"),
    ("Rejection-reason picklist",         "P2", 2, "S"),
]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")


def _extract_json(text):
    if not text: return None
    m = _JSON_BLOCK.search(text)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None


def _load_agent_reports():
    p = GENAI_DIR / "b3_agentic_reports.json"
    if not p.exists(): return {}
    try: return json.loads(p.read_text(encoding="utf-8")).get("agent_reports", {})
    except Exception: return {}


def _is_fallback(reports):
    if any("[MOCK" in (t or "") for t in reports.values()): return True
    return not any(_extract_json(t) for t in reports.values())


def _risks_from(reports):
    j = _extract_json(reports.get("compliance_auditor", ""))
    out = []
    if isinstance(j, dict):
        for r in j.get("risks", []) or []:
            try:
                sev = {"low":1,"medium":2,"high":3}.get(str(r.get("severity","")).lower(), 1)
                out.append((r["name"], sev, float(r.get("frequency_pct", 5.0))))
            except Exception: continue
    return out or FALLBACK_RISKS


def _kpis_from(reports):
    j = _extract_json(reports.get("kpi_consultant", ""))
    out = []
    if isinstance(j, dict):
        for i, k in enumerate((j.get("kpis", []) or [])[:8]):
            try:
                c = S.PALETTE[i % len(S.PALETTE)]
                out.append((k["name"][:22], k.get("target",""), k.get("formula",""),
                            k.get("owner",""), c))
            except Exception: continue
    return out or FALLBACK_KPIS


def _recs_from(reports):
    j = _extract_json(reports.get("executive_advisor", ""))
    out = []
    if isinstance(j, dict):
        for r in j.get("recommendations", []) or []:
            try:
                eff = {"s":"S","m":"M","l":"L"}.get(str(r.get("effort","M"))[0].lower(), "M")
                out.append((r["name"], r.get("priority","P1"), int(r.get("impact",3)), eff))
            except Exception: continue
    return out or FALLBACK_RECS


# Renderers ---------------------------------------------------------------
def render_risk_matrix(risks, is_fallback):
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor(S.PAPER)
    ax = fig.add_axes([0.10, 0.10, 0.85, 0.70])

    ax.axhspan(0.5, 1.5, facecolor=S.SEVERITY_SOFT["low"],    zorder=0)
    ax.axhspan(1.5, 2.5, facecolor=S.SEVERITY_SOFT["medium"], zorder=0)
    ax.axhspan(2.5, 3.5, facecolor=S.SEVERITY_SOFT["high"],   zorder=0)

    sev_labels = {1: ("LOW", S.SEVERITY["low"]),
                  2: ("MEDIUM", S.SEVERITY["medium"]),
                  3: ("HIGH", S.SEVERITY["high"])}
    for s, (lbl, col) in sev_labels.items():
        ax.text(-0.04, s, lbl, transform=ax.get_yaxis_transform(),
                fontsize=14, fontweight="bold", color=col,
                ha="right", va="center")

    sev = np.array([r[1] for r in risks])
    freq = np.array([r[2] for r in risks])
    sizes = freq * 220 + 400
    colors = [S.SEVERITY["low"] if s == 1 else S.SEVERITY["medium"]
              if s == 2 else S.SEVERITY["high"] for s in sev]

    ax.scatter(freq, sev, s=sizes * 1.5, c=colors, alpha=0.18,
               edgecolors="none", zorder=2)
    ax.scatter(freq, sev, s=sizes, c=colors, alpha=0.92,
               edgecolors="white", linewidths=2.5, zorder=3)

    by_row = {}
    for name, s, f in risks:
        idx = by_row.get(s, 0)
        dy = 28 if idx % 2 == 0 else -36
        by_row[s] = idx + 1
        ax.annotate(name, (f, s), xytext=(0, dy), textcoords="offset points",
                    fontsize=10.5, color=S.INK, fontweight="medium",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.45",
                              fc="white", ec="#CCD3DE", lw=0.8, alpha=0.95))

    ax.set_yticks([])
    ax.set_xlabel("Estimated frequency  ( % of cases )",
                  fontsize=12, fontweight="bold", color=S.INK, labelpad=14)
    ax.set_ylim(0.5, 3.5)
    ax.set_xlim(-2, max(freq) * 1.25 + 3)
    ax.grid(False)
    ax.spines["bottom"].set_color("#C8D0DA")
    ax.spines["bottom"].set_linewidth(1.4)

    sub = "Bubble size encodes frequency.  Position encodes severity x frequency."
    if is_fallback:
        sub += "   -   Illustrative data."
    S.header(ax, "Compliance Risk Matrix",
             subtitle=sub, kicker="Generative-AI - Compliance Auditor")
    S.watermark(fig)

    out = FIG_DIR / "b5_risk_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_kpi_dashboard(kpis, is_fallback):
    n = len(kpis); ncols, nrows = 4, (n + 3) // 4
    fig = plt.figure(figsize=(ncols * 4.2, nrows * 3.6 + 2.2))
    fig.patch.set_facecolor(S.PAPER)

    sub = "Eight operational KPIs proposed by the GenAI KPI Consultant agent"
    if is_fallback: sub += "   -   Illustrative data."
    fig.text(0.04, 0.965, "GENERATIVE-AI  -  KPI CONSULTANT",
             fontsize=11, fontweight="bold", color=S.ACCENT)
    fig.add_artist(plt.Line2D([0.04, 0.10], [0.94, 0.94],
                              transform=fig.transFigure,
                              color=S.ACCENT, linewidth=4.0))
    fig.text(0.04, 0.91, "Operational KPI Dashboard",
             fontsize=24, fontweight="bold", color=S.INK)
    fig.text(0.04, 0.87, sub, fontsize=12, color=S.INK_SOFT)

    grid_top, grid_bottom = 0.83, 0.04
    grid_h = (grid_top - grid_bottom) / nrows
    grid_w = 0.92 / ncols

    for i, (name, target, formula, owner, color) in enumerate(kpis):
        r, c = i // ncols, i % ncols
        x0 = 0.04 + c * grid_w
        y0 = grid_top - (r + 1) * grid_h + 0.015
        w, h = grid_w - 0.015, grid_h - 0.025
        ax = fig.add_axes([x0, y0, w, h])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

        # drop shadow
        ax.add_patch(FancyBboxPatch((0.04, 0.02), 0.94, 0.94,
                                    boxstyle="round,pad=0.018",
                                    linewidth=0, facecolor="#000000",
                                    alpha=0.05, zorder=1))
        # card body
        ax.add_patch(FancyBboxPatch((0.03, 0.03), 0.94, 0.94,
                                    boxstyle="round,pad=0.018",
                                    linewidth=1.2, edgecolor="#E0E5EE",
                                    facecolor="white", zorder=2))
        # colour bar on left edge
        ax.add_patch(FancyBboxPatch((0.03, 0.03), 0.06, 0.94,
                                    boxstyle="round,pad=0.018",
                                    linewidth=0, facecolor=color, zorder=3))
        # KPI title
        ax.text(0.14, 0.85, name.upper(),
                fontsize=10, fontweight="bold", color=S.INK_SOFT,
                ha="left", va="center")
        # big target value
        ax.text(0.14, 0.58, target,
                fontsize=34, fontweight="bold", color=color,
                ha="left", va="center")
        # formula
        ax.text(0.14, 0.30, formula,
                fontsize=9.5, color=S.INK, ha="left", va="center",
                style="italic")
        # owner pill
        ax.text(0.14, 0.13, "  " + owner + "  ",
                fontsize=8.5, color="white", fontweight="bold",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor=color, edgecolor="none"))

    S.watermark(fig)
    out = FIG_DIR / "b5_kpi_dashboard.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def render_recommendation_roadmap(recs, is_fallback):
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor(S.PAPER)
    ax = fig.add_axes([0.10, 0.12, 0.82, 0.66])

    effort_map = {"S": 1, "M": 2, "L": 3}
    prio_color = {"P0": "#E63946", "P1": "#FF8C42", "P2": "#2E5BFF"}

    ax.add_patch(Rectangle((0.5, 3.5), 1.0, 2.0,
                           facecolor="#D7F4EA", alpha=0.7, zorder=0))
    ax.text(1.0, 5.35, "*  QUICK WINS",
            fontsize=11, color="#1E8B6E", fontweight="bold",
            ha="center")

    for y in range(1, 6):
        ax.axhline(y, color=S.RULE, linewidth=1, zorder=0)

    by_cell = {}
    for name, prio, impact, eff in recs:
        x = effort_map.get(eff, 2); y = impact
        c = prio_color.get(prio, S.PALETTE[0])
        ax.scatter(x, y, s=1500, c=c, alpha=0.15, edgecolors="none", zorder=3)
        ax.scatter(x, y, s=600, c=c, alpha=0.95,
                   edgecolors="white", linewidths=3, zorder=4)
        ax.text(x, y, prio, fontsize=11, fontweight="bold", color="white",
                ha="center", va="center", zorder=5,
                path_effects=[pe.withStroke(linewidth=1.5, foreground=c)])

        idx = by_cell.get((x, y), 0)
        dy = 14 if idx % 2 == 0 else -22
        by_cell[(x, y)] = idx + 1
        ax.annotate(name, (x, y),
                    xytext=(20, dy), textcoords="offset points",
                    fontsize=11, color=S.INK, fontweight="medium",
                    bbox=dict(boxstyle="round,pad=0.45",
                              fc="white", ec="#CCD3DE", lw=0.8, alpha=0.95))

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["SMALL", "MEDIUM", "LARGE"], fontweight="bold",
                       fontsize=12, color=S.INK)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Implementation Effort",
                  fontsize=12, fontweight="bold", color=S.INK, labelpad=14)
    ax.set_ylabel("Expected Impact",
                  fontsize=12, fontweight="bold", color=S.INK, labelpad=14)
    ax.set_xlim(0.4, 3.6); ax.set_ylim(0.5, 5.7)
    ax.grid(False)
    ax.spines["bottom"].set_color("#C8D0DA")
    ax.spines["bottom"].set_linewidth(1.4)

    legend_x = 0.78; legend_y = 0.80
    fig.text(legend_x, legend_y, "PRIORITY",
             fontsize=10, fontweight="bold", color=S.INK_SOFT)
    for i, (p, c) in enumerate(prio_color.items()):
        fig.text(legend_x, legend_y - 0.035 * (i + 1), "  " + p + "  ",
                 fontsize=10, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.35",
                           facecolor=c, edgecolor="none"))

    sub = "Recommendations plotted on impact x effort.  Green quadrant = quick wins."
    if is_fallback: sub += "   -   Illustrative data."
    S.header(ax, "Recommendation Roadmap",
             subtitle=sub, kicker="Generative-AI - Executive Advisor")
    S.watermark(fig)

    out = FIG_DIR / "b5_recommendation_roadmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    reports = _load_agent_reports()
    is_fb = _is_fallback(reports)
    if is_fb:
        print("[b5] no structured JSON found in b3 reports - using illustrative fallback data")
        reports = {}
    for p in [
        render_risk_matrix(_risks_from(reports), is_fb),
        render_kpi_dashboard(_kpis_from(reports), is_fb),
        render_recommendation_roadmap(_recs_from(reports), is_fb),
    ]:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
