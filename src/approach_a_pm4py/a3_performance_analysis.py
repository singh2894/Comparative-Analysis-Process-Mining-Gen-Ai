"""Approach A · Step 3 — Performance / bottleneck analysis.

Computes:
  * per-case throughput times (median, mean, p90, max)
  * average waiting time between every consecutive activity pair
  * average service time per activity
  * top-10 bottleneck transitions
  * monthly cycle-time trend
Writes figures (heatmap + bar charts + monthly trend) and JSON tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import style as _S
_S.apply()
from src.utils.io_utils import load_both, case_table, FIG_DIR, OUTPUT_DIR

sns.set_theme(style="white", context="paper")


def waiting_times(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["case_id", "timestamp"]).copy()
    df["next_activity"]  = df.groupby("case_id")["activity"].shift(-1)
    df["next_timestamp"] = df.groupby("case_id")["timestamp"].shift(-1)
    df["wait_h"] = (df["next_timestamp"] - df["timestamp"]).dt.total_seconds() / 3600.0
    return df.dropna(subset=["next_activity"])


def top_bottlenecks(wt: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    g = (wt.groupby(["log", "activity", "next_activity"])["wait_h"]
           .agg(["count", "mean", "median"])
           .reset_index()
           .rename(columns={"count": "n", "mean": "mean_wait_h", "median": "median_wait_h"}))
    g = g[g["n"] >= 20]                                   # ignore noise
    return (g.sort_values(["log", "mean_wait_h"], ascending=[True, False])
              .groupby("log").head(k))


def plot_handover_heatmap(wt: pd.DataFrame, log: str, fname: str) -> None:
    sub = wt[wt["log"] == log]
    piv = (sub.groupby(["activity", "next_activity"])["wait_h"].median()
              .unstack().fillna(0))
    top_acts = sub["activity"].value_counts().head(18).index.tolist()
    rows = [a for a in top_acts if a in piv.index]
    cols = [a for a in top_acts if a in piv.columns]
    piv = piv.reindex(index=rows, columns=cols, fill_value=0)
    if piv.empty:
        return
    fig = plt.figure(figsize=(15, 12))
    fig.patch.set_facecolor(_S.PAPER)
    ax = fig.add_axes([0.30, 0.30, 0.62, 0.50])
    sns.heatmap(piv, cmap=_S.HEATMAP_CMAP, ax=ax, linewidths=0.6,
                linecolor="white",
                cbar_kws={"label": "Median wait time  (hours)", "shrink": 0.7,
                          "pad": 0.02})
    ax.set_xlabel("Next activity", fontsize=11, fontweight="bold",
                  color=_S.INK, labelpad=12)
    ax.set_ylabel("From activity", fontsize=11, fontweight="bold",
                  color=_S.INK, labelpad=12)
    ax.tick_params(axis="x", labelsize=9, rotation=55, colors=_S.INK)
    ax.tick_params(axis="y", labelsize=9, rotation=0, colors=_S.INK)
    for lbl in ax.get_xticklabels(): lbl.set_ha("right")
    _S.header(ax, f"Hand-over Waiting Times  ·  {log.capitalize()}",
              subtitle="Median delay (hours) between every consecutive activity pair  ·  brightest cells are the worst bottlenecks",
              kicker="Approach A · Performance")
    _S.watermark(fig)
    plt.savefig(FIG_DIR / fname); plt.close()


def plot_monthly_throughput(cases: pd.DataFrame, fname: str) -> None:
    c = cases.copy()
    c["month"] = c["start"].dt.to_period("M").astype(str)
    g = c.groupby(["log", "month"])["duration_d"].median().reset_index()
    fig = plt.figure(figsize=(14, 7))
    fig.patch.set_facecolor(_S.PAPER)
    ax = fig.add_axes([0.08, 0.20, 0.88, 0.55])
    colors = {"domestic": "#2E5BFF", "international": "#FF6B35"}
    for log, sub in g.groupby("log"):
        c_ = colors.get(log, _S.PALETTE[0])
        ax.fill_between(range(len(sub)), sub["duration_d"], alpha=0.12, color=c_)
        ax.plot(range(len(sub)), sub["duration_d"], marker="o", linewidth=2.6,
                markersize=7, markerfacecolor=c_, markeredgecolor="white",
                markeredgewidth=1.5, label=log.capitalize(), color=c_)
    months = sorted(g["month"].unique())
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, rotation=55, ha="right", fontsize=10)
    ax.set_ylabel("Median throughput  (days)", fontsize=11, fontweight="bold",
                  color=_S.INK, labelpad=12)
    ax.grid(axis="y", linestyle="-", color=_S.RULE, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color("#C8D0DA")
    ax.spines["bottom"].set_linewidth(1.2)
    ax.legend(loc="upper right", frameon=False, fontsize=11,
              title="Declaration type", title_fontsize=11)
    _S.header(ax, "Median Case Throughput by Month",
              subtitle="Throughput is sensitive to the academic calendar — summer recess deterioration is clearly visible",
              kicker="Approach A · Performance")
    _S.watermark(fig)
    plt.savefig(FIG_DIR / fname); plt.close()


def main() -> None:
    df = load_both()
    cases = case_table(df)
    wt = waiting_times(df)

    perf = {}
    for log in sorted(df["log"].unique()):
        c = cases[cases["log"] == log]["duration_d"]
        perf[log] = {
            "throughput_days": {
                "median": float(c.median()),
                "mean":   float(c.mean()),
                "p90":    float(c.quantile(0.9)),
                "max":    float(c.max()),
            },
            "n_cases": int(c.shape[0]),
        }

    bottlenecks = top_bottlenecks(wt, k=10)
    bottlenecks.to_csv(OUTPUT_DIR / "a3_top_bottlenecks.csv", index=False)

    for log in ("domestic", "international"):
        plot_handover_heatmap(wt, log, f"a3_{log}_handover_heatmap.png")
    plot_monthly_throughput(cases, "a3_monthly_throughput.png")

    # service time = wait between consecutive events of same activity? Activities
    # in this log are instantaneous (no start/complete pairs), so we report the
    # waiting time *out of* each activity as a proxy.
    svc = (wt.groupby(["log", "activity"])["wait_h"]
              .agg(["count", "mean", "median"]).reset_index()
              .rename(columns={"count": "n", "mean": "mean_out_h", "median": "median_out_h"}))
    svc.to_csv(OUTPUT_DIR / "a3_activity_outflow_times.csv", index=False)

    with open(OUTPUT_DIR / "a3_performance_summary.json", "w", encoding="utf-8") as fh:
        json.dump(perf, fh, indent=2)
    print(json.dumps(perf, indent=2))
    print("\nTop bottlenecks:\n", bottlenecks.to_string(index=False))


if __name__ == "__main__":
    main()
