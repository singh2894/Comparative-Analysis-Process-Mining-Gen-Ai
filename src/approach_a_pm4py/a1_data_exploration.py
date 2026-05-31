"""Approach A · Step 1 — Data exploration & descriptive statistics.

Generates: outputs/figures/a1_*.png and outputs/a1_summary.json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.io_utils import load_both, case_table, FIG_DIR, OUTPUT_DIR

sns.set_theme(style="whitegrid", context="paper")


def describe_log(events: pd.DataFrame, cases: pd.DataFrame, log: str) -> dict:
    return {
        "log": log,
        "n_cases":            int(cases.shape[0]),
        "n_events":           int(events.shape[0]),
        "n_unique_activities":int(events["activity"].nunique()),
        "n_unique_resources": int(events["resource"].nunique()) if "resource" in events else None,
        "time_span":          f'{events["timestamp"].min()}  →  {events["timestamp"].max()}',
        "median_trace_len":   float(cases["n_events"].median()),
        "mean_trace_len":     float(cases["n_events"].mean()),
        "median_duration_d":  float(cases["duration_d"].median()),
        "mean_duration_d":    float(cases["duration_d"].mean()),
        "p90_duration_d":     float(cases["duration_d"].quantile(0.9)),
        "rejection_rate":     float(cases["was_rejected"].mean()),
        "payment_rate":       float(cases["was_paid"].mean()),
        "has_permit_rate":    float(cases["has_permit"].mean()),
    }


def plot_activity_frequency(df: pd.DataFrame, fname: str) -> None:
    counts = (df.groupby(["log", "activity"]).size()
                .reset_index(name="count")
                .sort_values("count", ascending=False))
    top = counts.groupby("log").head(15)
    g = sns.catplot(data=top, y="activity", x="count", col="log",
                    kind="bar", sharex=False, sharey=False, height=6, aspect=1.0)
    g.set_titles("{col_name}")
    g.fig.suptitle("Top-15 activity frequencies", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()


def plot_duration_distribution(cases: pd.DataFrame, fname: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, log in enumerate(sorted(cases["log"].unique())):
        sub = cases[cases["log"] == log]["duration_d"].clip(upper=180)
        sns.histplot(sub, bins=60, ax=ax[i], color="steelblue")
        ax[i].set_title(f"{log} — case duration (days, capped 180)")
        ax[i].set_xlabel("days")
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150)
    plt.close()


def plot_events_over_time(df: pd.DataFrame, fname: str) -> None:
    s = (df.assign(month=df["timestamp"].dt.to_period("M"))
           .groupby(["log", "month"]).size()
           .reset_index(name="events"))
    s["month"] = s["month"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 4))
    for log, sub in s.groupby("log"):
        ax.plot(sub["month"], sub["events"], marker="o", label=log)
    ax.set_title("Monthly event volume per log")
    ax.set_ylabel("# events"); ax.set_xlabel("month")
    plt.xticks(rotation=45, ha="right"); ax.legend(); plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150)
    plt.close()


def main() -> None:
    df = load_both()
    cases = case_table(df)

    summary = {}
    for log in sorted(df["log"].unique()):
        e = df[df["log"] == log]
        c = cases[cases["log"] == log]
        summary[log] = describe_log(e, c, log)

    plot_activity_frequency(df,  "a1_activity_frequency.png")
    plot_duration_distribution(cases, "a1_duration_distribution.png")
    plot_events_over_time(df, "a1_events_over_time.png")

    with open(OUTPUT_DIR / "a1_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    cases.drop(columns=["trace"]).to_csv(OUTPUT_DIR / "a1_case_table.csv", index=False)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
