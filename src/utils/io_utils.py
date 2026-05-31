"""Shared I/O utilities for both approaches.

Loads the two XES logs into pm4py EventLog objects + tidy pandas DataFrames
with a single, consistent schema (case_id, activity, timestamp, resource, ...)
so the downstream scripts in Approach A and Approach B can stay slim.
"""
from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
GENAI_DIR = OUTPUT_DIR / "genai"

for d in (OUTPUT_DIR, FIG_DIR, MODEL_DIR, GENAI_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_FILES = {
    "international": DATA_DIR / "InternationalDeclarations.xes",
    "domestic":      DATA_DIR / "DomesticDeclarations.xes",
}


def _check_files() -> None:
    missing = [str(p) for p in LOG_FILES.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing XES files:\n  " + "\n  ".join(missing) +
            "\nDownload them from https://data.4tu.nl/collections/BPI_Challenge_2020/5065541 "
            "and place into the data/ folder."
        )


@lru_cache(maxsize=2)
def load_log(name: str):
    """Return a pm4py EventLog for 'international' or 'domestic'."""
    import pm4py
    _check_files()
    return pm4py.read_xes(str(LOG_FILES[name]))


@lru_cache(maxsize=2)
def load_dataframe(name: str) -> pd.DataFrame:
    """Return a tidy DataFrame for one of the two logs."""
    import pm4py
    log = load_log(name)
    df = pm4py.convert_to_dataframe(log)
    df = df.rename(columns={
        "case:concept:name": "case_id",
        "concept:name":      "activity",
        "time:timestamp":    "timestamp",
        "org:resource":      "resource",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["log"] = name
    return df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)


def load_both() -> pd.DataFrame:
    """Both logs concatenated, with a 'log' column."""
    return pd.concat([load_dataframe("international"),
                      load_dataframe("domestic")], ignore_index=True)


def case_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per case: trace, duration, outcome, amount, etc."""
    g = df.groupby("case_id", sort=False)
    out = pd.DataFrame({
        "log":            g["log"].first(),
        "n_events":       g.size(),
        "n_unique_acts":  g["activity"].nunique(),
        "start":          g["timestamp"].min(),
        "end":            g["timestamp"].max(),
        "trace":          g["activity"].apply(tuple),
    })
    out["duration_h"]   = (out["end"] - out["start"]).dt.total_seconds() / 3600.0
    out["duration_d"]   = out["duration_h"] / 24.0
    out["was_rejected"] = out["trace"].apply(lambda t: any("REJECTED" in a.upper() for a in t))
    out["was_paid"]     = out["trace"].apply(lambda t: any("PAYMENT HANDLED" in a.upper() for a in t))
    out["has_permit"]   = out["trace"].apply(lambda t: any("PERMIT" in a.upper() for a in t))
    out["rework_count"] = out["trace"].apply(
        lambda t: sum(1 for a in t if "SUBMITTED" in a.upper()) - 1
    ).clip(lower=0)
    # Case-level amount attribute — name varies across BPI 2020 sub-logs
    # (case:Amount, case:RequestedAmount, case:DeclaredAmount, ...).
    amount_col = next((c for c in df.columns
                       if c.lower().startswith("case:") and "amount" in c.lower()), None)
    if amount_col is not None:
        out["amount"] = g.apply(lambda x: pd.to_numeric(x[amount_col], errors="coerce").max())
    else:
        out["amount"] = 0.0
    return out.reset_index()


if __name__ == "__main__":
    df = load_both()
    print(df.head())
    print("Total events:", len(df))
    print("Cases per log:", df.groupby("log")["case_id"].nunique().to_dict())
