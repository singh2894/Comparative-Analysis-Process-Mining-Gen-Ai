"""Approach A · Step 5 — Variant & rework analysis."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.io_utils import load_both, case_table, FIG_DIR, OUTPUT_DIR
from src.utils import style as _S
_S.apply()

sns.set_theme(style="whitegrid")


def variant_table(cases: pd.DataFrame, log: str, top_k: int = 15) -> pd.DataFrame:
    sub = cases[cases["log"] == log]
    counts = Counter(sub["trace"])
    rows = []
    for trace, n in counts.most_common(top_k):
        sample = sub[sub["trace"] == trace].iloc[0]
        rows.append({
            "rank": len(rows) + 1,
            "n_cases": n,
            "share_pct": round(100 * n / len(sub), 2),
            "length": len(trace),
            "median_duration_d": round(sub[sub["trace"] == trace]["duration_d"].median(), 2),
            "trace": " → ".join(trace),
        })
    return pd.DataFrame(rows)


def plot_variant_bar(cases: pd.DataFrame, log: str, fname: str, top_k: int = 20) -> None:
    sub = cases[cases["log"] == log]
    c = Counter(sub["trace"])
    top = c.most_common(top_k)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top)), [n for _, n in top][::-1], color="steelblue")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"V{i+1} (len {len(t)})" for i, (t, _) in enumerate(top)][::-1])
    ax.set_xlabel("# cases")
    ax.set_title(f"Top-{top_k} variants — {log}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150)
    plt.close()


def main() -> None:
    df = load_both()
    cases = case_table(df)
    summary = {}
    for log in ("domestic", "international"):
        vt = variant_table(cases, log, top_k=15)
        vt.to_csv(OUTPUT_DIR / f"a5_{log}_top_variants.csv", index=False)
        plot_variant_bar(cases, log, f"a5_{log}_variants.png")
        sub = cases[cases["log"] == log]
        summary[log] = {
            "n_cases":      int(sub.shape[0]),
            "n_variants":   int(sub["trace"].nunique()),
            "happy_path_share_pct": float(vt.iloc[0]["share_pct"]) if len(vt) else None,
            "share_top5_pct": float(vt.head(5)["share_pct"].sum()) if len(vt) else None,
            "avg_rework":   float(sub["rework_count"].mean()),
        }
    with open(OUTPUT_DIR / "a5_variant_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
