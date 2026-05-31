"""Approach B · Step 1 — Trace preprocessing for LLM consumption.

LLMs cannot ingest a multi-MB XES file in one go. This step:
  * compresses each case into a compact JSON record (~ 1 token / event)
  * generates a natural-language paragraph per case
  * groups cases by variant so a single LLM call can cover hundreds of cases
  * writes statistical context (top variants, KPI table) for use in prompts

Outputs:
  outputs/genai/cases_compact.jsonl       – one JSON per case
  outputs/genai/cases_nl.jsonl            – one NL paragraph per case
  outputs/genai/variant_digest.json       – variant-level summary
  outputs/genai/dataset_context.md        – KPI snapshot for system prompts
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.io_utils import load_both, case_table, GENAI_DIR


def case_to_compact(cid: str, log: str, sub: pd.DataFrame) -> dict:
    events = [{
        "a": row.activity,
        "t": row.timestamp.isoformat() if pd.notna(row.timestamp) else None,
        "r": getattr(row, "resource", None),
    } for row in sub.itertuples()]
    return {"case_id": cid, "log": log, "n_events": len(events), "events": events}


def case_to_nl(cid: str, log: str, sub: pd.DataFrame) -> str:
    sub = sub.sort_values("timestamp")
    start, end = sub["timestamp"].min(), sub["timestamp"].max()
    dur_d = round((end - start).total_seconds() / 86400.0, 1)
    bullets = []
    prev_t = None
    for r in sub.itertuples():
        gap = ""
        if prev_t is not None and pd.notna(r.timestamp):
            d = (r.timestamp - prev_t).total_seconds() / 86400.0
            if d >= 1:   gap = f" (+{d:.1f}d)"
            elif d >= 0: gap = f" (+{d*24:.1f}h)"
        bullets.append(f"{r.activity}{gap}")
        prev_t = r.timestamp
    return (f"Case {cid} ({log}) lasted {dur_d} days across {len(sub)} events: "
            + " → ".join(bullets) + ".")


def build_variant_digest(cases: pd.DataFrame, top_k: int = 30) -> dict:
    digest = {}
    for log in sorted(cases["log"].unique()):
        sub = cases[cases["log"] == log]
        counter = Counter(sub["trace"])
        variants = []
        for rank, (trace, n) in enumerate(counter.most_common(top_k), start=1):
            mask = sub["trace"] == trace
            variants.append({
                "rank":             rank,
                "n_cases":          n,
                "share_pct":        round(100 * n / len(sub), 2),
                "trace":            list(trace),
                "median_duration_d":round(float(sub.loc[mask, "duration_d"].median()), 2),
                "rejected_rate":    round(float(sub.loc[mask, "was_rejected"].mean()), 3),
                "has_permit_rate":  round(float(sub.loc[mask, "has_permit"].mean()),  3),
            })
        digest[log] = {
            "n_cases":      int(len(sub)),
            "n_variants":   int(sub["trace"].nunique()),
            "top_variants": variants,
        }
    return digest


def build_dataset_context(cases: pd.DataFrame, digest: dict) -> str:
    lines = ["# Dataset KPI snapshot (auto-generated)\n"]
    for log in sorted(cases["log"].unique()):
        sub = cases[cases["log"] == log]
        lines += [
            f"## {log}",
            f"- cases: **{len(sub):,}**, variants: **{digest[log]['n_variants']:,}**",
            f"- median throughput: **{sub['duration_d'].median():.1f}d**, "
            f"p90: **{sub['duration_d'].quantile(0.9):.1f}d**",
            f"- rejection rate: **{sub['was_rejected'].mean()*100:.1f}%**",
            f"- payment-handled rate: **{sub['was_paid'].mean()*100:.1f}%**",
            f"- has-permit rate: **{sub['has_permit'].mean()*100:.1f}%**",
            f"- avg rework (resubmissions): **{sub['rework_count'].mean():.2f}**",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    df = load_both()
    cases = case_table(df)

    compact_path = GENAI_DIR / "cases_compact.jsonl"
    nl_path      = GENAI_DIR / "cases_nl.jsonl"
    with compact_path.open("w", encoding="utf-8") as cf, nl_path.open("w", encoding="utf-8") as nf:
        for (cid, log), sub in df.groupby(["case_id", "log"], sort=False):
            cf.write(json.dumps(case_to_compact(cid, log, sub)) + "\n")
            nf.write(json.dumps({"case_id": cid, "log": log,
                                 "text": case_to_nl(cid, log, sub)}) + "\n")

    digest = build_variant_digest(cases, top_k=30)
    with (GENAI_DIR / "variant_digest.json").open("w", encoding="utf-8") as fh:
        json.dump(digest, fh, indent=2)

    with (GENAI_DIR / "dataset_context.md").open("w", encoding="utf-8") as fh:
        fh.write(build_dataset_context(cases, digest))

    print(f"Wrote {compact_path.name}, {nl_path.name}, variant_digest.json, dataset_context.md")
    print(f"   compact JSONL size: {compact_path.stat().st_size/1024:.0f} KB")
    print(f"   NL JSONL size:      {nl_path.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
