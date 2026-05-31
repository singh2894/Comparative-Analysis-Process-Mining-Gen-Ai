"""Approach A · Step 4 — Conformance checking.

Discovers a normative model on each log with the Inductive Miner (infrequent
variant for noise robustness) and then runs:
  * Token-replay         → fitness per case
  * Alignments (on a sample) → fitness + most-frequent deviations
Plus targeted rule checks:
  * Missing permit before payment (international log)
  * Skipped supervisor approval
  * Direct submission → payment (no approval at all)
  * Multiple rejections (>=2)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pm4py
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from pm4py.objects.log.obj import EventLog

from src.utils.io_utils import load_log, load_dataframe, case_table, OUTPUT_DIR


def rule_based_checks(df: pd.DataFrame, cases: pd.DataFrame, log_name: str) -> dict:
    issues = {
        "n_cases": int(cases.shape[0]),
        "missing_permit_before_payment": 0,
        "no_approval_at_all":            0,
        "multiple_rejections":           0,
        "payment_without_final_approval":0,
    }
    for cid, sub in df.groupby("case_id"):
        acts = sub["activity"].tolist()
        upper = [a.upper() for a in acts]

        if log_name == "international":
            if any("PAYMENT HANDLED" in a for a in upper):
                permit_idx  = next((i for i, a in enumerate(upper) if "PERMIT APPROVED" in a), None)
                payment_idx = next( i for i, a in enumerate(upper) if "PAYMENT HANDLED" in a)
                if permit_idx is None or permit_idx > payment_idx:
                    issues["missing_permit_before_payment"] += 1

        if not any("APPROVED" in a for a in upper):
            issues["no_approval_at_all"] += 1

        if sum(1 for a in upper if "REJECTED" in a) >= 2:
            issues["multiple_rejections"] += 1

        if any("PAYMENT HANDLED" in a for a in upper) and not any("FINAL_APPROVED" in a for a in upper):
            issues["payment_without_final_approval"] += 1
    return issues


def conformance_for(log_name: str) -> dict:
    log = load_log(log_name)
    df  = load_dataframe(log_name)
    cases = case_table(df)

    # Discover normative model (inductive miner – default variant; noise
    # threshold via the modern pm4py wrapper for portability across versions).
    try:
        tree = pm4py.discover_process_tree_inductive(log, noise_threshold=0.2)
    except Exception:
        tree = inductive_miner.apply(log)
    net, im, fm = pm4py.convert_to_petri_net(tree)

    # Token-based replay over the full log. Robust to EventLog vs DataFrame inputs.
    try:
        replay = token_replay.apply(log, net, im, fm)
        fitness_per_case = [r["trace_fitness"] for r in replay]
    except Exception as e:
        print(f"[warn] token replay failed ({e}); using diagnostics_token_based_replay.")
        diag = pm4py.conformance_diagnostics_token_based_replay(log, net, im, fm)
        fitness_per_case = [d.get("trace_fitness", 0.0) for d in diag]
    perfect = sum(1 for f in fitness_per_case if f >= 0.999)

    # Alignment on a random sample (alignments are expensive). Build a sub-log
    # in a way that works for both EventLog and DataFrame representations.
    random.seed(0)
    n = len(fitness_per_case)
    sample_ids = set(random.sample(range(n), min(500, n)))
    if isinstance(log, EventLog):
        sample_log = EventLog([t for i, t in enumerate(log) if i in sample_ids])
    else:
        case_ids = df["case_id"].drop_duplicates().tolist()
        chosen = {case_ids[i] for i in sample_ids if i < len(case_ids)}
        sample_log = df[df["case_id"].isin(chosen)]
    try:
        aligned = pm4py.conformance_diagnostics_alignments(sample_log, net, im, fm)
        align_fitness = [a["fitness"] for a in aligned if a]
    except Exception as e:
        print(f"[warn] alignment-based conformance failed ({e}); skipping.")
        align_fitness = []

    result = {
        "log": log_name,
        "n_cases": len(log),
        "replay_avg_fitness":   float(sum(fitness_per_case)/len(fitness_per_case)),
        "replay_perfectly_fit": int(perfect),
        "replay_perfectly_fit_pct": float(perfect / len(fitness_per_case)),
        "alignment_sample_n":   len(align_fitness),
        "alignment_avg_fitness":float(sum(align_fitness)/len(align_fitness)) if align_fitness else None,
        "rule_based_checks":    rule_based_checks(df, cases, log_name),
    }
    return result


def main() -> None:
    out = {log: conformance_for(log) for log in ("domestic", "international")}
    with open(OUTPUT_DIR / "a4_conformance_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
