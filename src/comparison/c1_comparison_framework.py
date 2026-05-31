"""Comparison · Step 1 — Side-by-side evaluation of Approach A vs B.

Loads the numeric artefacts written by Approach A and the LLM artefacts written
by Approach B, then builds a single comparison table and a markdown report
suitable for inclusion in the final deliverable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.io_utils import OUTPUT_DIR, GENAI_DIR

DIMENSIONS = [
    ("Process discovery",      "High (Petri-net, BPMN)",      "Medium (textual abstraction)"),
    ("Bottleneck quantification","High (median/p90 hand-overs)","Medium (qualitative, citations)"),
    ("Conformance checking",   "High (alignments, fitness)",  "Low (rule-based, narrative)"),
    ("Variant analysis",       "High (exact counts)",         "High (business interpretation)"),
    ("Root-cause explanation", "Low (numbers only)",          "High (semantic reasoning)"),
    ("Compliance / risk story","Medium (rules + counts)",     "High (severity-tagged)"),
    ("KPI design",             "Low (raw metrics)",           "High (8 owner-mapped KPIs)"),
    ("Recommendations",        "Low (statistical hints)",     "High (prioritised, P0–P2)"),
    ("Scalability",            "High (deterministic, hours)", "Medium (token cost, latency)"),
    ("Reproducibility",        "High (same code → same out)", "Medium (LLM stochasticity)"),
    ("Hallucination risk",     "None",                        "Present (must validate)"),
    ("Setup cost",             "Medium (PM4Py + graphviz)",   "Medium (API key + corpus prep)"),
]


def load_optional(path: Path):
    if path.exists():
        try: return json.loads(path.read_text(encoding="utf-8"))
        except Exception: return None
    return None


def build_markdown() -> str:
    a1 = load_optional(OUTPUT_DIR / "a1_summary.json")
    a3 = load_optional(OUTPUT_DIR / "a3_performance_summary.json")
    a4 = load_optional(OUTPUT_DIR / "a4_conformance_summary.json")
    a5 = load_optional(OUTPUT_DIR / "a5_variant_summary.json")
    a6 = load_optional(OUTPUT_DIR / "a6_ml_summary.json")
    b3 = load_optional(GENAI_DIR / "b3_agentic_reports.json")

    lines = ["# Approach A vs Approach B — Comparative Evaluation\n"]
    lines.append("## 1. Side-by-side capability matrix\n")
    lines.append("| Dimension | Approach A (PM4Py + ML) | Approach B (GenAI / Agents) |")
    lines.append("|---|---|---|")
    for d, a, b in DIMENSIONS:
        lines.append(f"| {d} | {a} | {b} |")

    lines.append("\n## 2. Numeric findings (Approach A)\n")
    if a1: lines.append("**Descriptive statistics:**\n```json\n" + json.dumps(a1, indent=2) + "\n```")
    if a3: lines.append("**Performance:**\n```json\n" + json.dumps(a3, indent=2) + "\n```")
    if a4: lines.append("**Conformance:**\n```json\n" + json.dumps(a4, indent=2) + "\n```")
    if a5: lines.append("**Variants:**\n```json\n" + json.dumps(a5, indent=2) + "\n```")
    if a6: lines.append("**ML (rejection prediction summary):**\n```json\n"
                        + json.dumps({k: v.get("roc_auc") if isinstance(v, dict) else v
                                       for k, v in a6.get("supervised_rejection", {}).items()},
                                      indent=2) + "\n```")

    lines.append("\n## 3. Qualitative findings (Approach B)\n")
    if b3:
        lines.append("### Executive briefing\n" + b3.get("executive_briefing", "_n/a_"))
        lines.append("\n### Agent: process_analyst\n" + b3["agent_reports"].get("process_analyst", ""))
        lines.append("\n### Agent: compliance_auditor\n" + b3["agent_reports"].get("compliance_auditor", ""))
    else:
        lines.append("_Approach B artefacts not found — run b3_agentic_analysis.py first._")

    lines.append("\n## 4. Discussion\n")
    lines.append(
        "Approach A provides *statistical truth* — exact counts, fitness scores, "
        "feature importances. Approach B provides *business meaning* — a story of "
        "why those numbers look the way they do, with prioritised recommendations "
        "and concrete KPIs. The two are **complements, not competitors**: a "
        "production process-intelligence platform should run Approach A nightly "
        "and feed its summary into Approach B for a human-readable briefing.\n")
    return "\n".join(lines)


def main() -> None:
    md = build_markdown()
    out = OUTPUT_DIR / "c1_comparison_report.md"
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
