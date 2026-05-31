"""Approach B · Step 3 — Multi-agent analysis pipeline.

Four specialised agents each consume the same numeric KPI context (built by b1)
plus a small set of representative variants, and each produces a focused
report. A final 'Synthesiser' agent merges their outputs into one cohesive
executive briefing.

Agents
  1. ProcessAnalyst       — bottlenecks, delays, inefficiencies
  2. ComplianceAuditor    — skipped approvals, missing permits, illegal paths
  3. KPIConsultant        — KPI set for ongoing monitoring
  4. ExecutiveAdvisor     — concrete improvement & automation recommendations
  5. Synthesiser          — merges 1–4 into the final briefing

Each agent's prompt is auditable; outputs are stored under outputs/genai/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.approach_b_genai.llm_client import LLMClient
from src.utils.io_utils import GENAI_DIR, FIG_DIR
from src.utils.text_render import render_text_card


AGENTS = {
    "process_analyst": (
        "You are the *Process Analyst* agent in a multi-agent process-mining "
        "system. Identify bottlenecks, hand-over delays and inefficiencies. "
        "Cite specific activities and KPI numbers. Output: 5 bullet findings "
        "+ 3 hypotheses for root causes. "
        "After your prose, append a JSON block of the form: "
        '{"findings":[{"name":"...","kpi":"..."}], '
        '"hypotheses":[{"root_cause":"...","affected_activity":"..."}]}'),
    "compliance_auditor": (
        "You are the *Compliance Auditor* agent. Focus exclusively on "
        "deviations from the expected control flow: missing permits, skipped "
        "approvals, illegal short-cuts, multiple rejections. Output: a numbered "
        "risk list with severity (low/medium/high) and supporting evidence. "
        "After your prose, append a JSON block of the form: "
        '{"risks":[{"name":"...","severity":"low|medium|high",'
        '"frequency_pct":0.0,"evidence":"..."}]}'),
    "kpi_consultant": (
        "You are the *KPI Consultant* agent. Propose 8 operational KPIs the "
        "university's finance office should monitor weekly. For each: name, "
        "formula, target value, owner. "
        "After your prose, append a JSON block of the form: "
        '{"kpis":[{"name":"...","formula":"...","target":"...","owner":"..."}]}'),
    "executive_advisor": (
        "You are the *Executive Advisor* agent. Translate the findings into "
        "concrete process improvements. Output: 5 prioritised recommendations "
        "(P0–P2), each with expected impact and implementation effort (S/M/L). "
        "After your prose, append a JSON block of the form: "
        '{"recommendations":[{"name":"...","priority":"P0|P1|P2",'
        '"impact":1-5,"effort":"S|M|L"}]}'),
}

SYNTH_SYS = (
    "You are the *Synthesiser* agent. Merge the four agent reports into one "
    "1-page executive briefing with sections: Key Findings, Compliance Risks, "
    "Monitoring KPIs, Recommendations, Open Questions. Be terse and decisive.")


def build_context() -> str:
    ctx = (GENAI_DIR / "dataset_context.md").read_text(encoding="utf-8")
    digest = json.loads((GENAI_DIR / "variant_digest.json").read_text(encoding="utf-8"))
    snippet_lines = ["\n## Representative variants (top-5 per log)\n"]
    for log, info in digest.items():
        snippet_lines.append(f"### {log}")
        for v in info["top_variants"][:5]:
            snippet_lines.append(
                f"- V{v['rank']}: {v['n_cases']} cases ({v['share_pct']}%), "
                f"median {v['median_duration_d']}d, rej {v['rejected_rate']*100:.1f}%"
                f" — {' → '.join(v['trace'])}"
            )
    return ctx + "\n".join(snippet_lines)


def run_agent(name: str, system: str, context: str) -> str:
    client = LLMClient(system=system)
    prompt = (
        "Use the following dataset context to answer.\n\n"
        f"{context}\n\n"
        "Respond as instructed. Quote numbers from the context where relevant."
    )
    print(f"--- agent: {name} (provider={client.provider}) ---")
    return client.chat(prompt, max_tokens=1200, temperature=0.2)


def main() -> None:
    ctx_path = GENAI_DIR / "dataset_context.md"
    if not ctx_path.exists():
        raise SystemExit("Run b1_trace_preprocessing.py first.")
    context = build_context()

    reports = {}
    for name, sys_prompt in AGENTS.items():
        reports[name] = run_agent(name, sys_prompt, context)

    # Synthesiser
    synth_prompt = "Combine the following four agent reports:\n\n" + "\n\n".join(
        f"=== {n.upper()} ===\n{r}" for n, r in reports.items()
    )
    synthesiser = LLMClient(system=SYNTH_SYS)
    briefing = synthesiser.chat(synth_prompt, max_tokens=1500, temperature=0.2)

    out = {"agent_reports": reports, "executive_briefing": briefing}
    with (GENAI_DIR / "b3_agentic_reports.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    (GENAI_DIR / "b3_executive_briefing.md").write_text(
        "# Executive briefing (GenAI / multi-agent)\n\n" + briefing, encoding="utf-8")

    # Render PNGs — one card per agent + one poster for the executive briefing
    agent_colors = {
        "process_analyst":    "#1565C0",
        "compliance_auditor": "#C62828",
        "kpi_consultant":     "#2E7D32",
        "executive_advisor":  "#6A1B9A",
    }
    for name, text in reports.items():
        render_text_card(
            title=f"B3 Agent — {name.replace('_', ' ').title()}",
            subtitle="Multi-agent process-mining report",
            body=text,
            out_png=FIG_DIR / f"b3_agent_{name}.png",
            accent=agent_colors.get(name, "#1565C0"),
        )
    render_text_card(
        title="B3 — Executive Briefing (Synthesiser)",
        subtitle="Merged output of all four agents",
        body=briefing,
        out_png=FIG_DIR / "b3_executive_briefing.png",
        accent="#102A43",
    )
    print(f"\nDone. See b3_agentic_reports.json, b3_executive_briefing.md, "
          f"and PNGs under {FIG_DIR}")


if __name__ == "__main__":
    main()
