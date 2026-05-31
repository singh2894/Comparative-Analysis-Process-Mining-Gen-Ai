"""Approach B · Step 2 — LLM-based trace & variant summarisation.

For a sampled subset of cases the LLM produces:
  * a 1-sentence narrative
  * a tagged set of suspected issues (rework, missing-permit, slow, rejected…)
For each top-30 variant it produces:
  * a business interpretation
  * a likely root-cause for any observed friction

Why this matters: it shows that LLMs can lift the cognitive level from
'event labels' to 'business story', complementing the numeric outputs of
Approach A.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.approach_b_genai.llm_client import LLMClient
from src.utils.io_utils import GENAI_DIR, FIG_DIR
from src.utils.text_render import render_card_grid, render_bar_chart


CASE_SUMMARY_SYS = (
    "You are a process-mining analyst. Given a single case trace, return a STRICT "
    "JSON object with keys: summary (1 sentence), issues (array of short tags "
    "drawn from: rework, missing_permit, rejected, slow, skipped_approval, "
    "long_idle, normal). No prose outside the JSON."
)

VARIANT_SYS = (
    "You are a process-mining consultant. Given a variant's activity sequence and "
    "its KPIs, write at most 3 sentences explaining (1) what business situation "
    "this variant likely represents and (2) whether it suggests friction or rework. "
    "Plain text only."
)


def sample_cases(path: Path, k: int = 60, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    pool = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    return rng.sample(pool, min(k, len(pool)))


def summarise_cases(client: LLMClient, sample: list[dict], out_path: Path):
    with out_path.open("w", encoding="utf-8") as fh:
        for c in sample:
            prompt = f"Case ID: {c['case_id']} ({c['log']})\nNarrative: {c['text']}\nRespond with JSON only."
            resp = client.chat(prompt, max_tokens=256, temperature=0.0)
            fh.write(json.dumps({"case_id": c["case_id"], "log": c["log"],
                                  "input": c["text"], "llm": resp}) + "\n")
    print(f"Wrote case summaries → {out_path}")


def summarise_variants(client: LLMClient, digest: dict, out_path: Path):
    with out_path.open("w", encoding="utf-8") as fh:
        for log, info in digest.items():
            for v in info["top_variants"]:
                prompt = (
                    f"Log: {log}\nVariant rank {v['rank']} covers {v['n_cases']} cases "
                    f"({v['share_pct']}%). Median duration {v['median_duration_d']} d. "
                    f"Rejected rate {v['rejected_rate']*100:.1f}%. "
                    f"Has-permit rate {v['has_permit_rate']*100:.1f}%.\n"
                    f"Activity sequence: {' → '.join(v['trace'])}"
                )
                resp = client.chat(prompt, max_tokens=200, temperature=0.1)
                fh.write(json.dumps({"log": log, "rank": v["rank"],
                                      "n_cases": v["n_cases"], "llm": resp}) + "\n")
    print(f"Wrote variant interpretations → {out_path}")


def main() -> None:
    nl_path = GENAI_DIR / "cases_nl.jsonl"
    digest_path = GENAI_DIR / "variant_digest.json"
    if not nl_path.exists() or not digest_path.exists():
        raise SystemExit("Run b1_trace_preprocessing.py first.")

    digest = json.loads(digest_path.read_text(encoding="utf-8"))
    sample = sample_cases(nl_path, k=60)

    case_client    = LLMClient(system=CASE_SUMMARY_SYS)
    variant_client = LLMClient(system=VARIANT_SYS)
    print(f"Provider: case={case_client.provider}, variant={variant_client.provider}")

    case_jsonl = GENAI_DIR / "b2_case_summaries.jsonl"
    var_jsonl  = GENAI_DIR / "b2_variant_interpretations.jsonl"
    summarise_cases   (case_client,    sample,  case_jsonl)
    summarise_variants(variant_client, digest,  var_jsonl)

    _render_images(case_jsonl, var_jsonl)


def _render_images(case_jsonl: Path, var_jsonl: Path) -> None:
    """Render b2 outputs as PNG cards + an issue-tag frequency chart."""
    # 1) issue-tag frequency from case summaries
    tag_counts: dict[str, int] = {}
    case_cards: list[dict] = []
    for line in case_jsonl.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        llm = rec.get("llm", "")
        try:
            data = json.loads(llm[llm.find("{"): llm.rfind("}") + 1])
            for tag in data.get("issues", []) or []:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            summary = data.get("summary", "(no summary)")
        except Exception:
            summary = llm.splitlines()[0] if llm else "(unparsed)"
        case_cards.append({
            "title": f"{rec['log']} :: {rec['case_id']}",
            "subtitle": "LLM case summary",
            "body": summary,
        })

    render_bar_chart(tag_counts, FIG_DIR / "b2_issue_tag_frequency.png",
                     title="B2 — Issue tags across sampled cases",
                     ylabel="cases", color="#1565C0")

    # cap cards per image so files stay screenshot-friendly
    chunk = 12
    for i in range(0, len(case_cards), chunk):
        page = i // chunk + 1
        render_card_grid(case_cards[i:i + chunk],
                         FIG_DIR / f"b2_case_summaries_p{page}.png",
                         title=f"B2 — Case summaries (page {page})", ncols=2)

    # 2) variant interpretations
    var_cards: list[dict] = []
    for line in var_jsonl.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        var_cards.append({
            "title": f"{rec['log']} — variant V{rec['rank']}",
            "subtitle": f"covers {rec['n_cases']} cases",
            "body": rec.get("llm", ""),
        })
    for i in range(0, len(var_cards), chunk):
        page = i // chunk + 1
        render_card_grid(var_cards[i:i + chunk],
                         FIG_DIR / f"b2_variant_interpretations_p{page}.png",
                         title=f"B2 — Variant interpretations (page {page})",
                         ncols=2, accent="#2E7D32")
    print(f"  rendered b2 PNGs -> {FIG_DIR}")


if __name__ == "__main__":
    main()
