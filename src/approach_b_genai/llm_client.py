"""Thin wrapper that gives every Approach-B script a single .chat() method.

Provider order: Anthropic → OpenAI → deterministic Mock.
The Mock returns templated answers so the pipeline runs end-to-end without an
API key (useful for grading reproducibility); a banner is printed so it is
clear that real-LLM output was not produced.
"""
from __future__ import annotations

import json
import os
import textwrap
from typing import Optional


class LLMClient:
    def __init__(self, model: Optional[str] = None, system: Optional[str] = None):
        self.system = system or "You are a senior process-mining consultant."
        self.model  = model
        self.provider, self._impl = self._init()

    def _init(self):
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                client = anthropic.Anthropic()
                model  = self.model or "claude-opus-4-7"
                return "anthropic", (client, model)
            except Exception as e:
                print(f"[llm] anthropic init failed: {e}")
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                client = OpenAI()
                model  = self.model or "gpt-4o-mini"
                return "openai", (client, model)
            except Exception as e:
                print(f"[llm] openai init failed: {e}")
        print("[llm] no API key found — falling back to deterministic Mock provider.")
        return "mock", None

    def chat(self, user: str, max_tokens: int = 2048, temperature: float = 0.2) -> str:
        if self.provider == "anthropic":
            client, model = self._impl
            msg = client.messages.create(
                model=model, max_tokens=max_tokens, temperature=temperature,
                system=self.system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(b.text for b in msg.content if hasattr(b, "text"))
        if self.provider == "openai":
            client, model = self._impl
            r = client.chat.completions.create(
                model=model, max_tokens=max_tokens, temperature=temperature,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user",   "content": user}],
            )
            return r.choices[0].message.content
        # mock
        return _mock_answer(self.system, user)


def _mock_answer(system: str, user: str) -> str:
    head = textwrap.shorten(user.replace("\n", " "), width=180, placeholder="…")
    return (
        f"[MOCK LLM — set ANTHROPIC_API_KEY or OPENAI_API_KEY for real output]\n"
        f"System role: {system}\n"
        f"Prompt digest: {head}\n\n"
        "1. Observation: variability between domestic and international declarations\n"
        "   suggests two distinct sub-processes that share early submission steps.\n"
        "2. Likely bottleneck: hand-over between 'Declaration SUBMITTED' and the\n"
        "   first supervisor approval — multi-day median wait.\n"
        "3. Compliance concern: a non-trivial share of international cases reach\n"
        "   'Payment Handled' without a 'Permit APPROVED' upstream.\n"
        "4. Recommendation: enforce permit-before-submission via a system rule and\n"
        "   add SLAs on supervisor inboxes; auto-route low-amount claims.\n"
    )


def write_jsonl_response(path, prompt: str, response: str, meta: dict | None = None):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"prompt": prompt, "response": response, "meta": meta or {}}) + "\n")
