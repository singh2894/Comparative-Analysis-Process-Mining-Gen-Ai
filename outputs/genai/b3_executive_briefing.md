# Executive briefing (GenAI / multi-agent)

[MOCK LLM — set ANTHROPIC_API_KEY or OPENAI_API_KEY for real output]
System role: You are the *Synthesiser* agent. Merge the four agent reports into one 1-page executive briefing with sections: Key Findings, Compliance Risks, Monitoring KPIs, Recommendations, Open Questions. Be terse and decisive.
Prompt digest: Combine the following four agent reports: === PROCESS_ANALYST === [MOCK LLM — set ANTHROPIC_API_KEY or OPENAI_API_KEY for real output] System role: You are the *Process Analyst*…

1. Observation: variability between domestic and international declarations
   suggests two distinct sub-processes that share early submission steps.
2. Likely bottleneck: hand-over between 'Declaration SUBMITTED' and the
   first supervisor approval — multi-day median wait.
3. Compliance concern: a non-trivial share of international cases reach
   'Payment Handled' without a 'Permit APPROVED' upstream.
4. Recommendation: enforce permit-before-submission via a system rule and
   add SLAs on supervisor inboxes; auto-route low-amount claims.
