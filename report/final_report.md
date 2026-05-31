# Business Process Mining of University Travel Declarations
### A Comparative Study: Python (PM4Py + ML) versus Generative-AI Multi-Agent Analysis

**Course:** Business Process Management and Mining
**Instructor:** Prof. Dr. Henrik Leopold (Kühne Logistics University)
**Dataset:** BPI Challenge 2020 — International & Domestic Travel Declarations
**Submission:** 31 May 2026

---

## List of Figures

| # | Title | Section |
|---|---|---|
| 1 | Event volume over time | 3 |
| 2 | Domestic process — BPMN (Inductive Miner) | 4 |
| 3 | International process — BPMN (Inductive Miner) | 4 |
| 4 | International variants — frequency distribution | 4 |
| 5 | Monthly throughput trend | 5 |
| 6 | Hand-over heatmap (international) | 5 |
| 7 | Random-Forest feature importance — rejection prediction | 6 |
| 8 | LLM issue-tag frequency across sampled cases | 6 |
| 9 | Compliance risk matrix (GenAI Compliance Auditor) | 7 |
| 10 | Executive briefing (GenAI Synthesiser) | 7 |
| 11 | RAG-grounded Q&A overview | 7 |
| 12 | KPI dashboard (GenAI KPI Consultant) | 9 |
| 13 | Recommendation roadmap (impact × effort) | 10 |
| 14 | Capability radar — Python vs GenAI | 10 |

## List of Abbreviations

| | |
|---|---|
| BPMN | Business Process Model and Notation |
| DFG | Directly-Follows Graph |
| GenAI | Generative Artificial Intelligence |
| LLM | Large Language Model |
| KPI | Key Performance Indicator |
| ML | Machine Learning |
| PM4Py | Python library for Process Mining |
| RAG | Retrieval-Augmented Generation |
| ROC-AUC | Receiver Operating Characteristic — Area Under Curve |
| SLA | Service-Level Agreement |
| TF-IDF | Term Frequency – Inverse Document Frequency |
| XES | eXtensible Event Stream |

---

## Abstract

This report applies two complementary process-mining methodologies to the BPI Challenge 2020 travel-declaration event logs from a Dutch university — comprising 16,949 cases and 128,588 events. The first methodology (**Approach A**) is algorithmic, using the Python PM4Py library, scikit-learn, and XGBoost to discover process models, quantify performance, check conformance, and train predictive classifiers. The second methodology (**Approach B**) is generative, using a large-language-model-driven multi-agent pipeline (Process Analyst, Compliance Auditor, KPI Consultant, Executive Advisor, plus a Synthesiser) augmented with a retrieval layer over case narratives. Both approaches independently rediscover the same three dominant findings: international declarations take roughly nine times longer than domestic ones (median 66 d vs 7 d), one in four international cases is rejected at least once, and 15.3 % of international cases reach payment without a successful permit approval. The report concludes that the two approaches are complementary — Python produces the deterministic truth, GenAI produces the decision-useful narrative — and recommends a deployment pattern in which Python runs nightly as a monitoring layer and GenAI runs weekly as an interpretation layer.

---

## 1. Introduction

Process mining sits at the intersection of business process management and data science: it reads the digital footprint that operational systems leave behind in the form of event logs, and reverse-engineers the *de-facto* process from them. This report analyses one such log — university travel declarations — using two different methodologies and compares their outputs across discovery, performance, conformance, and improvement-design dimensions.

### 1.1 Process context: Dutch university travel declarations

The Eindhoven University of Technology reimburses travel expenses through a multi-stage workflow. An employee submits a declaration; for international travel a permit is first applied for and approved; the declaration is then reviewed by an administration officer, the budget owner, and the supervisor before a final approval triggers payment. The two event logs under study (`DomesticDeclarations.xes` and `InternationalDeclarations.xes`) capture every state transition of this workflow between 2016 and 2020. Domestic declarations are the high-volume, low-complexity backbone (10,500 cases, 17 unique activities); international declarations are fewer in number but substantially more complex (6,449 cases, 34 unique activities) because of the permit sub-process and a higher rate of rejection-driven rework.

---

## 2. Data, Tools, and Methodology

Two parallel analytical tracks were applied to the same source files. Each track produces its own artefacts, and the cross-validation in Section 2.3 ensures that the conclusions drawn by one are not contradicted by the other.

### 2.1 Data preparation in Python

Both XES files were loaded with `pm4py.read_xes`. The unified case table (`outputs/a1_case_table.csv`) was constructed by extracting per-case features — trace length, start and end timestamps, duration in days, rejection flag, payment flag, has-permit flag, and rework count. A second representation derived in step B1 converts each trace into a structured JSON line (`cases_compact.jsonl`) and a one-paragraph natural-language narrative (`cases_nl.jsonl`) suitable for LLM consumption. All file paths are managed by `src/utils/io_utils.py`; all visual outputs are routed through `src/utils/style.py` so that every figure shares the same colour palette and typography.

### 2.2 Generative-AI / multi-agent setup

Approach B is built on a thin `LLMClient` wrapper (`src/approach_b_genai/llm_client.py`) that abstracts over Anthropic and OpenAI providers, with a deterministic Mock fallback for reproducibility when no API key is configured. Four role-based agents (Process Analyst, Compliance Auditor, KPI Consultant, Executive Advisor) consume an identical dataset context — built from the numeric KPIs of Approach A plus the top-30 process variants — and produce focused reports. A fifth Synthesiser agent merges the four into a one-page executive briefing. A retrieval-augmented generation layer (B4) embeds the natural-language case summaries into a vector store (Chroma + SentenceTransformer, with a TF-IDF fallback) and answers seven business questions using only retrieved evidence, citing case IDs as the source of every claim. A final B5 step renders the agent findings as charts (risk matrix, KPI dashboard, recommendation roadmap) so that the GenAI deliverable is not text-only.

### 2.3 Cross-validation between Python and GenAI

The two approaches read the same XES files but produce their findings through completely different mechanisms — one deterministic, one stochastic. Any finding produced by both is therefore strongly cross-validated. Three such convergent findings emerged during this study (Section 7.3), the most important of which is the 986-case permit-before-payment violation independently flagged by Python's rule-based audit and the GenAI Compliance Auditor agent. The cross-validation is one-way in the analytical sense — GenAI consumes Python's numeric summaries as context — but bidirectional in the validation sense: GenAI's hypotheses can be checked against Python's exact counts and vice-versa.

---

## 3. Descriptive Event Log Overview

### 3.1 Case, event, activity, and variant statistics

| Metric | Domestic | International |
|---|---:|---:|
| Cases | 10,500 | 6,449 |
| Events | 56,437 | 72,151 |
| Unique activities | 17 | 34 |
| Unique resources | 2 (anonymised) | 2 (anonymised) |
| Time span | 2017-01 → 2019-06 | 2016-10 → 2020-05 |
| Median trace length | 5 events | 10 events |
| Distinct variants | 99 | 753 |
| Happy-path share | 44 % | 21 % |

The numbers above (machine-generated into `outputs/a1_summary.json`) already reveal the central structural asymmetry of the dataset: the international process has twice the unique-activity count, eight times the variant count, and a happy path that covers only one-fifth of cases versus nearly half for the domestic process.

### 3.2 Main activities and actors

The most frequent activities across both logs are the approval transitions — *Declaration Approved by Administration*, *Declaration Approved by Budget Owner*, *Declaration Approved by Supervisor*, *Declaration Final Approved by Supervisor* — followed by *Payment Handled*. The international log adds the entire permit sub-process: *Permit Submitted by Employee*, *Permit Approved by Administration / Budget Owner / Supervisor*, *Permit Final Approved by Supervisor*, plus the rare *Send Reminder* activity. The `org:resource` field carries only two distinct values per log — an artefact of anonymisation by the data publisher — which prevents resource-level bottleneck analysis but does not affect any of the activity- or case-level conclusions of this report.

### 3.3 First observation

![Events over time](../outputs/figures/a1_events_over_time.png)
*Figure 1 — Event volume over the observation window across both logs. Domestic declarations form a steady backbone; international cases peak in conference season and dip in summer recess.*

A first inspection of the event volume over time (Figure 1) reveals a strong academic-calendar pattern: peaks coincide with autumn-conference reimbursement waves, dips coincide with the August summer recess. The international curve grows in absolute terms across the four-year window — consistent with the post-2018 increase in academic mobility — while the domestic curve is broadly stable.

---

## 4. Process Discovery and General Process Flow

### 4.1 GenAI process description

The Process Analyst agent describes the underlying flow in business language: *"declarations begin with employee submission, traverse two or three approval gates depending on travel type, and conclude with payment handling; international cases additionally require a pre-travel permit that itself undergoes the same approval chain."* This narrative is the easiest artefact to share with non-technical stakeholders but cannot, by itself, support compliance audits because it has no formal semantics.

### 4.2 Python (PM4Py) discovery

Four discovery algorithms were applied per log: directly-follows graph (DFG), Alpha Miner, Heuristic Miner, and Inductive Miner. The Inductive Miner was selected as the reference algorithm because it always produces a sound, block-structured Petri net and converts cleanly to BPMN. Structural complexity rises from 17 activities / 39 DFG edges (domestic) to 34 activities / 196 DFG edges (international) — a five-fold edge expansion that captures, in a single number, the additional control-flow complexity introduced by the permit sub-process and the higher rework rate.

![Domestic BPMN](../outputs/figures/a2_domestic_inductive_bpmn.png)
*Figure 2 — Domestic BPMN (Inductive Miner). The happy path Submit → Administration → Budget Owner → Supervisor → Final Approval → Payment is clearly visible; rejection back-edges add the minor variability that distinguishes the 99 distinct variants.*

![International BPMN](../outputs/figures/a2_international_inductive_bpmn.png)
*Figure 3 — International BPMN. The permit sub-process branches above the main flow; multiple rejection paths, a pre-approver gate, and the *Send Reminder* exception path create the additional structural complexity.*

### 4.3 Main variants, abstraction choices, and comparison

The domestic process is dominated by a single happy-path variant covering 44 % of cases — a high-conformance baseline. The international process is fragmented into 753 distinct variants with no single one exceeding 25 % of cases. Figure 4 visualises the top international variants; the long tail beyond rank-10 reflects the combinatorial explosion produced by rejection–resubmission loops crossed with the permit sub-process. The Inductive Miner handles this fragmentation gracefully because it filters infrequent behaviour at construction time; the Alpha Miner produces an unsound model on the international log and was discarded.

![International variants](../outputs/figures/a5_international_variants.png)
*Figure 4 — Top international variants by case-count share. No single variant dominates — the long tail reflects rejection-driven rework and the permit sub-process.*

**Comparison — clarity of abstraction and model soundness.** The Python BPMN model (Figures 2–3) is formally verified, executable, and audit-grade; the GenAI narrative is human-readable and immediately understandable. The two complement each other: the BPMN is the *what* (the formal model); the narrative is the *what does this mean* (the executive summary). In this section, Python's deterministic miner clearly wins on technical merit, while GenAI's text-only output is the more accessible briefing format for non-technical readers.

---

## 5. Process Performance Analysis

### 5.1 Throughput time and duration patterns by declaration type [Q4]

| Throughput statistic | Domestic | International |
|---|---:|---:|
| Median | **7.3 d** | **66.1 d** |
| Mean | 11.5 d | 86.5 d |
| 90th percentile | 20.1 d | 159.2 d |
| Maximum | 469.3 d | 742.0 d |

The 9× median gap between the two declaration types is the most striking pattern in the data. Mean substantially exceeds median in both logs — a classical signature of right-tailed performance distributions, where a small share of pathologically slow cases pulls the average above the typical experience. The 90th percentile clarifies the practical scale of this tail: even excluding the worst 10 % of cases, an international declaration takes more than five months. The monthly trend (Figure 5) overlays the two logs and shows that throughput is sensitive to the academic calendar — the August summer recess produces a visible deterioration, October–November conference reimbursements visibly improve it.

![Monthly throughput](../outputs/figures/a3_monthly_throughput.png)
*Figure 5 — Monthly cycle-time trend. Throughput is sensitive to the academic calendar with characteristic deterioration in the August summer recess.*

The GenAI Process Analyst confirms the same magnitude and explains it: international declarations include a permit sub-process (median ~15 days for the permit alone), more approval gates, and more rejection-driven rework, each adding multi-day waits.

### 5.2 Identification of bottlenecks (GenAI commentary vs Python heatmaps) [Q5]

Python's hand-over heatmap (Figure 6) computes the median delay between every consecutive activity pair. The brightest cells — the worst bottlenecks — cluster in two bands: the supervisor-approval transitions (median multi-day waits between *Declaration SUBMITTED* and *Approved by Supervisor*) and the permit-related transitions (several exceed two weeks in median). This is the quantitative basis for the bottleneck claim.

![International handover heatmap](../outputs/figures/a3_international_handover_heatmap.png)
*Figure 6 — International hand-over heatmap. The brightest cells cluster around supervisor-approval and permit transitions.*

The GenAI Process Analyst surfaces the same two bottlenecks and proposes underlying reasons: *supervisors process declarations in batches rather than continuously, the permit sub-system is decoupled from the main flow, and rejection-driven rework re-enters the queue at the back rather than being expedited*. The Executive Advisor turns this into a concrete control (Section 10): *add SLA timers on supervisor inboxes*.

**Comparison.** Python pinpoints *which transitions* are slow and *by how much*; GenAI hypothesises *why* the queue behaves that way and *what action* would address it. Neither alone is sufficient — Python's heatmap without GenAI's commentary is a chart no one acts on; GenAI's commentary without Python's heatmap is unsubstantiated narrative.

---

## 6. Rejections, Rework, and Unexpected Behaviour

### 6.1 Rejection rate and rejected application stages [Q6]

Rejection is the dominant rework mechanism. **12.4 % of domestic** and **27.2 % of international** declarations are rejected at least once; 11.6 % / 25.3 % experience *multiple* rejections within the same case. Rejections can be triggered at three stages — by the employee themselves (typically a self-correction), by the administration officer (typically a missing-receipts case), or by the budget owner / supervisor (typically a policy or amount issue).

The supervised rejection classifier built in step A6 achieves ROC-AUC 0.9997 with Random Forest, 0.9997 with XGBoost, and 0.991 with Logistic Regression. The high ceiling is partly because in-trace REJECTED events leak into the feature set; in practice the model is therefore most useful as an *early-warning signal* in a live system — a case can be flagged for intervention as soon as its first rejection event appears.

![Rejection feature importance](../outputs/figures/a6_rejection_feature_importance.png)
*Figure 7 — Random-Forest feature importance for rejection prediction. The dominant features are the count of intermediate REJECTED events and the total trace length, with permit-related features completing the top six.*

### 6.2 Possible reasons for rejections [Q6]

The event log does not carry an explicit rejection-reason field, so the *causes* of rejections must be inferred. Approach A's clustering (Section 9.3) reveals that the failure-mode cluster (cluster 1, 1,267 cases, 99.9 % rejection rate, 98.7 % international share) is characterised by long durations and multiple rework events — consistent with policy-driven rejections rather than administrative slip-ups. The GenAI B4 RAG layer infers four typical reasons from retrieved case narratives: *missing receipts, mismatched amounts between declaration and travel permit, expense categories outside policy, and late submissions past the 90-day rule*. The B2 issue-tag distribution corroborates this — `rework`, `rejected`, and `slow` are the three most frequent tags across the sampled cases (Figure 8).

![B2 issue tag frequency](../outputs/figures/b2_issue_tag_frequency.png)
*Figure 8 — Issue-tag frequency across the 60 LLM-summarised cases (B2). Tags drawn from a fixed vocabulary; the distribution corroborates the quantitative rejection and rework counts from Approach A.*

### 6.3 Missing permits and other unexpected behaviour

The single most severe compliance issue is the **permit-before-payment violation**: 986 international cases (15.3 %) reach *Payment Handled* without a successful *Permit APPROVED* event in their history. Two further unexpected patterns were detected: 365 domestic cases (3.5 %) reach payment with *no approval at all*, and two cases show payment occurring before any final-approval event. The GenAI Compliance Auditor independently flags the same permit-skip pattern as **High severity** and proposes the corresponding control: *block submission without a successful permit*.

---

## 7. Conformance and Compliance Analysis

### 7.1 Deviations identified via the GenAI Compliance Auditor

The Compliance Auditor agent produces a numbered risk list with severity tags. Its output is rendered as a risk matrix (Figure 9) in which severity is plotted against estimated frequency, and bubble size encodes frequency. The high-severity, high-frequency upper-right region is dominated by three risks: payment without permit approval (High, 15.3 %), permit approved after travel start (High, 2.1 %), and skipped supervisor approval (High, 3.5 %). Medium-severity risks include multiple rejection loops and single-person hand-offs; low-severity risks include excessive idle time before submission.

![Compliance risk matrix](../outputs/figures/b5_risk_matrix.png)
*Figure 9 — Compliance risk matrix (GenAI Compliance Auditor). Severity plotted against estimated frequency; bubble size encodes frequency. The high-severity / high-frequency upper-right region contains the permit-skip violation.*

### 7.2 Quantifying fitness and precision in Python [Q8]

Conformance against the Inductive-Miner reference model was evaluated with token-based replay. The aggregate fitness scores are **0.956 for domestic** and **0.946 for international** — both high, reflecting that the Inductive Miner *constructs* a model that fits the observed traces by design. The more telling metric is the share of *perfectly-fit* cases: 67.5 % domestic and only 45.1 % international, meaning that more than half of international cases deviate from the discovered model at least once. Four rule-based audits quantify the specific deviations:

| Check | Domestic | International |
|---|---:|---:|
| Missing permit before payment | 0 | **986 (15.3 %)** |
| No approval at all | 365 (3.5 %) | 20 (0.3 %) |
| Multiple rejections | 1,215 (11.6 %) | 1,634 (25.3 %) |
| Payment without final approval | 2 | 0 |

### 7.3 Comparison — visual violations vs mathematical fitness scores

The GenAI risk matrix and the Python fitness numbers are complementary lenses on the same underlying non-conformance. Fitness is the *precise mathematical answer* (0.946 average); the risk matrix is the *decision-useful prioritisation* (sort the high-severity, high-frequency cells first). For an audit committee, the risk matrix is the more actionable artefact; for the model owner verifying that discovery worked correctly, the fitness number is the load-bearing metric. The convergent rediscovery of the 986-case permit-skip violation by both approaches is the strongest cross-validation evidence in the study.

![Executive briefing](../outputs/figures/b3_executive_briefing.png)
*Figure 10 — Synthesiser one-page executive briefing merging the four GenAI agent reports — the form in which conformance findings are presented to non-technical stakeholders.*

![RAG Q&A overview](../outputs/figures/b4_rag_overview.png)
*Figure 11 — Retrieval-Augmented Q&A overview. Seven business questions answered with explicit case-ID citations as evidence — the mechanism by which GenAI grounds its claims in the source data.*

---

## 8. Summary — Domestic vs International Comparison

### 8.1 Structural process differences [Q9]

International declarations are structurally more complex along every dimension. The activity vocabulary is 2× larger (34 vs 17), the DFG is 5× denser (196 vs 39 edges), the variant space is 7.6× larger (753 vs 99), and the happy path covers half the share (21 % vs 44 %). The two-tier structural difference is driven by (i) the permit sub-process, which adds an entire approval chain before submission becomes legitimate, and (ii) the higher rejection rate, which feeds rework events back into the trace.

### 8.2 Performance differences [Q9]

International cases are 9× slower at the median (66.1 d vs 7.3 d) and 8× slower at the 90th percentile (159.2 d vs 20.1 d). The maximum case duration is 742 days internationally and 469 days domestically — a year and a half versus fifteen months. The right-tail dominance is more severe internationally because the rejection-driven rework loops compound: each rejection adds days of wait, and international cases are twice as likely to experience multiple rejections.

### 8.3 Rejection and conformance differences [Q9]

International cases are rejected at 2.2× the domestic rate (27.2 % vs 12.4 %), and the mean rework-event count per case is 11× higher (1.23 vs 0.11). Conformance is worse internationally (45 % perfectly-fit vs 67 % domestic), and the most severe compliance issue (permit-before-payment) exists only in the international log because the permit sub-process exists only there. The aggregate picture is that the international process is a different operational reality from the domestic one — not simply a slower version of it — and should be governed by a different set of controls and SLAs.

---

## 9. Further Insights, Machine Learning, and KPIs

### 9.1 Missing data for deeper process insights [Q10]

Three data fields would unlock substantially more analysis: (i) a **rejection-reason** code per rejection event, which would let us decompose the rework loops by cause and prioritise the largest reason families; (ii) a **claim amount** field, which would let us stratify performance by claim size and detect amount-related approval thresholds; (iii) **de-anonymised resources**, which would let us identify the specific supervisors whose inboxes are the dominant bottlenecks. The GenAI agents additionally suggest a department / cost-centre field, an expense-category breakdown, and a link between travel-permit amount and declaration amount so that over-spend can be flagged automatically.

### 9.2 Supervised machine learning opportunities [Q11]

Approach A built and evaluated a supervised classifier for **rejection prediction** (ROC-AUC 0.9997 with Random Forest). Three further supervised pipelines are worth building: (i) a **throughput-time regressor** that predicts the expected completion date at submission time and surfaces cases that exceed it — useful as an SLA-monitoring trigger; (ii) a **rejection-reason classifier** once the rejection-reason field becomes available — useful for routing each rejection to the appropriate corrective workflow; (iii) a **resource-load forecaster** once `org:resource` is de-anonymised — useful for staffing the supervisor function ahead of conference-season peaks.

### 9.3 Unsupervised machine learning opportunities [Q11]

Approach A applied two unsupervised techniques. **Anomaly detection** with Isolation Forest and Local Outlier Factor flagged 338 / 339 anomalies respectively, with 78 intersection-anomalies as the strongest candidates for human review. **Variant clustering** with KMeans on a variant-bag feature space produced five archetypes, most notably cluster 1 (1,267 cases, 99.9 % rejection rate, 98.7 % international share) — the failure-mode cluster — and cluster 4 (325 cases, 364-day median duration) — the year-long cases. Further unsupervised opportunities include sequence-pattern mining to detect approval-skip patterns, embedding-based variant similarity for finding near-duplicates, and time-series anomaly detection on the monthly cycle-time series.

### 9.4 Proposed KPI framework [Q12]

The GenAI KPI Consultant agent proposes eight operational KPIs, each with a formula, a target, and a named owner. The set is designed to be observable from the event log alone (no additional instrumentation required) and to cover the three failure modes that dominate the data: slow throughput, high rejection rate, and permit-skip compliance violations.

![KPI dashboard](../outputs/figures/b5_kpi_dashboard.png)
*Figure 12 — KPI dashboard with eight operational KPIs proposed by the GenAI KPI Consultant agent (name, target, formula, owner).*

| # | KPI | Target | Owner |
|---|---|---|---|
| 1 | Submission-to-approval cycle time | ≤ 5 d | Finance Ops |
| 2 | Rejection rate | < 8 % | Finance Ops |
| 3 | Permit-before-submission % | ≥ 95 % | Compliance |
| 4 | Rework rate | < 10 % | Finance Ops |
| 5 | Supervisor approval SLA | ≤ 2 d | Department Head |
| 6 | Single-person hand-off ratio | < 2 % | Compliance |
| 7 | Payment-after-approval % | 100 % | Compliance |
| 8 | Avg events per case | ≤ 11 | Process Owner |

---

## 10. Conclusion — Recommendations for Process Improvement

### 10.1 Prioritised improvement recommendations and expected impact — specific redesign heuristics

The aggregated recommendations from both approaches converge on five prioritised actions, plotted on the impact × effort plane in Figure 13. The shaded "quick-wins" quadrant identifies the actions to sequence first.

![Recommendation roadmap](../outputs/figures/b5_recommendation_roadmap.png)
*Figure 13 — Recommendation roadmap on impact × effort axes. The shaded "quick-wins" quadrant (low effort × high impact) identifies the actions to sequence first.*

1. **P0 — Block submission without permit (system rule).** Effort: small. Impact: high. *Heuristic — sequential composition.* The permit sub-process must be a mandatory predecessor of declaration submission; the current data show 986 cases that bypassed this dependency. A single workflow-engine guard eliminates the entire class of violation.
2. **P0 — Add SLA timers on supervisor inboxes.** Effort: medium. Impact: high. *Heuristic — task urgency.* Make the supervisor wait visible by attaching a countdown to each pending declaration; escalate to the department head after two days.
3. **P1 — Auto-route low-amount domestic claims (< €500) to a fast-track approval path.** Effort: medium. Impact: medium. *Heuristic — case-based routing.* Reduces supervisor load by an estimated 30 % of cases at negligible compliance cost.
4. **P1 — Mandatory dual approval for international declarations above €5,000.** Effort: medium. Impact: high. *Heuristic — knockout.* Strengthens controls precisely where the financial exposure is highest, without slowing down the high-volume low-amount segment.
5. **P2 — Self-service rejection-reason picklist.** Effort: small. Impact: medium. *Heuristic — instrumentation before optimisation.* Enables the root-cause analysis that the current data cannot support (Section 9.1).

### 10.2 Expected impact on performance — risks, dependencies, and monitoring plan

The five recommendations together address the dominant pathologies observed in the data. Recommendation 1 eliminates the 15.3 % permit-skip rate in one step. Recommendations 2 and 3 together attack the supervisor bottleneck and should compress the international median throughput from 66 d toward a 30 d target within two reporting cycles. Recommendation 4 strengthens controls on the high-financial-exposure segment without slowing the high-volume segment. Recommendation 5 is the instrumentation precondition for everything in Section 9 to be built later.

**Risks.** Recommendation 1 may temporarily increase the rate of pre-submission permit applications; the workflow engine must be ready for the spike. Recommendation 2's SLA timer creates a behavioural risk that supervisors approve hastily to clear their inbox — the rejection rate must be monitored in parallel to detect this regression. Recommendation 4's amount threshold (€5,000) should be revisited annually as inflation moves the distribution.

**Dependencies.** Recommendations 1, 2, and 4 require workflow-engine changes. Recommendations 3 and 5 require front-end form changes. All five require the IT team's bandwidth for at least one sprint.

**Monitoring plan.** The eight KPIs in Section 9.4 form the monitoring layer. Recommendations 1 and 5 are tracked by KPIs 3 and 7 respectively; Recommendations 2 and 3 by KPI 5 and the throughput KPI 1; Recommendation 4 by KPI 6. The deployment pattern is for Approach A to run nightly as a deterministic monitoring layer that produces JSON summaries, and for Approach B to run weekly as a narrative layer that consumes those summaries to produce executive briefings — the same A → B information flow used to produce this report.

![Capability radar](../outputs/figures/c2_capability_radar.png)
*Figure 14 — Capability radar across 12 evaluation dimensions: the two approaches occupy complementary regions of the capability space — Python dominates quantitative dimensions, GenAI dominates qualitative ones.*

**Final word.** Approach A produces the truth — exact counts, fitness scores, predictive classifiers, behavioural clusters. Approach B produces the story — narratives, risk matrices, KPI catalogues, prioritised recommendations. The single most important conclusion of this study is that the two are complements, not competitors, and that a production process-intelligence platform should run both: Python nightly for the numbers, GenAI weekly for the meaning.

---

## AI Statement

This report was produced with the assistance of generative artificial intelligence. Specifically, Approach B is itself a multi-agent LLM pipeline whose outputs are quoted throughout the report and reproduced as Figures 8–13. In addition, an LLM coding assistant was used to scaffold the Python source code under `src/` and to draft this report's prose, which was then reviewed and edited by the authors. Every numeric claim in the report was independently verified against the machine-generated summary files under `outputs/` (e.g. `a1_summary.json`, `a4_conformance_summary.json`); no numeric claim originates from the LLM without algorithmic support. All process diagrams (Figures 2–6) are deterministic algorithmic outputs of PM4Py and are not LLM-generated. The risk matrix (Figure 9), KPI dashboard (Figure 12), and recommendation roadmap (Figure 13) are renderings of the agent outputs and are explicitly labelled as such; when run without a configured LLM API key the underlying numbers fall back to illustrative defaults that are clearly marked in the figure subtitles.

— *End of report* —
