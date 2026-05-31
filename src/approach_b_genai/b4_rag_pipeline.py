"""Approach B · Step 4 — RAG pipeline over case narratives.

Embeds the natural-language case summaries (b1) into a local Chroma vector
store, then answers a fixed evaluation set of business questions by retrieving
the most relevant cases and asking the LLM to ground its answer in them.

Designed to degrade gracefully:
  * if chromadb / sentence-transformers are not installed, falls back to
    TF-IDF retrieval via scikit-learn (always available).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.approach_b_genai.llm_client import LLMClient
from src.utils.io_utils import GENAI_DIR, FIG_DIR
from src.utils.text_render import render_card_grid, render_text_card


QUESTIONS = [
    "Which activities or hand-overs appear to cause the largest delays?",
    "Why do international declarations take longer than domestic ones?",
    "What are the most common reasons cases get rejected and re-submitted?",
    "Are there cases where payment was handled without proper permit approval?",
    "Which user roles seem to be process bottlenecks?",
    "Are there suspicious self-approval or single-person hand-off patterns?",
    "What would be the three highest-impact process automations?",
]


def load_corpus() -> List[Tuple[str, str]]:
    p = GENAI_DIR / "cases_nl.jsonl"
    if not p.exists():
        raise SystemExit("Run b1_trace_preprocessing.py first.")
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        out.append((f"{rec['log']}::{rec['case_id']}", rec["text"]))
    return out


# ─────────────────── Retrieval back-ends ───────────────────
def build_chroma(corpus, k: int):
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.Client()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2")
    col = client.create_collection("cases", embedding_function=ef)
    ids   = [cid for cid, _ in corpus]
    docs  = [txt for _, txt in corpus]
    for i in range(0, len(docs), 5000):
        col.add(ids=ids[i:i+5000], documents=docs[i:i+5000])
    def retrieve(q: str):
        r = col.query(query_texts=[q], n_results=k)
        return list(zip(r["ids"][0], r["documents"][0]))
    return retrieve


def build_tfidf(corpus, k: int):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    ids  = [cid for cid, _ in corpus]
    docs = [txt for _, txt in corpus]
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2)).fit(docs)
    mat = vec.transform(docs)
    def retrieve(q: str):
        qv = vec.transform([q])
        sims = cosine_similarity(qv, mat).ravel()
        top = np.argsort(-sims)[:k]
        return [(ids[i], docs[i]) for i in top]
    return retrieve


def get_retriever(corpus, k: int = 8):
    try:
        return "chroma", build_chroma(corpus, k)
    except Exception as e:
        print(f"[rag] chroma unavailable ({e}); using TF-IDF fallback.")
        return "tfidf", build_tfidf(corpus, k)


# ─────────────────── Main ───────────────────
def main() -> None:
    corpus = load_corpus()
    backend, retrieve = get_retriever(corpus, k=8)
    client = LLMClient(system=(
        "You are a process-mining QA assistant. Answer the user's question "
        "STRICTLY using the supplied case excerpts. If the evidence is "
        "insufficient, say so."))
    print(f"Retriever backend: {backend}")

    results = []
    for q in QUESTIONS:
        hits = retrieve(q)
        evidence = "\n".join(f"- [{cid}] {txt}" for cid, txt in hits)
        prompt = (f"Question: {q}\n\nEvidence (retrieved case excerpts):\n"
                  f"{evidence}\n\nAnswer in <=120 words, citing case IDs.")
        ans = client.chat(prompt, max_tokens=400, temperature=0.1)
        results.append({"question": q, "retrieved": [cid for cid, _ in hits], "answer": ans})
        print(f"\nQ: {q}\nA: {ans[:200]}…")

    out_path = GENAI_DIR / "b4_rag_answers.json"
    out_path.write_text(json.dumps({"backend": backend, "results": results},
                                    indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")

    # One PNG card per Q&A (easier to screenshot individually) + a combined grid
    for i, r in enumerate(results, start=1):
        render_text_card(
            title=f"B4 RAG Q{i}",
            subtitle=f"backend={backend} · retrieved {len(r['retrieved'])} cases",
            body=f"Q: {r['question']}\n\nA: {r['answer']}\n\nRetrieved IDs:\n  - "
                 + "\n  - ".join(r["retrieved"]),
            out_png=FIG_DIR / f"b4_rag_q{i}.png",
            accent="#00695C",
        )
    cards = [{
        "title": f"Q{i}: {r['question'][:60]}",
        "subtitle": f"retrieved {len(r['retrieved'])} cases",
        "body": r["answer"],
    } for i, r in enumerate(results, start=1)]
    render_card_grid(cards, FIG_DIR / "b4_rag_overview.png",
                     title=f"B4 — RAG Q&A overview (backend: {backend})",
                     ncols=2, accent="#00695C")
    print(f"  rendered b4 PNGs -> {FIG_DIR}")


if __name__ == "__main__":
    main()
