"""Retrieval evaluation and A/B comparison of RAG strategies on the questions in evaluation/.

Every question lists its gold (file, page) pairs: AGG pages and 1-3 similar cases. A strategy scores, over the
top 10 chunks (the same metrics as jura_bot, so the runs can be compared):
- hit@1, hit@5, hit@10: share of questions with at least one gold page among the first k chunks,
- MRR: mean of 1 / rank of the first gold page (0 when none is in the top 10),
- recall@10: share of all gold pages that were retrieved.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from jura_bot_compact.core.config import Strategy
from jura_bot_compact.retrieval.knowledge_base import KnowledgeBase
from jura_bot_compact.retrieval.search import search

CUTOFFS = (1, 5, 10)


def first_rank(retrieved: list[tuple[str, int]], gold: list[tuple[str, int]]) -> int | None:
    """1-based rank of the first retrieved gold page, or None."""
    return next((i for i, ref in enumerate(retrieved, start=1) if ref in gold), None)


def question_rows(
    kb: KnowledgeBase,
    questions: list[dict[str, Any]],
    embeddings: Embeddings,
    strategy: Strategy = "hybrid",
    translator: BaseChatModel | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """One row per question with gold pages: hit@k (0/1), reciprocal rank, recall@top_k, and the retrieved
    passages (`contexts`, for the context metrics of RAGAS and DeepEval). Per question, so two configurations
    can be compared case by case (paired)."""
    rows = []
    for q in questions:
        if not q.get("gold"):
            continue
        trace = search(kb, q["question"], embeddings, translator, strategy=strategy, top_k=top_k)
        chunks = [kb.chunks[h.index] for h in trace.hits]
        retrieved = [(c.metadata["source"], c.metadata["page"]) for c in chunks]
        gold = [(g["file"], g["page"]) for g in q["gold"]]
        rank = first_rank(retrieved, gold)
        rows.append(
            {
                "id": q["id"],
                **{f"hit@{k}": float(rank is not None and rank <= k) for k in CUTOFFS},
                "mrr": round(1 / rank, 3) if rank else 0.0,
                f"recall@{top_k}": round(len(set(retrieved) & set(gold)) / len(gold), 3),
                "contexts": [c.page_content for c in chunks],
            }
        )
    return rows


def evaluate(
    kb: KnowledgeBase,
    questions: list[dict[str, Any]],
    embeddings: Embeddings,
    strategies: Iterable[Strategy] = ("dense", "keyword", "hybrid"),
    translator: BaseChatModel | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """One result row per strategy, averaged over the questions that have gold pages."""
    n_questions = sum(1 for q in questions if q.get("gold"))
    n = max(n_questions, 1)
    results = []
    for strategy in strategies:
        rows = question_rows(kb, questions, embeddings, strategy, translator, top_k)
        metrics = [*(f"hit@{k}" for k in CUTOFFS), "mrr", f"recall@{top_k}"]
        results.append(
            {
                "strategy": strategy + (" + query translation" if translator else ""),
                "questions": n_questions,
                **{m: round(sum(r[m] for r in rows) / n, 3) for m in metrics},
            }
        )
    return results
