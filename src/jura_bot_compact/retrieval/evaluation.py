"""Retrieval evaluation and A/B comparison of RAG strategies on the gold questions in knowledge/manifest.json.

For every answerable question the manifest lists the gold (file, page) pairs. A strategy scores:
- hit rate@k: share of questions where at least one gold page is among the top k chunks,
- MRR: mean of 1 / rank of the first gold page (0 when none is retrieved),
- recall@k: share of all gold pages that were retrieved.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from jura_bot_compact.core.config import Strategy
from jura_bot_compact.retrieval.knowledge_base import KnowledgeBase
from jura_bot_compact.retrieval.search import search


def score_question(retrieved: list[tuple[str, int]], gold: list[tuple[str, int]]) -> tuple[float, float, float]:
    """(hit, reciprocal rank, recall) for one question."""
    ranks = [i for i, ref in enumerate(retrieved, start=1) if ref in gold]
    hit = 1.0 if ranks else 0.0
    rr = 1.0 / ranks[0] if ranks else 0.0
    recall = len(set(retrieved) & set(gold)) / len(gold)
    return hit, rr, recall


def evaluate(
    kb: KnowledgeBase,
    questions: list[dict[str, Any]],
    embeddings: Embeddings,
    strategies: Iterable[Strategy] = ("dense", "keyword", "hybrid"),
    translator: BaseChatModel | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """One result row per strategy, averaged over the questions that have gold pages."""
    answerable = [q for q in questions if q.get("gold")]
    results = []
    for strategy in strategies:
        totals = [0.0, 0.0, 0.0]
        for q in answerable:
            trace = search(kb, q["question"], embeddings, translator, strategy=strategy, top_k=top_k)
            retrieved = [
                (kb.chunks[h.index].metadata["source"], kb.chunks[h.index].metadata["page"]) for h in trace.hits
            ]
            gold = [(g["file"], g["page"]) for g in q["gold"]]
            totals = [t + s for t, s in zip(totals, score_question(retrieved, gold), strict=True)]
        n = max(len(answerable), 1)
        results.append(
            {
                "strategy": strategy + (" + query translation" if translator else ""),
                "questions": len(answerable),
                f"hit_rate@{top_k}": round(totals[0] / n, 3),
                "mrr": round(totals[1] / n, 3),
                f"recall@{top_k}": round(totals[2] / n, 3),
            }
        )
    return results
