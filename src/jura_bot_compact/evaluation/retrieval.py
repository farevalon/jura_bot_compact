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


def evaluate(
    kb: KnowledgeBase,
    questions: list[dict[str, Any]],
    embeddings: Embeddings,
    strategies: Iterable[Strategy] = ("dense", "keyword", "hybrid"),
    translator: BaseChatModel | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """One result row per strategy, averaged over the questions that have gold pages."""
    answerable = [q for q in questions if q.get("gold")]
    n = max(len(answerable), 1)
    results = []
    for strategy in strategies:
        hits = dict.fromkeys(CUTOFFS, 0)
        rr = recall = 0.0
        for q in answerable:
            trace = search(kb, q["question"], embeddings, translator, strategy=strategy, top_k=top_k)
            retrieved = [
                (kb.chunks[h.index].metadata["source"], kb.chunks[h.index].metadata["page"]) for h in trace.hits
            ]
            gold = [(g["file"], g["page"]) for g in q["gold"]]
            rank = first_rank(retrieved, gold)
            for k in CUTOFFS:
                hits[k] += rank is not None and rank <= k
            rr += 1 / rank if rank else 0.0
            recall += len(set(retrieved) & set(gold)) / len(gold)
        results.append(
            {
                "strategy": strategy + (" + query translation" if translator else ""),
                "questions": len(answerable),
                **{f"hit@{k}": round(hits[k] / n, 3) for k in CUTOFFS},
                "mrr": round(rr / n, 3),
                f"recall@{top_k}": round(recall / n, 3),
            }
        )
    return results
