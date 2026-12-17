"""Advanced retrieval: query translation, metadata filters, dense + BM25 search and Reciprocal Rank Fusion.

Pipeline for one question:
1. Query translation: the LLM writes reformulations, a query in the other language and a step-back query.
2. Structured retrieval: metadata filters (document type, language) restrict the candidate chunks.
3. Each query variant is searched densely (embeddings, all variants embedded in one request) and/or with
   BM25 keywords, depending on the strategy ("hybrid", "dense", "keyword").
4. All rankings are fused with Reciprocal Rank Fusion: score = sum(1 / (RRF_K + rank)).
The returned trace records every step, so the UI can visualise the RAG process.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from jura_bot_compact.core.config import Strategy
from jura_bot_compact.core.prompts import load_prompt
from jura_bot_compact.retrieval.knowledge_base import KnowledgeBase

RRF_K = 60
N_VARIANTS = 4
MAX_QUERY_CHARS = 300


@dataclass
class Hit:
    index: int  # chunk index in the knowledge base
    score: float  # fused RRF score
    ranks: dict[str, int]  # retriever name -> best rank (1-based) of this chunk


@dataclass
class SearchTrace:
    question: str
    variants: list[str]
    filters: dict[str, str]
    strategy: str
    candidates: int
    hits: list[Hit] = field(default_factory=list)


def translate_query(question: str, llm: BaseChatModel, n: int = N_VARIANTS) -> list[str]:
    """Original question plus up to n LLM-written variants (reformulations, other language, step-back)."""
    system, human = load_prompt("query_translation")
    try:
        reply = llm.invoke([SystemMessage(system.format(n=n)), HumanMessage(human.format(question=question))])
        lines = [ln.strip(" -*\t") for ln in str(reply.content).splitlines()]
    except Exception:  # boundary: retrieval still works with the original question alone
        lines = []
    variants = [question]
    for line in lines:
        if line and line not in variants:
            variants.append(line[:MAX_QUERY_CHARS])
    return variants[: n + 1]


def rrf(rankings: dict[str, list[int]], k: int = RRF_K) -> list[Hit]:
    """Fuse several rankings (name -> chunk indexes, best first) with Reciprocal Rank Fusion."""
    scores: dict[int, float] = defaultdict(float)
    ranks: dict[int, dict[str, int]] = defaultdict(dict)
    for name, ranking in rankings.items():
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
            ranks[idx][name] = rank
    ordered = sorted(scores, key=lambda i: -scores[i])
    return [Hit(i, scores[i], ranks[i]) for i in ordered]


def search(
    kb: KnowledgeBase,
    question: str,
    embeddings: Embeddings,
    llm: BaseChatModel | None = None,
    *,
    strategy: Strategy = "hybrid",
    top_k: int = 5,
    doc_type: str = "any",
    language: str = "any",
) -> SearchTrace:
    """Run the retrieval pipeline and return the trace with the top_k fused hits."""
    variants = translate_query(question, llm) if llm is not None else [question]
    allowed = kb.matching(doc_type, language)
    trace = SearchTrace(question, variants, {"doc_type": doc_type, "language": language}, strategy, len(allowed))
    if not allowed:
        return trace
    rankings: dict[str, list[int]] = {}
    if strategy in ("hybrid", "dense"):
        vectors = embeddings.embed_documents(variants)  # all variants in one request
        for i, vec in enumerate(vectors):
            rankings[f"dense q{i}"] = kb.dense_ranking(vec, allowed, limit=top_k * 3)
    if strategy in ("hybrid", "keyword"):
        for i, variant in enumerate(variants):
            rankings[f"bm25 q{i}"] = kb.keyword_ranking(variant, allowed)[: top_k * 3]
    trace.hits = rrf(rankings)[:top_k]
    return trace
