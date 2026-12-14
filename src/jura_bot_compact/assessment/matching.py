"""Similarity of a case description to the case notes and to the AGG sections.

Two modes, chosen by the user:
- "semantic": cosine similarity between the embedded query and each chunk (the stored vectors). With query
  translation on, the query's variants (including a German one for the German statute) are embedded in one
  request and each chunk keeps its best score. A percentage is the cosine similarity times 100.
- "keyword": BM25 over the same chunks, best variant per chunk, scaled so the best chunk is 100 %. BM25 has no
  absolute scale, so these percentages are relative to the best match.

A document's similarity is that of its best chunk: per case note (file) and per AGG section (statute page;
agg.txt has one § per page).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from jura_bot_compact.assessment.cases import CaseNote, first_sentence
from jura_bot_compact.retrieval.knowledge_base import KnowledgeBase, tokenize
from jura_bot_compact.retrieval.search import translate_query

SearchMode = Literal["semantic", "keyword"]
SECTION_LINE_RE = re.compile(r"^\[?((?:§|Art\.?) \d+[a-z]?(?: [^\]\n]{1,100})?)\]?$", re.MULTILINE)
ABBREVIATION_RE = re.compile(r"\(([^()\n]{1,30})\)\s*$")
CITATION_CHARS = 220


@dataclass
class Scores:
    variants: list[str]
    chunk: np.ndarray  # one similarity in [0, 1] per chunk of the knowledge base


def score_chunks(
    kb: KnowledgeBase,
    query: str,
    embeddings: Embeddings,
    mode: SearchMode = "semantic",
    translator: BaseChatModel | None = None,
) -> Scores:
    """Similarity of the query (and its translated variants) to every chunk."""
    variants = translate_query(query, translator) if translator is not None else [query]
    if not kb.chunks:
        return Scores(variants, np.zeros(0))
    if mode == "semantic":
        vectors = np.asarray(embeddings.embed_documents(variants), dtype=float)  # one request for all variants
        vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
        scores = (kb.vectors @ vectors.T).max(axis=1)
    else:
        assert kb.bm25 is not None
        scores = np.max([kb.bm25.get_scores(tokenize(v)) for v in variants], axis=0)
        best = float(scores.max())
        scores = scores / best if best > 0 else np.zeros(len(kb.chunks))
    return Scores(variants, np.clip(scores, 0.0, 1.0))


def _best_per_group(kb: KnowledgeBase, scores: np.ndarray, doc_type: str, by_page: bool) -> list[tuple[Any, int]]:
    """(group key, best chunk index) per document (or per page), best first."""
    best: dict[Any, int] = {}
    for i, chunk in enumerate(kb.chunks):
        meta = chunk.metadata
        if meta["doc_type"] != doc_type:
            continue
        key = (meta["source"], meta["page"]) if by_page else meta["source"]
        if key not in best or scores[i] > scores[best[key]]:
            best[key] = i
    return sorted(best.items(), key=lambda item: -scores[item[1]])


def section_title(text: str) -> str | None:
    found = SECTION_LINE_RE.search(text)
    return found.group(1).strip() if found else None


def match_cases(
    kb: KnowledgeBase, scores: Scores, notes: dict[str, CaseNote], limit: int, unmask: Any = lambda t: t
) -> list[dict[str, Any]]:
    """The `limit` most similar case notes, with their question, assessment, date and similarity."""
    rows = []
    for source, index in _best_per_group(kb, scores.chunk, "case", by_page=False)[:limit]:
        note = notes.get(source)
        rows.append(
            {
                "source": source,
                "case": note.number if note else source,
                "question": note.title if note else "",
                "assessment": first_sentence(note.result) if note else "",
                "date": note.date.isoformat() if note and note.date else None,
                "similarity": round(float(scores.chunk[index]), 4),
                "added": bool(note and note.added),
                "best_passage": unmask(kb.chunks[index].page_content),
            }
        )
    return rows


def section_body(text: str) -> str:
    """A passage without its section heading line."""
    return " ".join(ln for ln in text.splitlines() if section_title(ln) is None).strip()


def law_abbreviations(kb: KnowledgeBase) -> dict[str, str]:
    """Abbreviation per statute file, from its header line ("Allgemeines Gleichbehandlungsgesetz (AGG)")."""
    names: dict[str, str] = {}
    for chunk in kb.chunks:
        meta = chunk.metadata
        if meta["doc_type"] == "statute" and meta["page"] == 1 and meta["source"] not in names:
            first_line = chunk.page_content.strip().splitlines()[0] if chunk.page_content.strip() else ""
            found = ABBREVIATION_RE.search(first_line)
            names[meta["source"]] = found[1].strip() if found else meta["source"].rsplit(".", 1)[0].upper()
    return names


def match_laws(kb: KnowledgeBase, scores: Scores, limit: int) -> list[dict[str, Any]]:
    """The `limit` most similar statute sections (any law), with a citation from the best-matching passage."""
    abbreviations = law_abbreviations(kb)
    rows = []
    for (source, page), index in _best_per_group(kb, scores.chunk, "statute", by_page=True):
        page_chunks = [c for c in kb.chunks if c.metadata["source"] == source and c.metadata["page"] == page]
        title = next((t for c in page_chunks if (t := section_title(c.page_content))), None)
        if title is None:  # the header page of the statute has no §
            continue

        # the best chunk's text; a chunk holding only the heading falls back to the whole section
        best_text = section_body(kb.chunks[index].page_content) or " ".join(
            section_body(c.page_content) for c in page_chunks
        )
        citation = " ".join(best_text.split())
        sign, number, name = [*title.split(" ", 2), ""][:3]
        rows.append(
            {
                "source": source,
                "page": page,
                "law": f"{sign} {number} {abbreviations.get(source, '')}".strip(),
                "title": name,
                "citation": citation if len(citation) <= CITATION_CHARS else citation[: CITATION_CHARS - 1] + "…",
                "similarity": round(float(scores.chunk[index]), 4),
            }
        )
        if len(rows) == limit:
            break
    return rows


def sort_cases(cases: list[dict[str, Any]], by: Literal["similarity", "date"]) -> list[dict[str, Any]]:
    """Most similar first, or newest first (cases without a date last)."""
    if by == "date":
        return sorted(cases, key=lambda c: c["date"] or "", reverse=True)
    return sorted(cases, key=lambda c: -c["similarity"])


def context_chunks(kb: KnowledgeBase, cases: list[dict[str, Any]], laws: list[dict[str, Any]], limit: int) -> list[int]:
    """Chunk indexes handed to the assessment: matched sections and case notes in full, alternating by rank."""
    by_section: dict[tuple[str, int], list[int]] = {}
    by_case: dict[str, list[int]] = {}
    for i, chunk in enumerate(kb.chunks):
        meta = chunk.metadata
        by_section.setdefault((meta["source"], meta["page"]), []).append(i)
        by_case.setdefault(meta["source"], []).append(i)
    groups = []
    for rank in range(max(len(cases), len(laws))):
        if rank < len(laws):
            groups.append(by_section.get((laws[rank]["source"], laws[rank]["page"]), []))
        if rank < len(cases):
            groups.append(by_case.get(cases[rank]["source"], []))
    picked = list(dict.fromkeys(i for group in groups for i in group))
    return picked[:limit]
