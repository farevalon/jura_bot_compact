"""Chunking variants (experiment E5) and per-question retrieval metrics (E4/E5), offline."""

from __future__ import annotations

import pytest

from jura_bot_compact.core.config import CHUNKINGS, KNOWLEDGE_DIR
from jura_bot_compact.evaluation import load_questions
from jura_bot_compact.evaluation.retrieval import evaluate, question_rows
from jura_bot_compact.retrieval import knowledge_base as kbm

PAGE = (
    "§ 1 Ziel des Gesetzes\nZiel des Gesetzes ist, Benachteiligungen zu verhindern. " * 3
    + "\n§ 2 Anwendungsbereich\n"
    + "Benachteiligungen sind unzulässig in Bezug auf den Zugang zur Erwerbstätigkeit. " * 30
)


def test_default_chunking_is_unchanged():
    assert kbm.split_page(PAGE) == kbm.SPLITTER.split_text(PAGE)
    assert kbm.split_page(PAGE, "current") == kbm.SPLITTER.split_text(PAGE)


@pytest.mark.parametrize("name", list(CHUNKINGS))
def test_every_variant_keeps_the_text_within_its_size(name):
    _, size, _ = CHUNKINGS[name]
    parts = kbm.split_page(PAGE, name)
    assert parts and all(len(p) <= size for p in parts)
    assert "Anwendungsbereich" in " ".join(parts)


def test_section_and_page_modes():
    sections = kbm.split_page(PAGE, "section")
    assert sections[0].startswith("§ 1") and not any("§ 1" in p and "§ 2" in p for p in sections)
    assert kbm.split_page("Short page.", "page") == ["Short page."]
    chunks = kbm.chunk_document("agg.txt", [PAGE], "statute", "de", chunking="section")
    assert chunks[-1].page_content.startswith("[§ 2 Anwendungsbereich]")  # a continued section names its §


def test_question_rows_are_per_question_and_add_up(kb, embeddings):
    questions = load_questions("en")[:4]
    rows = question_rows(kb, questions, embeddings, "keyword")
    assert [r["id"] for r in rows] == [q["id"] for q in questions if q["gold"]]
    assert all(r["contexts"] and set(r) >= {"hit@1", "hit@5", "hit@10", "mrr", "recall@10"} for r in rows)
    [summary] = evaluate(kb, questions, embeddings, ["keyword"])
    assert summary["hit@10"] == round(sum(r["hit@10"] for r in rows) / len(rows), 3)


def test_a_chunking_variant_builds_the_same_documents(embeddings):
    folders = (KNOWLEDGE_DIR,)
    current = kbm.build_knowledge_base(embeddings.embed_documents, folders)
    pages = kbm.build_knowledge_base(embeddings.embed_documents, folders, chunking="page")
    assert len(pages.chunks) < len(current.chunks)
    assert {c.metadata["source"] for c in pages.chunks} == {c.metadata["source"] for c in current.chunks}
