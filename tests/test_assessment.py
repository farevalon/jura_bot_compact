"""Case notes, similarity matching, sessions and incremental knowledge-base updates."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from jura_bot_compact.assessment import cases, matching, sessions
from jura_bot_compact.chat.agent import run_agent
from jura_bot_compact.chat.tools import ToolContext
from jura_bot_compact.core.config import KNOWLEDGE_DIR
from jura_bot_compact.retrieval import knowledge_base as kbm
from tests.conftest import FakeEmbeddings, FakeToolModel

YOUNG_TEAM = "52-year-old applicant rejected, job advertisement young dynamic team, career starters, accounts clerk"


# ---------- case notes ----------
def test_parse_shipped_case_note():
    note = cases.parse_case_note("c001.txt", (KNOWLEDGE_DIR / "c001.txt").read_text(encoding="utf-8"))
    assert note.number == "ADB-2025-001"
    assert note.title.startswith("Rejection of a 52-year-old applicant")
    assert note.facts.startswith("In an online job advertisement")
    assert note.assessment.startswith("1. As an applicant")
    assert note.result.startswith("The claim is well founded")
    assert note.date == date(2025, 2, 24)  # the last date in the facts
    assert not note.added


def test_parse_free_form_case_note():
    note = cases.parse_case_note("my_case.txt", "Dismissal after coming out\nOn 03.04.2026 my boss said ...", True)
    assert (note.number, note.title, note.date, note.added) == (
        "my_case",
        "Dismissal after coming out",
        date(2026, 4, 3),
        True,
    )
    assert note.facts.startswith("On 03.04.2026") and note.result == ""


def test_case_date_formats_and_first_sentence():
    assert cases.case_date("on 2026-13-40 and 2025-01-02") == date(2025, 1, 2)  # invalid dates are skipped
    assert cases.case_date("no date") is None
    assert cases.first_sentence("One. Two.") == "One."
    assert cases.first_sentence("x" * 200, limit=10).endswith("…")


def test_load_case_notes_reads_all_shipped_cases():
    notes = cases.load_case_notes((KNOWLEDGE_DIR,))
    assert len(notes) == 100
    assert all(n.date for n in notes.values())


# ---------- matching ----------
@pytest.fixture(scope="module")
def notes():
    return cases.load_case_notes((KNOWLEDGE_DIR,))


def test_semantic_matching_finds_the_similar_case(kb, notes):
    scores = matching.score_chunks(kb, YOUNG_TEAM, FakeEmbeddings(), "semantic")
    assert scores.variants == [YOUNG_TEAM]
    found = matching.match_cases(kb, scores, notes, 5)
    assert found[0]["source"] == "c001.txt"
    assert found[0]["case"] == "ADB-2025-001" and found[0]["question"] and found[0]["assessment"]
    assert all(0 <= c["similarity"] <= 1 for c in found)
    assert [c["similarity"] for c in found] == sorted((c["similarity"] for c in found), reverse=True)


def test_keyword_matching_is_relative_to_the_best(kb, notes):
    scores = matching.score_chunks(kb, "Entschädigung Schadensersatz", FakeEmbeddings(), "keyword")
    assert scores.chunk.max() == pytest.approx(1.0)
    laws = matching.match_laws(kb, scores, 3)
    assert laws[0]["law"] == "§ 15 AGG" and laws[0]["title"] == "Entschädigung und Schadensersatz"
    assert all(law["page"] > 1 and law["citation"] for law in laws)  # the header page is never a section


def test_query_translation_variants_are_used(kb):
    translator = FakeToolModel(responses=[AIMessage("Altersgrenze Stellenanzeige\nage limit job ad")])
    scores = matching.score_chunks(kb, "age limit", FakeEmbeddings(), "semantic", translator)
    assert scores.variants[0] == "age limit" and len(scores.variants) == 3


def test_sort_cases_by_date():
    rows = [
        {"date": "2025-01-01", "similarity": 0.9},
        {"date": None, "similarity": 0.1},
        {"date": "2026-01-01", "similarity": 0.5},
    ]
    assert [r["date"] for r in matching.sort_cases(rows, "date")] == ["2026-01-01", "2025-01-01", None]
    assert [r["similarity"] for r in matching.sort_cases(rows, "similarity")] == [0.9, 0.5, 0.1]


def test_context_chunks_alternate_sections_and_cases(kb):
    laws = [{"source": "agg.txt", "page": 16}, {"source": "agg.txt", "page": 23}]
    found = [{"source": "c001.txt"}, {"source": "c002.txt"}]
    picked = matching.context_chunks(kb, found, laws, limit=100)
    sources = [kb.chunks[i].metadata["source"] for i in picked]
    assert sources[0] == "agg.txt" and "c001.txt" in sources and "c002.txt" in sources
    assert len(picked) == len(set(picked))
    assert len(matching.context_chunks(kb, found, laws, limit=3)) == 3


def test_agent_gets_the_context_as_numbered_sources(kb, embeddings, settings, monkeypatch):
    seen = []
    original = FakeToolModel.invoke
    monkeypatch.setattr(FakeToolModel, "invoke", lambda self, msgs, *a, **k: seen.append(msgs) or original(self, msgs))
    llm = FakeToolModel(responses=[AIMessage("Assessment [1] [2].")])
    ctx = ToolContext(kb, embeddings, settings)
    picked = matching.context_chunks(kb, [{"source": "c001.txt"}], [], limit=2)
    result = run_agent("My case", [], llm, ctx, context=picked)
    question = next(m for m in seen[0] if isinstance(m, HumanMessage)).content
    assert question.startswith("My case") and '<passage id="1"' in question and '<passage id="2"' in question
    assert [s["number"] for s in result.sources] == [1, 2]


# ---------- sessions ----------
def test_sessions_round_trip(tmp_path):
    first, second = sessions.new_session(), sessions.new_session()
    first["query"], first["title"] = "case one", sessions.title_for("case one")
    path = sessions.save_session(first, tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(first["updated"], "2000-01-01T00:00:00"), "utf-8")
    sessions.save_session(second, tmp_path)  # the clock can repeat within a few ms, so `first` is made older
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    loaded = sessions.load_sessions(tmp_path)
    assert list(loaded) == [second["id"], first["id"]]  # most recently updated first
    assert loaded[first["id"]]["query"] == "case one"
    sessions.delete_session(first["id"], tmp_path)
    assert list(sessions.load_sessions(tmp_path)) == [second["id"]]
    assert sessions.load_sessions(tmp_path / "missing") == {}


def test_session_ids_cannot_escape_the_folder(tmp_path):
    with pytest.raises(ValueError):
        sessions.delete_session("../../etc/passwd", tmp_path)
    assert sessions.title_for("a " * 50, limit=10).endswith("…")


# ---------- knowledge base updates ----------
def test_add_and_remove_documents(tmp_path):
    folder = tmp_path / "uploads"
    embeddings = FakeEmbeddings()
    kb = kbm.build_knowledge_base(embeddings.embed_documents, folders=(tmp_path / "none",))
    assert not kb.chunks
    path = kbm.save_upload("my case.txt", b"Dismissal after coming out\nOn 03.04.2026 ...", "case", folder)
    n = kbm.add_files(kb, [(path, "case", None)], embeddings.embed_documents)
    assert n == len(kb.chunks) > 0 and kb.chunks[0].metadata["source"] == "my_case.txt"
    assert cases.load_case_notes((folder,))["my_case.txt"].title == "Dismissal after coming out"
    kbm.remove_upload("my_case.txt", folder)
    kb.remove({"my_case.txt"})
    assert not kb.chunks and kb.bm25 is None and not (folder / "my_case.txt").exists()
    assert kbm.load_manifest(folder)["documents"] == []


def test_sessions_are_searched_by_every_word():
    first = {**sessions.new_session(), "title": "Age limit", "query": "A job ad asked for 25 to 35"}
    second = {**sessions.new_session(), "title": "Flat", "query": "Vermieter",
              "messages": [{"role": "assistant", "content": "Indiz nach § 22 AGG", "model": "m"}]}  # fmt: skip
    found = sessions.search_sessions({first["id"]: first, second["id"]: second}, "agg  INDIZ")
    assert list(found) == [second["id"]]
    assert len(sessions.search_sessions({first["id"]: first}, "")) == 1
    assert sessions.has_assessment(second) and not sessions.has_assessment(first)
