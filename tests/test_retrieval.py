from langchain_core.messages import AIMessage

from jura_bot_compact.evaluation import load_questions
from jura_bot_compact.evaluation.retrieval import evaluate, first_rank
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.search import rrf, search, translate_query
from tests.conftest import FakeToolModel


def test_chunks_keep_page_and_metadata(kb):
    sources = {s["document"]: s for s in kb.sources}
    assert len(sources) == 101  # the same corpus as jura_bot's agg_cases_v1
    assert sum(s["pages"] for s in sources.values()) == 343
    assert sources["agg.txt"]["pages"] == 43  # header + one page per §
    assert sources["agg.txt"]["type"] == "statute" and sources["agg.txt"]["language"] == "de"
    assert sources["c001.txt"]["type"] == "case" and sources["c001.txt"]["language"] == "en"
    assert all(len(c.page_content) <= kbm.CHUNK_SIZE + 105 for c in kb.chunks)  # + the carried § heading
    assert kb.vectors.shape[0] == len(kb.chunks)


def test_long_page_is_split_at_legal_boundaries():
    text = "\n".join(f"§ {i} Regel\nDer Mieter darf {i} Tiere halten. " + "Text " * 30 for i in range(1, 8))
    chunks = kbm.chunk_document("x.txt", [text], "statute")
    assert len(chunks) > 1
    assert all(c.metadata["page"] == 1 for c in chunks)
    assert chunks[1].page_content.startswith("§")


def test_language_detection():
    assert kbm.detect_language("Der Mieter darf die Tiere nicht ohne Zustimmung halten und das ist so.") == "de"
    assert kbm.detect_language("The tenant may keep one cat at the property.") == "en"


def test_metadata_filters(kb):
    statute = kb.matching(doc_type="statute")
    assert statute
    assert {kb.chunks[i].metadata["source"] for i in statute} == {"agg.txt"}
    assert len({kb.chunks[i].metadata["source"] for i in kb.matching(doc_type="case")}) == 100
    assert {kb.chunks[i].metadata["language"] for i in kb.matching(language="en")} == {"en"}


def test_rrf_rewards_agreement():
    hits = rrf({"a": [1, 2, 3], "b": [2, 1, 4]})
    assert {hits[0].index, hits[1].index} == {1, 2}
    assert hits[-1].index in (3, 4)
    assert hits[0].ranks.keys() == {"a", "b"}


def test_hybrid_search_finds_gold_page(kb, embeddings):
    question = "Beweislast Indizien Benachteiligung vermuten"
    trace = search(kb, question, embeddings, strategy="hybrid")
    top = kb.chunks[trace.hits[0].index].metadata
    assert (top["source"], top["page"]) == ("agg.txt", 23)  # § 22 AGG
    assert trace.variants == [question]


def test_statute_chunks_carry_their_section(kb):
    chunks = [c.page_content for c in kb.chunks if c.metadata["source"] == "agg.txt"]
    assert all(c.startswith(("§", "[§", "Allgemeines")) for c in chunks)
    assert any(c.startswith("[§ 20 Zulässige unterschiedliche Behandlung]") for c in chunks)  # a long §


def test_keyword_strategy_does_not_embed(kb, embeddings):
    embeddings.calls = 0
    search(kb, "notice period", embeddings, strategy="keyword")
    assert embeddings.calls == 0


def test_filter_without_matches_returns_no_hits(kb, embeddings):
    kb_empty = kbm.KnowledgeBase()
    assert search(kb_empty, "x", embeddings).hits == []


def test_query_translation_adds_variants():
    llm = FakeToolModel(
        responses=[
            AIMessage("age discrimination job ad\nBenachteiligung wegen des Alters\n\nage discrimination job ad")
        ]
    )
    variants = translate_query("Can a job ad ask for young people?", llm)
    assert variants == [
        "Can a job ad ask for young people?",
        "age discrimination job ad",
        "Benachteiligung wegen des Alters",
    ]


def test_query_translation_failure_keeps_question():
    class Broken(FakeToolModel):
        def invoke(self, *args, **kwargs):
            raise RuntimeError("network down")

    assert translate_query("Q?", Broken(responses=[])) == ["Q?"]


def test_upload_and_fingerprint(tmp_path, embeddings):
    before = kbm.fingerprint((tmp_path,))
    kbm.save_upload("../bad name.txt", b"The tenant pays rent.", "contract", folder=tmp_path)
    assert (tmp_path / "bad_name.txt").exists()
    assert kbm.fingerprint((tmp_path,)) != before
    kb = kbm.build_knowledge_base(embeddings.embed_documents, folders=(tmp_path,))
    assert kb.sources[0]["type"] == "contract"


def test_first_rank():
    assert first_rank([("a", 1), ("b", 2)], [("b", 2)]) == 2
    assert first_rank([("a", 1)], [("b", 2)]) is None


def test_question_sets_match_jura_bot():
    en, de = load_questions("en"), load_questions("de")
    assert len(en) == len(de) == 20
    assert [q["gold"] for q in en] == [q["gold"] for q in de]
    assert {q["outcome"] for q in en} == {"claim_succeeds", "claim_fails", "partly", "undecidable"}
    files = {p.name for p in kbm.KNOWLEDGE_DIR.glob("*.txt")}
    assert all(g["file"] in files for q in en for g in q["gold"])


def test_evaluation_compares_strategies(kb, embeddings):
    rows = evaluate(kb, load_questions("en"), embeddings)
    assert [r["strategy"] for r in rows] == ["dense", "keyword", "hybrid"]
    assert all(0 <= r["mrr"] <= 1 and r["hit@1"] <= r["hit@5"] <= r["hit@10"] for r in rows)
    assert rows[2]["hit@10"] > 0  # keyword overlap alone finds some gold pages
