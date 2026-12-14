from langchain_core.messages import AIMessage

from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.evaluation import evaluate, score_question
from jura_bot_compact.retrieval.search import rrf, search, translate_query
from tests.conftest import FakeToolModel


def test_chunks_keep_page_and_metadata(kb):
    sources = {s["document"]: s for s in kb.sources}
    assert sources["kleintierg.txt"]["pages"] == 3
    assert sources["kleintierg.txt"]["type"] == "statute"
    assert sources["lease_agreement.txt"]["language"] == "en"
    assert all(len(c.page_content) <= kbm.CHUNK_SIZE for c in kb.chunks)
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
    judgments = kb.matching(doc_type="judgment")
    assert judgments
    assert {kb.chunks[i].metadata["source"] for i in judgments} == {"urteil_lg_musterstadt.txt"}
    assert {kb.chunks[i].metadata["language"] for i in kb.matching(language="en")} == {"en"}


def test_rrf_rewards_agreement():
    hits = rrf({"a": [1, 2, 3], "b": [2, 1, 4]})
    assert {hits[0].index, hits[1].index} == {1, 2}
    assert hits[-1].index in (3, 4)
    assert hits[0].ranks.keys() == {"a", "b"}


def test_hybrid_search_finds_gold_page(kb, embeddings):
    trace = search(kb, "Meerschweinchen ohne Zustimmung des Vermieters halten", embeddings, strategy="hybrid")
    top = kb.chunks[trace.hits[0].index].metadata
    assert (top["source"], top["page"]) == ("kleintierg.txt", 2)
    assert trace.variants == ["Meerschweinchen ohne Zustimmung des Vermieters halten"]


def test_keyword_strategy_does_not_embed(kb, embeddings):
    embeddings.calls = 0
    search(kb, "notice period", embeddings, strategy="keyword")
    assert embeddings.calls == 0


def test_filter_without_matches_returns_no_hits(kb, embeddings):
    kb_empty = kbm.KnowledgeBase()
    assert search(kb_empty, "x", embeddings).hits == []


def test_query_translation_adds_variants():
    llm = FakeToolModel(
        responses=[AIMessage("notice period lease\nKündigungsfrist Mietvertrag\n\nnotice period lease")]
    )
    variants = translate_query("When can I end the lease?", llm)
    assert variants == ["When can I end the lease?", "notice period lease", "Kündigungsfrist Mietvertrag"]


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


def test_score_question():
    assert score_question([("a", 1), ("b", 2)], [("b", 2)]) == (1.0, 0.5, 1.0)
    assert score_question([("a", 1)], [("b", 2)]) == (0.0, 0.0, 0.0)


def test_evaluation_compares_strategies(kb, embeddings):
    questions = kbm.load_manifest()["questions"]
    rows = evaluate(kb, questions, embeddings)
    assert [r["strategy"] for r in rows] == ["dense", "keyword", "hybrid"]
    assert all(0 <= r["mrr"] <= 1 for r in rows)
    assert rows[2]["hit_rate@5"] >= 0.5
