"""The Chroma vector store: same rankings as the in-memory store, incremental updates, the Settings switch."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from jura_bot_compact.assessment.matching import score_chunks
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.embedding_cache import EmbeddingCache
from jura_bot_compact.retrieval.search import search
from jura_bot_compact.retrieval.vector_store import ChromaStore, chunk_id, collection_name
from tests.conftest import FakeEmbeddings
from tests.test_app import APP_TIMEOUT, MAIN, fakes, isolated, open_settings  # noqa: F401

CORPUS = {"agg.txt", "c001.txt", "c002.txt", "c003.txt"}  # the slice `isolated` keeps


@pytest.fixture
def folder(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in CORPUS | {"manifest.json"}:
        (docs / name).write_bytes((kbm.KNOWLEDGE_DIR / name).read_bytes())
    return docs


def build(folder, store=None, cache=None, embeddings=None):
    embeddings = embeddings or FakeEmbeddings()
    return kbm.build_knowledge_base(embeddings.embed_documents, (folder,), cache=cache, store=store)


def test_chroma_ranks_like_the_in_memory_store(folder, tmp_path):
    memory = build(folder)
    chroma = build(folder, ChromaStore(tmp_path / "chroma", "openai/text-embedding-3-small"))
    assert chroma.vectors.size == 0 and chroma.store.count() == len({chunk_id(c) for c in chroma.chunks})
    assert [c.page_content for c in chroma.chunks] == [c.page_content for c in memory.chunks]
    query = FakeEmbeddings().embed_query("Benachteiligung wegen des Alters bei einer Bewerbung")
    allowed = memory.matching()
    assert chroma.dense_ranking(query, allowed, limit=10)[:5] == memory.dense_ranking(query, allowed, limit=10)[:5]
    statutes = memory.matching(doc_type="statute")  # the metadata filter reaches Chroma
    assert set(chroma.dense_ranking(query, statutes, limit=10)) <= set(statutes)
    a = score_chunks(memory, "Alter Bewerbung Absage", FakeEmbeddings()).chunk
    b = score_chunks(chroma, "Alter Bewerbung Absage", FakeEmbeddings()).chunk
    best = np.argsort(-a)[:5]
    assert np.allclose(a[best], b[best], atol=1e-4)  # the best matches score the same
    hits = search(chroma, "Alter Bewerbung", FakeEmbeddings(), strategy="dense", top_k=3).hits
    assert hits and all(h.index < len(chroma.chunks) for h in hits)


def test_chroma_persists_and_embeds_only_new_or_changed_chunks(folder, tmp_path):
    embeddings = FakeEmbeddings()
    build(folder, ChromaStore(tmp_path / "chroma", "m"), embeddings=embeddings)
    calls = embeddings.calls
    again = build(folder, ChromaStore(tmp_path / "chroma", "m"), embeddings=embeddings)  # read back from disk
    assert embeddings.calls == calls and len(again.chunks) > 0
    (folder / "c001.txt").write_text("Ein ganz neuer Text über eine Kündigung.", encoding="utf-8")
    store = ChromaStore(tmp_path / "chroma", "m")
    kb = build(folder, store, embeddings=embeddings)
    assert embeddings.calls == calls + 1  # only the changed document
    stored = store.collection.get(where={"source": "c001.txt"}, include=[])["ids"]
    assert stored == [chunk_id(c) for c in kb.chunks if c.metadata["source"] == "c001.txt"]  # stale chunks gone
    kb.remove({"c002.txt"})
    assert store.collection.get(where={"source": "c002.txt"}, include=[])["ids"] == []


def test_switching_to_chroma_reuses_the_vector_cache(folder, tmp_path):
    embeddings = FakeEmbeddings()
    build(folder, cache=EmbeddingCache(tmp_path / "cache", "m"), embeddings=embeddings)
    calls = embeddings.calls
    build(folder, ChromaStore(tmp_path / "chroma", "m"), EmbeddingCache(tmp_path / "cache", "m"), embeddings)
    assert embeddings.calls == calls


def test_subset_only_sees_its_documents(folder, tmp_path):
    kb = build(folder, ChromaStore(tmp_path / "chroma", "m"))
    part = kb.subset({"c001.txt"})
    query = FakeEmbeddings().embed_query("Benachteiligung")
    ranked = part.dense_ranking(query, part.matching(), limit=50)
    assert ranked and {part.chunks[i].metadata["source"] for i in ranked} == {"c001.txt"}
    assert part.store is kb.store and part.vectors.size == 0


def test_collection_names_are_valid():
    assert collection_name("openai/text-embedding-3-small") == "kb_openai_text-embedding-3-small"
    assert collection_name("x") == "kb_x"


def test_chroma_is_the_default_and_numpy_can_be_chosen(monkeypatch, tmp_path):
    fakes(monkeypatch, [])
    at = open_settings(AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT).run(), "knowledge")
    assert any("Chroma (on disk)" in c.value and "vectors in the collection" in c.value for c in at.caption)
    assert (tmp_path / "chroma").exists()
    at.segmented_control(key="vector_store_label").set_value("In memory (NumPy)").run()
    assert not at.exception
    assert any("In memory (NumPy)" in c.value and "vectors in the collection" not in c.value for c in at.caption)
