"""The laws shipped in knowledge/laws/ (written by scripts/fetch_laws.py) load as statutes with labels."""

from jura_bot_compact.assessment.matching import law_abbreviations
from jura_bot_compact.core.config import LAWS_DIR
from jura_bot_compact.retrieval import knowledge_base as kbm
from tests.conftest import FakeEmbeddings

EXPECTED = {
    "arbgg.txt": "ArbGG", "bgb.txt": "BGB", "sbgg.txt": "SBGG", "stgb.txt": "StGB", "stpo.txt": "StPO",
    "vwgo.txt": "VwGO", "vwvfg.txt": "VwVfG", "schulg_nrw.txt": "SchulG NRW", "ladg_nrw.txt": "LADG NRW",
}  # fmt: skip


def test_every_law_is_a_german_statute_with_sections():
    files = kbm.knowledge_files(LAWS_DIR)
    assert {p.name: (t, lang) for p, t, lang in files} == dict.fromkeys(EXPECTED, ("statute", "de"))
    for path, _, _ in files:
        pages = kbm.read_pages(path.name, path.read_bytes())
        assert len(pages) > 10, path.name
        assert all(kbm.SECTION_RE.match(page.strip()) for page in pages[1:]), path.name  # one § per page


def test_small_laws_get_their_abbreviation_as_label():
    small = [(LAWS_DIR / name, "statute", "de") for name in ("sbgg.txt", "ladg_nrw.txt")]
    kb = kbm.KnowledgeBase()
    kbm.add_files(kb, small, FakeEmbeddings().embed_documents)
    assert law_abbreviations(kb) == {"sbgg.txt": "SBGG", "ladg_nrw.txt": "LADG NRW"}


def test_laws_are_not_part_of_the_evaluation_corpus():
    assert not set(EXPECTED) & kbm.corpus_names()
    assert {"agg.txt", "c001.txt"} <= kbm.corpus_names()
    assert LAWS_DIR in kbm.default_folders() and LAWS_DIR in kbm.shipped_folders()
