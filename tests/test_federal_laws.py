"""Adding a German federal law: table of contents, search, XML parsing and download (no network)."""

import io
import zipfile

import pytest

from jura_bot_compact.data import federal_laws as fl
from jura_bot_compact.retrieval.knowledge_base import PAGE_SEPARATOR, chunk_document

TOC = """<?xml version="1.0" encoding="UTF-8" ?><items>
<item><title>Allgemeines Gleichbehandlungsgesetz</title><link>http://www.gesetze-im-internet.de/agg/xml.zip</link></item>
<item><title>Arbeitsgerichtsgesetz</title><link>http://www.gesetze-im-internet.de/arbgg/xml.zip</link></item>
<item><title>Flaggenrechtsverordnung</title><link>http://www.gesetze-im-internet.de/flrv/xml.zip</link></item>
<item><title>Elsewhere</title><link>https://example.com/evil/xml.zip</link></item>
</items>"""

LAW = """<?xml version="1.0" encoding="UTF-8" ?><dokumente>
<norm><metadaten><jurabk>ArbGG</jurabk><langue>Arbeitsgerichtsgesetz</langue>
<standangabe><standtyp>Stand</standtyp><standkommentar>zuletzt geändert 2026</standkommentar></standangabe>
</metadaten></norm>
<norm><metadaten><jurabk>ArbGG</jurabk><gliederungsbez>Erster Teil</gliederungsbez></metadaten></norm>
<norm><metadaten><jurabk>ArbGG</jurabk><enbez>§ 2</enbez><titel>Zuständigkeit im Urteilsverfahren</titel></metadaten>
<textdaten><text><Content><P>(1) Die Gerichte sind zuständig für <DL>
<DT>1.</DT><DD><LA>Streitigkeiten aus Tarifverträgen;</LA></DD>
<DT>2.</DT><DD><LA>Streitigkeiten aus unerlaubten Handlungen.</LA></DD></DL></P></Content></text></textdaten></norm>
<norm><metadaten><jurabk>ArbGG</jurabk><enbez>§ 61b</enbez><titel>Klage wegen Benachteiligung</titel></metadaten>
<textdaten><text><Content><P>(1) Eine Klage auf Entschädigung nach § 15 AGG muss innerhalb von drei Monaten
erhoben werden.</P></Content></text></textdaten></norm>
<norm><metadaten><jurabk>ArbGG</jurabk><enbez>Anlage 1</enbez></metadaten>
<textdaten><text><Content><P>Tabelle</P></Content></text></textdaten></norm>
</dokumente>"""


def test_toc_keeps_only_official_links():
    entries = fl.parse_toc(TOC)
    assert [e.slug for e in entries] == ["agg", "arbgg", "flrv"]


def test_search_laws_by_abbreviation_and_title():
    entries = fl.parse_toc(TOC)
    assert fl.search_laws("ArbGG", entries)[0].slug == "arbgg"
    assert fl.search_laws("agg", entries)[0].slug == "agg"  # the exact abbreviation before "Flaggen..."
    assert [e.slug for e in fl.search_laws("gleichbehandlung", entries)] == ["agg"]
    assert fl.search_laws("   ", entries) == []


def test_parse_law_and_write_knowledge_base_text():
    law = fl.parse_law("arbgg", LAW)
    assert (law.title, law.abbreviation, law.status) == ("Arbeitsgerichtsgesetz", "ArbGG", "zuletzt geändert 2026")
    assert [number for number, _, _ in law.sections] == ["§ 2", "§ 61b"]  # no structure entries or annexes
    assert "\n1. Streitigkeiten aus Tarifverträgen;" in law.sections[0][2]
    pages = fl.to_text(law).split(PAGE_SEPARATOR)
    assert pages[0].startswith("Arbeitsgerichtsgesetz (ArbGG)")
    assert pages[2].strip().startswith("§ 61b Klage wegen Benachteiligung")
    chunks = chunk_document(law.file_name, pages, "statute")
    assert chunks[-1].metadata == {"source": "arbgg.txt", "page": 3, "doc_type": "statute", "language": "de"}


class FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        pass


def zipped(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BJNR0001.xml", text)
    return buffer.getvalue()


def test_download_law_with_a_fake_server():
    urls = []

    def get(url, **kwargs):
        urls.append(url)
        return FakeResponse(zipped(LAW))

    law = fl.download_law("arbgg", get=get)
    assert urls == ["https://www.gesetze-im-internet.de/arbgg/xml.zip"]
    assert law.file_name == "arbgg.txt" and len(law.sections) == 2
    toc = fl.fetch_toc(get=lambda url, **kwargs: FakeResponse(TOC.encode()))
    assert len(toc) == 3


def test_download_law_rejects_bad_input(monkeypatch):
    with pytest.raises(ValueError):
        fl.download_law("../etc", get=lambda *a, **k: None)
    with pytest.raises(ValueError, match="no sections"):
        fl.download_law("x", get=lambda *a, **k: FakeResponse(zipped("<dokumente/>")))
    monkeypatch.setattr(fl, "MAX_LAW_CHARS", 10)
    with pytest.raises(ValueError, match="too large"):
        fl.download_law("arbgg", get=lambda *a, **k: FakeResponse(zipped(LAW)))
