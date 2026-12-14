"""NRW laws from recht.nrw.de: the HTML parser and the download guard (fake HTTP, no network)."""

import pytest

from jura_bot_compact.data import federal_laws, nrw_laws

PAGE = """<html><body>
<h1 class="font-size-h1-small">Gesetz zur Vermeidung von Diskriminierung
  <span class="title-additions">(Landesantidiskriminierungsgesetz - LADG NRW)</span></h1>
<div class="full-quote-content">Landesantidiskriminierungsgesetz vom 21. Juli 2026</div>
<div class="full-quote-content">Landesantidiskriminierungsgesetz vom 21. Juli 2026</div>
<div class="field field--field_text"><p>Inhaltsübersicht</p><p>§ 1 Ziele</p></div>
<div class="paragraph-header"><h2><span class="field field--field_num">Abschnitt 1</span>
  <span class="field field--field_headline">Allgemeiner Teil</span></h2></div>
<div class="paragraph-header"><h3><span class="field field--field_num">§ 1</span>
  <span class="field field--field_headline">Ziele</span></h3></div>
<div class="footnote-container"><div class="field field--field_footnote_description"><p>Fußnote</p></div></div>
<div class="field field--field_text"><div class="tex2jax_process">
  <p>(1) Ziel ist es,<br>Diskriminierung zu verhindern.</p>
  <dl><dt>1.</dt><dd>bei Behörden &amp; Ämtern,</dd></dl></div></div>
<div class="paragraph-header"><h3><span class="field field--field_num">§ 2</span>
  <span class="field field--field_headline">(weggefallen)</span></h3></div>
<div class="paragraph-header"><h3><span class="field field--field_num">§ 3</span>
  <span class="field field--field_headline">Begriffe</span></h3></div>
<div class="field field--field_text"><p>Text von § 3.</p></div>
</body></html>"""
URL = "https://recht.nrw.de/lrgv/gesetz/01102026-landesantidiskriminierungsgesetz-ladg-nrw/"


class FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        pass


def test_parse_page_reads_sections_without_footnotes_or_headings():
    law = nrw_laws.parse_page(PAGE, "ladg_nrw", "LADG NRW")
    assert law.title == "Gesetz zur Vermeidung von Diskriminierung"
    assert law.status == "Landesantidiskriminierungsgesetz vom 21. Juli 2026"  # shown twice, kept once
    assert [(n, h) for n, h, _ in law.sections] == [("§ 1", "Ziele"), ("§ 3", "Begriffe")]  # § 2 was repealed
    text = law.sections[0][2]
    assert text.splitlines() == ["(1) Ziel ist es,", "Diskriminierung zu verhindern.", "1.", "bei Behörden & Ämtern,"]
    assert "Fußnote" not in text and "Inhaltsübersicht" not in text


def test_download_writes_the_shared_format():
    law = nrw_laws.download_law(URL, "ladg_nrw", "LADG NRW", get=lambda *a, **k: FakeResponse(PAGE.encode()))
    text = federal_laws.to_text(law)
    assert text.startswith("Gesetz zur Vermeidung von Diskriminierung (LADG NRW)\n\nQuelle: " + URL)
    assert "<!-- page -->\n§ 3 Begriffe\n\nText von § 3." in text


def test_download_refuses_other_sites_and_empty_pages():
    with pytest.raises(ValueError, match=r"recht\.nrw\.de"):
        nrw_laws.download_law("https://example.com/lrgv/gesetz/x", "x", "X", get=None)
    with pytest.raises(ValueError, match="no sections"):
        nrw_laws.download_law(URL, "x", "X", get=lambda *a, **k: FakeResponse(b"<html></html>"))
