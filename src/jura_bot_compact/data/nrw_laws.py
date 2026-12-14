"""Laws of North Rhine-Westphalia from recht.nrw.de (official texts, not protected by copyright, § 5 UrhG).

recht.nrw.de has no XML export. Its pages of consolidated laws mark every section with three fields:
`field--field_num` ("§ 4"), `field--field_headline` (the title) and `field--field_text` (the text). Footnotes
are in other fields and are skipped, and so are structure headings such as "Abschnitt 1". `parse_page` turns a
page into a `federal_laws.Law`, so `federal_laws.to_text` writes it like the federal laws.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

import requests

from jura_bot_compact.data.federal_laws import HEADERS, TIMEOUT, Law

PAGE_RE = re.compile(r"^https://recht\.nrw\.de/lrgv/gesetz/[a-z0-9-]{1,150}/?$")
MAX_PAGE_BYTES = 10 * 1024 * 1024
BREAKS = {"p", "br", "li", "dt", "tr", "div", "h1", "h2", "h3", "h4"}
VOID = {"area", "br", "col", "hr", "img", "input", "link", "meta", "source", "wbr"}  # tags without an end tag


class _LawPage(HTMLParser):
    """Collects the title, the full citation and (number, heading, text) for every § of a recht.nrw.de page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[tuple[str, list[str], list[str]]] = []
        self.title: list[str] = []
        self.citation: list[str] = []
        self._field: str | None = None  # "num", "headline", "text", "title", "citation" while inside one
        self._depth = 0  # open tags inside the current field
        self._in_h1 = self._in_title_addition = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = dict(attrs).get("class") or ""
        if self._field:
            self._depth += tag not in VOID
            if tag in BREAKS and self._field == "text":
                self._buffer().append("\n")
            if tag == "dd" and self._field == "text":
                self._buffer().append(" ")
            return
        if tag == "h1":
            self._in_h1 = True
        elif self._in_h1 and "title-additions" in classes:
            self._in_title_addition = True
        if "field--field_num" in classes:
            self.sections.append(("", [], []))
            self._field = "num"
        elif "field--field_headline" in classes and self.sections:
            self._field = "headline"
        elif "field--field_text" in classes and self.sections and self.sections[-1][0].startswith("§"):
            self._field = "text"
        elif "full-quote-content" in classes.split() and not self.citation:  # the page shows it twice
            self._field = "citation"
        if self._field:
            self._depth = 0

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if self._field:
            if self._depth == 0:
                self._field = None
            else:
                self._depth -= 1
                if tag in BREAKS and self._field == "text":
                    self._buffer().append("\n")
            return
        if tag == "h1":
            self._in_h1 = False
        elif tag == "span":
            self._in_title_addition = False

    def handle_data(self, data: str) -> None:
        if self._field == "num":
            number, heading, text = self.sections[-1]
            self.sections[-1] = (number + data, heading, text)
        elif self._field in ("headline", "text", "citation"):
            self._buffer().append(data)
        elif self._in_h1 and not self._in_title_addition:
            self.title.append(data)

    def _buffer(self) -> list[str]:
        if self._field == "headline":
            return self.sections[-1][1]
        if self._field == "citation":
            return self.citation
        return self.sections[-1][2]


def _clean(text: str) -> str:
    lines = (" ".join(line.split()) for line in html.unescape(text).splitlines())
    return "\n".join(line for line in lines if line)


def parse_page(page: str, slug: str, abbreviation: str) -> Law:
    """Parse a recht.nrw.de law page; raises ValueError when it has no sections."""
    parser = _LawPage()
    parser.feed(page)
    law = Law(slug, " ".join("".join(parser.title).split()), abbreviation, " ".join("".join(parser.citation).split()))
    for number, heading, text in parser.sections:
        number = " ".join(number.split())
        if number.startswith("§") and (body := _clean("".join(text))):
            law.sections.append((number, " ".join("".join(heading).split()), body))
    if not law.sections:
        raise ValueError("no sections found on this page")
    return law


def download_law(url: str, slug: str, abbreviation: str, get=requests.get) -> Law:
    """Fetch one consolidated law from recht.nrw.de (only URLs of that site's law pages)."""
    if not PAGE_RE.match(url):
        raise ValueError("not a law page on recht.nrw.de")
    response = get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    if len(response.content) > MAX_PAGE_BYTES:
        raise ValueError("this page is too large")
    law = parse_page(response.content.decode("utf-8"), slug, abbreviation)
    law.source = url
    return law
