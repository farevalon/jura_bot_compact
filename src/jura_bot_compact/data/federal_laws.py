"""German federal laws from gesetze-im-internet.de (official texts, not protected by copyright, § 5 UrhG).

1. `fetch_toc` downloads the site's table of contents (about 6,000 laws: title and link).
2. `search_laws` finds the laws matching a name or abbreviation; the user confirms one.
3. `download_law` fetches that law's XML (a zip) and `to_text` writes it like knowledge/agg.txt: a header page,
   then one page per § (or article), each starting with "§ n Title".
Only links on gesetze-im-internet.de with a plain folder name are fetched, with timeouts and a size limit.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import date

import requests

from jura_bot_compact.retrieval.knowledge_base import PAGE_SEPARATOR

BASE_URL = "https://www.gesetze-im-internet.de"
TOC_URL = f"{BASE_URL}/gii-toc.xml"
SLUG_RE = re.compile(r"^[a-z0-9_.-]{1,80}$")
LINK_RE = re.compile(r"^https?://www\.gesetze-im-internet\.de/([a-z0-9_.-]{1,80})/xml\.zip$")
NORM_RE = re.compile(r"^(§{1,2}|Art\.?|Artikel)\s*\d")
HEADERS = {"User-Agent": "jura-bot-compact (course project)"}
TIMEOUT = 30
MAX_ZIP_BYTES = 20 * 1024 * 1024
MAX_LAW_CHARS = 2_500_000  # about the size of the BGB; larger texts are refused (embedding time and cost)


@dataclass
class LawEntry:
    title: str
    slug: str  # the folder name on gesetze-im-internet.de, usually the abbreviation in lower case


@dataclass
class Law:
    slug: str
    title: str
    abbreviation: str
    status: str
    sections: list[tuple[str, str, str]] = field(default_factory=list)  # (number, title, text)
    source: str = ""  # where the text comes from; empty for gesetze-im-internet.de

    @property
    def file_name(self) -> str:
        return f"{self.slug}.txt"


def parse_toc(xml_text: str) -> list[LawEntry]:
    entries = []
    for item in ET.fromstring(xml_text).iter("item"):
        title, link = (item.findtext("title") or "").strip(), (item.findtext("link") or "").strip()
        if (match := LINK_RE.match(link)) and title:
            entries.append(LawEntry(" ".join(title.split()), match[1]))
    return entries


def fetch_toc(get=requests.get) -> list[LawEntry]:
    response = get(TOC_URL, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return parse_toc(response.content.decode("utf-8"))


def search_laws(query: str, entries: list[LawEntry], limit: int = 8) -> list[LawEntry]:
    """Exact abbreviation first, then titles containing every word of the query (shorter titles first)."""
    words = query.lower().split()
    if not words:
        return []
    slug = query.strip().lower().replace(" ", "_")
    exact = [e for e in entries if e.slug == slug]
    found = [e for e in entries if e not in exact and all(w in f"{e.title} {e.slug}".lower() for w in words)]
    return (exact + sorted(found, key=lambda e: len(e.title)))[:limit]


def _flatten(element: ET.Element) -> str:
    """Text of an XML element; list items (DT) and line breaks start new lines."""
    parts = [element.text or ""]
    for child in element:
        if child.tag in ("DT", "BR"):
            parts.append("\n")
        parts.append(_flatten(child))
        if child.tag == "DT":
            parts.append(" ")
        parts.append(child.tail or "")
    return "".join(parts)


def parse_law(slug: str, xml_text: str) -> Law:
    root = ET.fromstring(xml_text)
    norms = root.findall("norm")
    meta = norms[0].find("metadaten") if norms else None
    abbreviation = (meta.findtext("jurabk") if meta is not None else None) or slug.upper()
    title = (meta.findtext("langue") if meta is not None else None) or abbreviation
    status = ""
    for item in meta.findall("standangabe") if meta is not None else []:
        if item.findtext("standtyp") == "Stand":
            status = (item.findtext("standkommentar") or "").strip()
    law = Law(slug, " ".join(title.split()), abbreviation.strip(), status)
    for norm in norms:
        number = " ".join((norm.findtext("metadaten/enbez") or "").split())
        content = norm.find("textdaten/text/Content")
        if not NORM_RE.match(number) or content is None:
            continue
        paragraphs = []
        for paragraph in content.iter("P"):
            lines = (" ".join(line.split()) for line in _flatten(paragraph).splitlines())
            paragraphs.append("\n".join(line for line in lines if line))
        heading = " ".join((norm.findtext("metadaten/titel") or "").split())
        law.sections.append((number, heading, "\n".join(p for p in paragraphs if p)))
    return law


def download_law(slug: str, get=requests.get) -> Law:
    """Download and parse one law; raises ValueError for an unknown folder name or a too large file."""
    if not SLUG_RE.match(slug):
        raise ValueError("invalid law identifier")
    response = get(f"{BASE_URL}/{slug}/xml.zip", headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    if len(response.content) > MAX_ZIP_BYTES:
        raise ValueError("this law is too large to add")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".xml")]
        if not names:
            raise ValueError("the download contains no XML file")
        xml_text = archive.read(names[0]).decode("utf-8")
    law = parse_law(slug, xml_text)
    if not law.sections:
        raise ValueError("no sections found in this law")
    if sum(len(text) for _, _, text in law.sections) > MAX_LAW_CHARS:
        raise ValueError(f"{law.abbreviation} is too large to add (more than {MAX_LAW_CHARS:,} characters)")
    return law


def to_text(law: Law, today: date | None = None) -> str:
    """The law in the knowledge-base format: a header page, then one page per section."""
    header = (
        f"{law.title} ({law.abbreviation})\n\nQuelle: {law.source or f'{BASE_URL}/{law.slug}/xml.zip'}\n"
        f"Stand: {law.status or 'unbekannt'}\nHeruntergeladen: {(today or date.today()).isoformat()}"
    )
    pages = [header] + [f"{number} {heading}".strip() + f"\n\n{text}" for number, heading, text in law.sections]
    return f"\n{PAGE_SEPARATOR}\n".join(pages) + "\n"
