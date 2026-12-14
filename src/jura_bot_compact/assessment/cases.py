"""Case notes: read their parts (number, title, facts, assessment, result, date) for the similar-cases list.

The shipped case notes follow jura_bot's format: three pages separated by PAGE_SEPARATOR, the header lines and
"Facts", then "Legal assessment", then "Result". Case notes the user adds (TXT or PDF, in the upload folder)
may have any layout: missing parts stay empty and the title is the first line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from jura_bot_compact.retrieval import knowledge_base as kbm

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
LONG_DATE_RE = re.compile(rf"\b(\d{{1,2}}) ({MONTHS}) (\d{{4}})\b")
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
GERMAN_DATE_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
SECTION_RE = re.compile(
    r"^\s*(Facts|Sachverhalt|Legal assessment|Rechtliche Würdigung|Result|Ergebnis)\s*$", re.I | re.M
)
PART_NAMES = {"facts": "facts", "sachverhalt": "facts", "legal assessment": "assessment"}
PART_NAMES |= {"rechtliche würdigung": "assessment", "result": "result", "ergebnis": "result"}


@dataclass
class CaseNote:
    source: str  # file name, e.g. "c001.txt"
    number: str  # e.g. "ADB-2025-001", else the file name without extension
    title: str  # one line: what the case is about (shown as the case's question)
    facts: str
    assessment: str
    result: str
    date: date | None
    added: bool  # True for a case note the user added (upload folder)


def first_sentence(text: str, limit: int = 160) -> str:
    sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return sentence if len(sentence) <= limit else sentence[: limit - 1] + "…"


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def case_date(text: str) -> date | None:
    """The last date written in the text (English "6 January 2025", ISO or German "06.01.2025")."""
    found: list[tuple[int, date]] = []
    for m in LONG_DATE_RE.finditer(text):
        found.append((m.start(), datetime.strptime(" ".join(m.groups()), "%d %B %Y").date()))
    for m in ISO_DATE_RE.finditer(text):
        if d := _safe_date(int(m[1]), int(m[2]), int(m[3])):
            found.append((m.start(), d))
    for m in GERMAN_DATE_RE.finditer(text):
        if d := _safe_date(int(m[3]), int(m[2]), int(m[1])):
            found.append((m.start(), d))
    return max(found)[1] if found else None


def parse_case_note(source: str, text: str, added: bool = False) -> CaseNote:
    text = text.replace("\r\n", "\n").replace(kbm.PAGE_SEPARATOR, "\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header = lines[0] if lines else ""
    shipped = header.startswith("Case note ")
    number = header.removeprefix("Case note ").split(" ")[0] if shipped else Path(source).stem
    title = (lines[1] if shipped and len(lines) > 1 else header) or Path(source).stem
    parts = {"facts": "", "assessment": "", "result": ""}
    marks = list(SECTION_RE.finditer(text))
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        parts[PART_NAMES[mark[1].lower()]] = text[mark.end() : end].strip()
    if not marks:  # free-form note: everything after the title line counts as facts
        parts["facts"] = text.split(header, 1)[-1].strip()
    return CaseNote(
        source=source,
        number=number,
        title=title[:160],
        facts=parts["facts"],
        assessment=parts["assessment"],
        result=parts["result"],
        date=case_date(parts["facts"] or text),
        added=added,
    )


def load_case_notes(folders: tuple[Path, ...] | None = None) -> dict[str, CaseNote]:
    """Every document of type "case" in the knowledge folders, by file name (original text, not masked)."""
    notes: dict[str, CaseNote] = {}
    for folder in folders or kbm.default_folders():
        if not folder.exists():
            continue
        added = folder == kbm.UPLOAD_DIR
        for path, doc_type, _ in kbm.knowledge_files(folder):
            if doc_type == "case":
                text = "\n".join(kbm.read_pages(path.name, path.read_bytes()))
                notes[path.name] = parse_case_note(path.name, text, added)
    return notes
