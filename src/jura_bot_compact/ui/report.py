"""The session report: the case, the similar cases and laws, the assessment, the follow-ups and suggestions.

The report is written once as Markdown (`to_markdown`); `to_pdf` and `to_docx` render that Markdown with a small
line-based converter (headings, lists, bold), so the three formats always hold the same content. The copy
buttons use `cases_text`, `laws_text` and the answer text. Reports contain the session's texts, never settings
or keys.
"""

from __future__ import annotations

import io
import re
from datetime import date
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer

from jura_bot_compact.ui.i18n import t

FORMATS = {"pdf": ("PDF", "application/pdf"), "md": ("Markdown", "text/markdown"),
           "docx": ("Word", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}  # fmt: skip
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_LIST = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def _percent(value: float) -> str:
    return f"{value * 100:.0f}"


def cases_text(cases: list[dict[str, Any]], language: str) -> str:
    """The similar cases as a numbered Markdown list (case, question, date, similarity, assessment)."""
    lines = []
    for i, case in enumerate(cases, 1):
        when = f", {case['date']}" if case.get("date") else ""
        similarity = t("report_similarity", language, value=_percent(case["similarity"]))
        lines.append(f"{i}. **{case['case']}**: {case['question']}{when} ({similarity})")
        if case.get("assessment"):
            lines.append(f"   {case['assessment']}")
    return "\n".join(lines) or t("report_none", language)


def laws_text(laws: list[dict[str, Any]], language: str) -> str:
    """The relevant law sections as a numbered Markdown list (section, title, similarity, citation)."""
    lines = []
    for i, law in enumerate(laws, 1):
        title = f" {law['title']}" if law.get("title") else ""
        similarity = t("report_similarity", language, value=_percent(law["similarity"]))
        lines.append(f"{i}. **{law['law']}**{title} ({similarity})")
        if law.get("citation"):
            lines.append(f"   {law['citation']}")
    return "\n".join(lines) or t("report_none", language)


def _sources(message: dict[str, Any], language: str) -> list[str]:
    sources = message.get("sources") or []
    if not sources:
        return []
    items = [f"- [{s['number']}] {s['source']}, p. {s['page']}" for s in sources]
    return [f"**{t('report_sources', language)}**", "", *items, ""]


def to_markdown(session: dict[str, Any], language: str, today: date | None = None) -> str:
    """The whole report as Markdown, in the interface language."""
    messages = session.get("messages", [])
    answers = [m for m in messages if m["role"] == "assistant"]
    model = next((m["model"] for m in answers if m.get("model")), "-")
    created = (today or date.today()).isoformat()
    out = [f"# {t('report_title', language)}", "", t("report_created", language, date=created, model=model), ""]
    out += [f"## {t('report_question', language)}", "", session.get("query", ""), ""]
    if session.get("file_name"):
        out += [t("report_attachment", language, name=session["file_name"]), ""]
    if session.get("cases") or session.get("laws"):
        out += [f"## {t('report_cases', language)}", "", cases_text(session.get("cases", []), language), ""]
        out += [f"## {t('report_laws', language)}", "", laws_text(session.get("laws", []), language), ""]
    if answers:
        out += [f"## {t('report_assessment', language)}", "", answers[0]["content"], ""]
        out += _sources(answers[0], language)
    rest = messages[2:]  # the follow-ups: question, answer, question, answer...
    if rest:
        out += [f"## {t('report_follow_ups', language)}", ""]
        for message in rest:
            if message["role"] == "user":
                out += [f"### {message['content']}", ""]
                if message.get("attachment"):
                    out += [t("report_attachment", language, name=message["attachment"]["name"]), ""]
            else:
                out += [message["content"], "", *_sources(message, language)]
    if answers and answers[-1].get("followups"):
        out += [f"## {t('report_suggestions', language)}", ""]
        out += [f"- {q}" for q in answers[-1]["followups"]] + [""]
    out += ["---", "", f"*{t('report_notice', language)}*", ""]
    return "\n".join(out)


def _blocks(markdown: str) -> list[tuple[str, Any]]:
    """Markdown as (kind, value) blocks: ("h1".."h3", text), ("list", [items]), ("p", text), ("rule", None)."""
    blocks: list[tuple[str, Any]] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(("p", " ".join(paragraph)))
            paragraph.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif heading := re.match(r"^(#{1,3})\s+(.*)", stripped):
            flush()
            blocks.append((f"h{len(heading[1])}", heading[2]))
        elif stripped == "---":
            flush()
            blocks.append(("rule", None))
        elif _LIST.match(line) and not line.startswith("   "):
            flush()
            item = _LIST.sub("", line)
            if blocks and blocks[-1][0] == "list":
                blocks[-1][1].append(item)
            else:
                blocks.append(("list", [item]))
        elif line.startswith("   ") and blocks and blocks[-1][0] == "list" and not paragraph:
            blocks[-1][1][-1] += f" {stripped}"  # a continuation line of the last item
        else:
            paragraph.append(stripped)
    flush()
    return blocks


def _pdf_inline(text: str) -> str:
    return _BOLD.sub(r"<b>\1</b>", escape(text)).replace("*", "")


def to_pdf(markdown: str) -> bytes:
    """The report as a PDF (A4)."""
    styles = getSampleStyleSheet()
    style = {"h1": styles["Title"], "h2": styles["Heading2"], "h3": styles["Heading4"], "p": styles["BodyText"]}
    story: list[Any] = []
    for kind, value in _blocks(markdown):
        if kind == "list":
            items = [ListItem(Paragraph(_pdf_inline(item), styles["BodyText"])) for item in value]
            story.append(ListFlowable(items, bulletType="bullet", leftIndent=12))
        elif kind == "rule":
            story.append(Spacer(1, 10))
        else:
            story.append(Paragraph(_pdf_inline(value), style[kind]))
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title="Jura Bot report").build(story)
    return buffer.getvalue()


def _docx_runs(paragraph: Any, text: str) -> None:
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            paragraph.add_run(part.replace("*", "")).bold = i % 2 == 1


def to_docx(markdown: str) -> bytes:
    """The report as a Word document (.docx)."""
    document = Document()
    for kind, value in _blocks(markdown):
        if kind in ("h1", "h2", "h3"):
            document.add_heading(value, level={"h1": 0, "h2": 1, "h3": 2}[kind])
        elif kind == "list":
            for item in value:
                _docx_runs(document.add_paragraph(style="List Bullet"), item)
        elif kind == "p":
            _docx_runs(document.add_paragraph(), value)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def render(session: dict[str, Any], language: str, fmt: str) -> bytes | str:
    """The report in one of `FORMATS` (pdf, md, docx)."""
    markdown = to_markdown(session, language)
    return {"md": lambda: markdown, "pdf": lambda: to_pdf(markdown), "docx": lambda: to_docx(markdown)}[fmt]()
