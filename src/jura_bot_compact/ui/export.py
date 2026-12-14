"""Export the conversation as JSON, CSV, Markdown or PDF. Only messages and sources are exported, never keys."""

from __future__ import annotations

import csv
import io
import json
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

FIELDS = ("role", "content", "sources", "tools")


def _rows(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for m in messages:
        sources = "; ".join(f"[{s['number']}] {s['source']} p. {s['page']}" for s in m.get("sources", []))
        tools = ", ".join(step["tool"] for step in m.get("steps", []))
        rows.append({"role": m["role"], "content": m["content"], "sources": sources, "tools": tools})
    return rows


def to_json(messages: list[dict[str, Any]]) -> str:
    keep = ("role", "content", "sources", "steps", "seconds")
    return json.dumps([{k: m[k] for k in keep if k in m} for m in messages], ensure_ascii=False, indent=2)


def to_csv(messages: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(_rows(messages))
    return buffer.getvalue()


def to_markdown(messages: list[dict[str, Any]]) -> str:
    parts = ["# Jura Bot conversation\n"]
    for row in _rows(messages):
        parts.append(f"## {row['role'].title()}\n\n{row['content']}\n")
        if row["sources"]:
            parts.append(f"*Sources:* {row['sources']}\n")
    return "\n".join(parts)


def to_pdf(messages: list[dict[str, Any]]) -> bytes:
    styles = getSampleStyleSheet()
    story: list[Any] = [Paragraph("Jura Bot conversation", styles["Title"])]
    for row in _rows(messages):
        story.append(Paragraph(row["role"].title(), styles["Heading3"]))
        for paragraph in row["content"].split("\n"):
            if paragraph.strip():
                story.append(Paragraph(escape(paragraph), styles["BodyText"]))
        if row["sources"]:
            story.append(Paragraph(f"<i>Sources: {escape(row['sources'])}</i>", styles["BodyText"]))
        story.append(Spacer(1, 8))
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title="Jura Bot conversation").build(story)
    return buffer.getvalue()
