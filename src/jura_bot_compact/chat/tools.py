"""The four tools the assistant can call. Built per question so they can share the question's context.

Tools return text for the model. Each call also stores structured data in `ToolContext.steps`, which the UI
uses to show results as tables and charts.
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

from jura_bot_compact.chat.safety import wrap_passage
from jura_bot_compact.core.config import Settings
from jura_bot_compact.retrieval.knowledge_base import KnowledgeBase
from jura_bot_compact.retrieval.search import search

MAX_AMOUNT = 1_000_000_000
MAX_QUERY_CHARS = 300


@dataclass
class ToolContext:
    kb: KnowledgeBase
    embeddings: Embeddings
    settings: Settings
    translator: BaseChatModel | None = None  # model for query translation; None turns it off
    sources: list[dict[str, Any]] = field(default_factory=list)  # numbered passages, across all searches
    steps: list[dict[str, Any]] = field(default_factory=list)  # one entry per tool call, for the UI


def add_months(start: date, months: int) -> date:
    """Same day number `months` later; the last day of the month if that day does not exist."""
    month_index = start.month - 1 + months
    year, month = start.year + month_index // 12, month_index % 12 + 1
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def compute_deadline(start: date, amount: int, unit: str) -> dict[str, Any]:
    """End of a period that starts with an event on `start` (German rules, §§ 187-188, 193 BGB).

    Weeks, months and years end on the day matching the start date; a period ending on a Saturday or
    Sunday moves to the next Monday. Public holidays are not considered.
    """
    if unit == "days":
        end = start + timedelta(days=amount)
    elif unit == "weeks":
        end = start + timedelta(weeks=amount)
    elif unit == "months":
        end = add_months(start, amount)
    elif unit == "years":
        end = add_months(start, 12 * amount)
    else:
        raise ValueError(f"Unknown unit: {unit}")
    moved = end.weekday() >= 5
    final = end + timedelta(days=7 - end.weekday()) if moved else end
    return {
        "start": start.isoformat(),
        "period": f"{amount} {unit}",
        "nominal_end": end.isoformat(),
        "deadline": final.isoformat(),
        "weekday": final.strftime("%A"),
        "moved_from_weekend": moved,
        "calendar_days": (final - start).days,
    }


def compute_interest(principal: float, start: date, end: date, base_rate: float, consumer: bool) -> dict[str, Any]:
    """Default interest (§ 288 BGB): base rate + 5 points (consumer) or + 9 points (business), days/365."""
    if end <= start:
        raise ValueError("end_date must be after start_date.")
    rate = base_rate + (5.0 if consumer else 9.0)
    days = (end - start).days
    interest = round(principal * rate / 100 * days / 365, 2)
    return {
        "principal": round(principal, 2),
        "annual_rate_percent": rate,
        "days": days,
        "interest": interest,
        "total": round(principal + interest, 2),
    }


def _parse_date(value: str, name: str) -> date:
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError as exc:
        raise ValueError(f"{name} must be a date in the format YYYY-MM-DD, got {value!r}.") from exc


def build_tools(ctx: ToolContext) -> list[BaseTool]:
    @tool
    def search_legal_documents(
        query: str,
        doc_type: Literal["any", "statute", "judgment", "contract", "guideline", "other"] = "any",
        language: Literal["any", "de", "en"] = "any",
    ) -> str:
        """Search the legal knowledge base (statutes, judgments, contracts, guidelines, circulars) and return
        numbered passages with source and page. Cite passages by their number, e.g. [2].
        Use doc_type/language only when the question clearly targets one kind of document."""
        query = query.strip()[:MAX_QUERY_CHARS]
        if not query:
            return "Error: the query is empty."
        if not ctx.kb.chunks:
            return "The knowledge base is empty. Ask the user to add documents."
        s = ctx.settings
        trace = search(
            ctx.kb,
            query,
            ctx.embeddings,
            ctx.translator,
            strategy=s.strategy,
            top_k=s.top_k,
            doc_type=doc_type,
            language=language,
        )
        passages, rows = [], []
        for hit in trace.hits:
            chunk = ctx.kb.chunks[hit.index]
            meta = chunk.metadata
            existing = next((x for x in ctx.sources if x["chunk"] == hit.index), None)
            if existing is None:
                existing = {"number": len(ctx.sources) + 1, "chunk": hit.index, "text": chunk.page_content, **meta}
                ctx.sources.append(existing)
            passages.append(wrap_passage(existing["number"], meta["source"], meta["page"], chunk.page_content))
            rows.append(
                {
                    "citation": existing["number"],
                    "source": meta["source"],
                    "page": meta["page"],
                    "type": meta["doc_type"],
                    "rrf_score": round(hit.score, 4),
                    **hit.ranks,
                }
            )
        ctx.steps.append(
            {
                "tool": "search_legal_documents",
                "args": {"query": query, "doc_type": doc_type, "language": language},
                "variants": trace.variants,
                "candidates": trace.candidates,
                "strategy": trace.strategy,
                "hits": rows,
            }
        )
        return "\n\n".join(passages) or "No matching passages found. Try other words or remove the filters."

    @tool
    def calculate_deadline(start_date: str, amount: int, unit: Literal["days", "weeks", "months", "years"]) -> str:
        """Calculate when a legal deadline or notice period ends under German rules (§§ 187, 188, 193 BGB):
        the period starts with an event on start_date (YYYY-MM-DD), e.g. receipt of a request.
        A deadline that falls on a weekend moves to the next Monday (public holidays are not considered)."""
        if not 1 <= amount <= 1000:
            return "Error: amount must be between 1 and 1000."
        result = compute_deadline(_parse_date(start_date, "start_date"), amount, unit)
        args = {"start_date": start_date, "amount": amount, "unit": unit}
        ctx.steps.append({"tool": "calculate_deadline", "args": args, **result})
        return json.dumps(result)

    @tool
    def calculate_statutory_interest(
        principal: float, start_date: str, end_date: str, base_rate_percent: float, consumer: bool = True
    ) -> str:
        """Calculate default interest on a late payment under § 288 BGB: the base rate (Basiszinssatz) plus
        5 percentage points if a consumer is involved, plus 9 points between businesses.
        Dates are YYYY-MM-DD. If the user did not give the base rate, ask for it instead of guessing."""
        if not 0 < principal <= MAX_AMOUNT:
            return f"Error: principal must be between 0 and {MAX_AMOUNT:,}."
        if not -10 <= base_rate_percent <= 20:
            return "Error: base_rate_percent must be between -10 and 20."
        start, end = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
        if (end - start).days > 50 * 365:
            return "Error: the period must be shorter than 50 years."
        result = compute_interest(principal, start, end, base_rate_percent, consumer)
        ctx.steps.append(
            {
                "tool": "calculate_statutory_interest",
                "args": {
                    "principal": principal,
                    "start_date": start_date,
                    "end_date": end_date,
                    "base_rate_percent": base_rate_percent,
                    "consumer": consumer,
                },
                **result,
            }
        )
        return json.dumps(result)

    @tool
    def list_documents() -> str:
        """List the documents in the knowledge base with their type, language and number of pages."""
        rows = ctx.kb.sources
        ctx.steps.append({"tool": "list_documents", "args": {}, "documents": rows})
        return json.dumps(rows) if rows else "The knowledge base is empty."

    return [search_legal_documents, calculate_deadline, calculate_statutory_interest, list_documents]
