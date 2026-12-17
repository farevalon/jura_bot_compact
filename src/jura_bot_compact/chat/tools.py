"""The four tools the assistant can call. Built per question so they can share the question's context.

Tools return text for the model. Each call also stores structured data in `ToolContext.steps`, which the UI
uses to show results as tables and charts.
"""

from __future__ import annotations

import calendar
import json
import re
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

MAX_SALARY = 1_000_000
MAX_QUERY_CHARS = 300
# An amount as people write it: 3500, 3.500, 3,500, 3 500, 3.500,50, 3,500.50, 3.5k, 4,2 Tsd.
AMOUNT_RE = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[.,\u202f ]\d{3})+|\d+)(?:[.,](\d{1,2}))?(?!\d)\s?(k|tsd\.?|tausend)?", re.I
)


def stated_amounts(text: str) -> set[float]:
    """Every amount in the text, with thousands separators (. , or space) and decimals in either style."""
    amounts = set()
    for whole, decimals, thousand in AMOUNT_RE.findall(text):
        value = float(re.sub(r"[.,\u202f ]", "", whole) + (f".{decimals}" if decimals else ""))
        amounts.add(value * 1000 if thousand else value)
    return amounts


def salary_was_stated(salary: float, text: str) -> bool:
    """True if the user gave this monthly salary, or a yearly one it was derived from (12 or 13 salaries)."""
    return any(
        abs(salary * factor - amount) <= 0.01 * amount for amount in stated_amounts(text) for factor in (1, 12, 13)
    )


@dataclass
class ToolContext:
    kb: KnowledgeBase
    embeddings: Embeddings
    settings: Settings
    translator: BaseChatModel | None = None  # model for query translation; None turns it off
    user_text: str = ""  # what the user wrote in this conversation (set by run_agent); amounts are checked against it
    sources: list[dict[str, Any]] = field(default_factory=list)  # numbered passages, across all searches
    steps: list[dict[str, Any]] = field(default_factory=list)  # one entry per tool call, for the UI

    def cite(self, index: int) -> tuple[dict[str, Any], str]:
        """Number a chunk once (citation numbers are shared across searches) and wrap it as a passage."""
        chunk = self.kb.chunks[index]
        meta = chunk.metadata
        existing = next((x for x in self.sources if x["chunk"] == index), None)
        if existing is None:
            existing = {"number": len(self.sources) + 1, "chunk": index, "text": chunk.page_content, **meta}
            self.sources.append(existing)
        return existing, wrap_passage(existing["number"], meta["source"], meta["page"], chunk.page_content)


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


def compute_compensation_frame(
    monthly_salary: float, non_hiring: bool, hired_without_discrimination: bool
) -> dict[str, Any]:
    """Frame for compensation of non-material damage under § 15 (2) AGG.

    The amount must be "appropriate" and is set by the court. The only statutory cap: for a non-hiring, at most
    three monthly salaries if the applicant would not have been hired even with a non-discriminatory selection.
    """
    capped = non_hiring and not hired_without_discrimination
    return {
        "monthly_salary": round(monthly_salary, 2),
        "legal_basis": "§ 15 Abs. 2 AGG",
        "statutory_cap": round(3 * monthly_salary, 2) if capped else None,
        "cap_applies": capped,
        "orientation": {f"{m} monthly salaries": round(m * monthly_salary, 2) for m in (1, 2, 3)},
        "note": (
            "Cap of three monthly salaries (§ 15 Abs. 2 Satz 2 AGG)."
            if capped
            else "No statutory cap; the court sets an appropriate amount."
        ),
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
        doc_type: Literal["any", "statute", "case", "guideline", "other"] = "any",
        language: Literal["any", "de", "en"] = "any",
    ) -> str:
        """Search the anti-discrimination knowledge base and return numbered passages with source and page.
        doc_type "statute" is the German laws (AGG, ArbGG, BGB, SBGG, StGB, StPO, VwGO, VwVfG, LADG NRW,
        SchulG NRW and laws the user added), "case" the case notes (mostly English).
        Cite passages by their number, e.g. [2]. Leave the filters at "any" unless the question clearly
        targets the statute or the cases."""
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
            existing, passage = ctx.cite(hit.index)
            meta = ctx.kb.chunks[hit.index].metadata
            passages.append(passage)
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
        """Calculate when a time limit ends under German rules (§§ 187, 188, 193 BGB). The period starts with
        an event on start_date (YYYY-MM-DD). AGG examples: claims of applicants and employees must be asserted
        in writing within 2 months of receiving the rejection or learning of the discrimination (§ 15 (4) AGG);
        civil-law claims within 2 months (§ 21 (5) AGG); the action at the labour court within 3 months of the
        written claim (§ 61b ArbGG). A deadline on a weekend moves to the next Monday (holidays not considered)."""
        if not 1 <= amount <= 1000:
            return "Error: amount must be between 1 and 1000."
        result = compute_deadline(_parse_date(start_date, "start_date"), amount, unit)
        args = {"start_date": start_date, "amount": amount, "unit": unit}
        ctx.steps.append({"tool": "calculate_deadline", "args": args, **result})
        return json.dumps(result)

    @tool
    def calculate_compensation_frame(
        monthly_gross_salary: float, non_hiring: bool, hired_without_discrimination: bool = False
    ) -> str:
        """Show the frame for compensation of non-material damage under § 15 (2) AGG (employment cases):
        one to three monthly salaries as orientation, and whether the statutory cap of three monthly salaries
        applies. The cap applies only when non_hiring is true AND the applicant would not have been hired even
        with a non-discriminatory selection (hired_without_discrimination false). The court sets the amount.
        Call it only with a salary the user stated; if none was given, ask the user for it instead of assuming one."""
        if not 0 < monthly_gross_salary <= MAX_SALARY:
            return f"Error: monthly_gross_salary must be between 0 and {MAX_SALARY:,}."
        if ctx.user_text and not salary_was_stated(monthly_gross_salary, ctx.user_text):
            ctx.steps.append(
                {"tool": "calculate_compensation_frame", "args": {"monthly_gross_salary": monthly_gross_salary},
                 "error": "salary not stated by the user"}
            )  # fmt: skip
            return (
                f"Error: the user did not state a monthly salary of {monthly_gross_salary:,.2f}. Do not assume one: "
                "explain the frame of one to three monthly salaries in general and ask the user for the gross "
                "monthly salary."
            )
        result = compute_compensation_frame(monthly_gross_salary, non_hiring, hired_without_discrimination)
        args = {
            "monthly_gross_salary": monthly_gross_salary,
            "non_hiring": non_hiring,
            "hired_without_discrimination": hired_without_discrimination,
        }
        ctx.steps.append({"tool": "calculate_compensation_frame", "args": args, **result})
        return json.dumps(result)

    @tool
    def list_documents() -> str:
        """List the documents in the knowledge base with their type, language and number of pages."""
        rows = ctx.kb.sources
        ctx.steps.append({"tool": "list_documents", "args": {}, "documents": rows})
        return json.dumps(rows) if rows else "The knowledge base is empty."

    return [search_legal_documents, calculate_deadline, calculate_compensation_frame, list_documents]
