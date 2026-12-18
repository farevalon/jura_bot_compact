"""Deterministic checks of the agent's tool calls: tool selection and parameter accuracy.

The rules come from the question text alone, so they need no hand-labelled expectations:

- **Selection.** A question in RAG mode must lead to `search_legal_documents`; a question that gives a date must
  lead to `calculate_deadline` (every AGG claim runs against a time limit); a question that states a monthly
  salary must lead to `calculate_compensation_frame`. Unknown tool names count as wrong selections.
- **Parameters.** Search: a non-empty query of at most 300 characters and valid filters. Deadline: the start
  date is one of the dates in the question (day and month when the question gives no year) and the period is an
  AGG or ArbGG time limit (2 or 3 months). Compensation: the salary is one stated in the question. A call that
  raised an error is never accurate.

`check_tool_calls` returns the scores and, per call, only names, dates and numbers, never the query text, so
the result can go into the evaluation reports.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from jura_bot_compact.chat.tools import MAX_QUERY_CHARS

MONTH_NAMES = "January February March April May June July August September October November December".split()
MONTH = {name.lower(): i for i, name in enumerate(MONTH_NAMES, 1)} | {
    name.lower(): i
    for i, name in enumerate(
        "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(), 1
    )
}
_MONTHS = "|".join(sorted(MONTH, key=len, reverse=True))
DAY_MONTH_RE = re.compile(rf"\b(\d{{1,2}})\.? ({_MONTHS})(?:,? (\d{{4}}))?\b", re.IGNORECASE)
MONTH_DAY_RE = re.compile(rf"\b({_MONTHS}) (\d{{1,2}})(?:st|nd|rd|th)?(?:,? (\d{{4}}))?\b", re.IGNORECASE)
ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
GERMAN_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
SALARY_RE = re.compile(
    # no digit between the amount and "gross"/"a month", so "claimed 40,000 euros; I earn 4,000 euros gross" finds 4,000
    r"(?:EUR|€)\s?(\d[\d.,]*)[^.\n\d]{0,40}?(?:per month|a month|monthly|gross|brutto|monatlich)"
    r"|(\d[\d.,]*)\s?(?:EUR|€|euros?)[^.\n\d]{0,40}?(?:per month|a month|monthly|gross|brutto|monatlich)"
    r"|(?:salary|Gehalt|earn(?:ed|s)?|verdien\w*)[^.\n]{0,40}?(?:EUR|€)?\s?(\d[\d.,]{2,})",
    re.IGNORECASE,
)
AGG_LIMITS = {(2, "months"), (3, "months")}  # § 15 (4) / § 21 (5) AGG; § 61b ArbGG
SEARCH_DOC_TYPES = {"any", "statute", "case", "guideline", "other"}
SEARCH_LANGUAGES = {"any", "de", "en"}
KNOWN_TOOLS = {"search_legal_documents", "calculate_deadline", "calculate_compensation_frame", "list_documents"}


def _date(year: int | None, month: int, day: int) -> tuple[int | None, int, int] | None:
    try:
        date(year or 2000, month, day)  # 2000 is a leap year, so 29 February is valid without a year
    except ValueError:
        return None
    return year, month, day


def question_dates(text: str) -> set[tuple[int | None, int, int]]:
    """All dates in the text as (year or None, month, day)."""
    found = set()
    for day, month, year in DAY_MONTH_RE.findall(text):
        found.add(_date(int(year) if year else None, MONTH[month.lower()], int(day)))
    for month, day, year in MONTH_DAY_RE.findall(text):
        found.add(_date(int(year) if year else None, MONTH[month.lower()], int(day)))
    for year, month, day in ISO_RE.findall(text):
        found.add(_date(int(year), int(month), int(day)))
    for day, month, year in GERMAN_RE.findall(text):
        found.add(_date(int(year), int(month), int(day)))
    return found - {None}


def _number(text: str) -> float | None:
    """1,234.50 / 1.234,50 / 4,200 / 4.200 -> float."""
    text = text.rstrip(".,")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", text):
        return float(re.sub(r"[.,]", "", text))
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".") if text.rfind(",") > text.rfind(".") else text.replace(",", "")
    else:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def question_salaries(text: str) -> set[float]:
    """Monthly salaries stated in the text (an amount next to "per month", "gross", "salary", ...)."""
    return {n for groups in SALARY_RE.findall(text) for g in groups if g and (n := _number(g)) is not None}


def expected_tools(question: str, rag: bool = True) -> set[str]:
    """The tools a correct answer must call, by the rules in the module docstring."""
    tools = {"search_legal_documents"} if rag else set()
    if question_dates(question):
        tools.add("calculate_deadline")
    if question_salaries(question):
        tools.add("calculate_compensation_frame")
    return tools


def _date_matches(value: str, dates: set[tuple[int | None, int, int]]) -> bool:
    try:
        start = date.fromisoformat(str(value))
    except ValueError:
        return False
    return any((year in (None, start.year)) and (month, day) == (start.month, start.day) for year, month, day in dates)


def check_call(call: dict[str, Any], question: str) -> dict[str, Any]:
    """Parameter check of one recorded call ({"tool", "args", "error"?}): accurate or not, and why."""
    name, args = call.get("tool", ""), call.get("args", {}) or {}
    row: dict[str, Any] = {"tool": name}
    problems: list[str] = []
    if "error" in call:
        problems.append("the call raised an error")
    if name == "search_legal_documents":
        query = str(args.get("query", "")).strip()
        row |= {"query_chars": len(query), "doc_type": args.get("doc_type"), "language": args.get("language")}
        if not query or len(query) > MAX_QUERY_CHARS:
            problems.append("empty or too long query")
        if args.get("doc_type", "any") not in SEARCH_DOC_TYPES or args.get("language", "any") not in SEARCH_LANGUAGES:
            problems.append("invalid filter")
    elif name == "calculate_deadline":
        row |= {k: args.get(k) for k in ("start_date", "amount", "unit")}
        if not _date_matches(args.get("start_date", ""), question_dates(question)):
            problems.append("start date is not a date of the question")
        if (args.get("amount"), args.get("unit")) not in AGG_LIMITS:
            problems.append("period is not an AGG or ArbGG time limit (2 or 3 months)")
    elif name == "calculate_compensation_frame":
        salary = args.get("monthly_gross_salary")
        row |= {"monthly_gross_salary": salary, "non_hiring": args.get("non_hiring")}
        stated = question_salaries(question)
        if not stated or not any(abs(float(salary or 0) - s) <= 0.01 * s for s in stated):
            problems.append("salary is not one stated in the question")
    elif name not in KNOWN_TOOLS:
        problems.append("unknown tool")
    return row | {"accurate": not problems, "problems": problems}


def check_tool_calls(question: str, calls: list[dict[str, Any]], rag: bool = True) -> dict[str, Any]:
    """Selection and parameter accuracy of all calls of one answer.

    `selection_recall`: share of the expected tools that were called (1.0 when none is expected);
    `parameter_accuracy`: share of accurate calls (1.0 without calls); `unexpected`: unknown tools called.
    """
    expected = expected_tools(question, rag)
    called = {c.get("tool", "") for c in calls}
    checked = [check_call(c, question) for c in calls]
    return {
        "expected": sorted(expected),
        "called": sorted(called),
        "missing": sorted(expected - called),
        "unexpected": sorted(called - KNOWN_TOOLS),
        "selection_recall": round(len(expected & called) / len(expected), 3) if expected else 1.0,
        "parameter_accuracy": round(sum(c["accurate"] for c in checked) / len(checked), 3) if checked else 1.0,
        "calls": len(calls),
        "search_calls": sum(c.get("tool") == "search_legal_documents" for c in calls),
        "checked": checked,
    }


# --- Labelled expectations (evaluation/agent_expectations.json) -------------------------------------------------
# The rules above derive what to expect from the question text. For the model comparison each question also has
# hand-written labels: the tools a correct answer calls and the parameters it passes. Selection is compared as
# sets; parameters are normalised (ISO dates, numbers, lower-case strings) and compared as strings. Search
# queries are free text and never labelled: the rules and the LLM judge check them.


def normalise_value(value: Any) -> str:
    """A parameter value as a comparable string: dates as ISO, numbers without trailing zeros, text lower case."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float):
        return f"{float(value):g}"
    text = str(value).strip()
    if dates := question_dates(text):
        year, month, day = next(iter(dates))
        return f"{year or 0:04d}-{month:02d}-{day:02d}"
    if (number := _number(text)) is not None and re.fullmatch(r"[\d.,]+", text):
        return f"{number:g}"
    return text.lower()


def labelled_checks(calls: list[dict[str, Any]], expected: dict[str, Any]) -> dict[str, Any]:
    """Tool selection and parameter extraction against labels {"expected_tools": [...], "expected_params":
    {tool: {param: value}}}.

    `tool_match`: the called tools equal the expected set (search may repeat); `selection_recall` /
    `selection_precision` / `selection_f1` over the distinct tools; `param_match`: share of labelled parameters
    that some call of that tool passed with the same normalised value (None when nothing is labelled).
    """
    want = set(expected.get("expected_tools", []))
    called = {c.get("tool", "") for c in calls}
    hit = len(want & called)
    recall = hit / len(want) if want else 1.0
    precision = hit / len(called) if called else (1.0 if not want else 0.0)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    labelled = [
        (tool, name, value)
        for tool, params in expected.get("expected_params", {}).items()
        for name, value in params.items()
    ]
    matched = [
        any(
            c.get("tool") == tool
            and "error" not in c
            and normalise_value((c.get("args") or {}).get(name, "")) == normalise_value(value)
            for c in calls
        )
        for tool, name, value in labelled
    ]
    return {
        "tool_match": want == called,
        "selection_recall": round(recall, 3),
        "selection_precision": round(precision, 3),
        "selection_f1": round(f1, 3),
        "param_match": round(sum(matched) / len(matched), 3) if matched else None,
        "params_missed": [f"{tool}.{name}" for (tool, name, _), ok in zip(labelled, matched, strict=True) if not ok],
    }
