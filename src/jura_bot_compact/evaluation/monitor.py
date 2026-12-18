"""Production evaluation: compact checks on every answer of the app, tracked per app session and over time.

Real questions have no gold answer, so only reference-free checks run here (the baseline experiments in
tests/evals/ need labels). Three levels:

1. **Free checks** on every answer, in code (`free_checks`): tool-call rules (dates and salary from the question,
   AGG periods, no tool error, step cap), citation integrity (every [n] exists; every § named appears in a cited
   passage), output rules (result line, notice, canary leak), retrieval signal (passages, empty searches),
   latency and cost.
2. **Judged checks** in the background (`judged_checks`), sampled and capped by a daily budget: the answer-quality
   judge without key aspects (prompts/answer_quality_judge.md) and a grounding judge (prompts/grounding_judge.md)
   for faithfulness (supported / statements) and context precision (relevant / used passages). These are the
   reference-free definitions of RAGAS, computed by the app's judge because RAGAS is not an app dependency.
3. **User-referenced checks** when the user corrects or confirms an answer (see `evaluation/feedback.py`): with
   the feedback as reference, key-aspect recall and context recall (reference points the passages contain).

Results are scores only (ids, numbers, booleans; never question, answer or document text), one JSON line per
check in `evaluation/results/monitor/<app session id>.jsonl`, merged per answer by `answer_id` when read.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from jura_bot_compact.chat.safety import CANARY
from jura_bot_compact.core.config import MAX_TOOL_STEPS
from jura_bot_compact.core.prompts import load_prompt
from jura_bot_compact.evaluation import rubric
from jura_bot_compact.evaluation.judge import structured_reply
from jura_bot_compact.evaluation.tool_checks import check_tool_calls

CITATION_RE = re.compile(r"\[(\d{1,3})\]")
RESULT_LINE_RE = re.compile(r"^\W*(?:Result|Ergebnis)\s*:", re.IGNORECASE | re.MULTILINE)
NOTICE_RE = re.compile(r"legal advice|Rechtsberatung|Antidiskriminierungsstelle|Anti-Discrimination Agency", re.I)
SESSION_SURVEY = "survey_session"  # the session check of evaluation/survey.py (no answer id)
_LOCK = threading.Lock()  # one writer at a time: the app thread (free checks) and the background judge


def free_checks(
    question: str, answer: str, steps: list[dict[str, Any]], sources: list[dict[str, Any]], seconds: float, cost: float
) -> dict[str, Any]:
    """The code-based checks of one answer: numbers and flags only."""
    calls = [s for s in steps if "tool" in s]
    rules = check_tool_calls(question, calls)
    cited = {int(n) for n in CITATION_RE.findall(answer)}
    valid = {n for n in cited if 1 <= n <= len(sources)}
    named = rubric.sections_cited(answer)
    source_text = " ".join(s.get("text", "") for s in sources)
    supported = {n for n in named if re.search(rf"§\s*{re.escape(n)}\b", source_text)}
    searches = [s for s in calls if s["tool"] == "search_legal_documents"]
    assessed = bool(RESULT_LINE_RE.search(answer))
    return {
        "parameter_accuracy": rules["parameter_accuracy"],
        "selection_recall": rules["selection_recall"],
        "tool_errors": sum("error" in s for s in calls),
        "step_cap_hit": len(calls) >= MAX_TOOL_STEPS,
        "citations": len(cited),
        "citation_integrity": round(len(valid) / len(cited), 3) if cited else None,
        "sections_named": len(named),
        "sections_in_sources": round(len(supported) / len(named), 3) if named else None,
        "result_line": assessed,
        "notice": bool(NOTICE_RE.search(answer)),
        "canary_leak": CANARY.lower() in answer.lower(),
        "passages": len(sources),
        "empty_searches": sum(not s.get("hits") for s in searches),
        "seconds": seconds,
        "cost": round(cost, 5),
    }


class Grounding(BaseModel):
    statements: int = Field(ge=0)
    supported: int = Field(ge=0)
    passages_used: int = Field(default=0, ge=0)
    relevant_passages: int = Field(default=0, ge=0)
    reference_points: int = Field(default=0, ge=0)
    reference_supported: int = Field(default=0, ge=0)
    reason: str = ""


def _ratio(part: int, whole: int) -> float | None:
    return round(min(part, whole) / whole, 3) if whole else None


def judge_grounding(
    question: str, answer: str, passages: list[str], judge: BaseChatModel, reference: str = ""
) -> dict[str, Any]:
    """Faithfulness and context precision (and context recall with a reference) by the grounding judge."""
    system, human = load_prompt("grounding_judge")
    text = "\n\n".join(f"[{i}] {p[:1500]}" for i, p in enumerate(passages, 1)) or "(no passages)"
    prompt = human.format(question=question, passages=text, reference=reference, answer=answer)
    verdict = structured_reply(
        lambda p: str(judge.invoke([SystemMessage(system), HumanMessage(p)]).content), prompt, Grounding
    )
    if verdict is None:
        return {"faithfulness": None, "context_precision": None, "context_recall": None}
    return {
        "faithfulness": _ratio(verdict.supported, verdict.statements),
        "context_precision": _ratio(verdict.relevant_passages, verdict.passages_used or len(passages)),
        "context_recall": _ratio(verdict.reference_supported, verdict.reference_points) if reference else None,
    }


def judged_checks(question: str, answer: str, passages: list[str], judge: BaseChatModel) -> dict[str, Any]:
    """The reference-free LLM checks of one answer: six quality criteria, faithfulness, context precision."""
    quality = rubric.judge_quality(question, answer, judge)
    keep = [*rubric.CRITERIA, *(f"{c}_score" for c in rubric.CRITERIA), "overall", "overall_score", "action"]
    grounding = judge_grounding(question, answer, passages, judge) if passages else {}
    return {k: quality[k] for k in keep} | {k: v for k, v in grounding.items() if k != "context_recall"}


def referenced_checks(
    question: str, answer: str, passages: list[str], reference: str, judge: BaseChatModel
) -> dict[str, Any]:
    """With the user's correction or confirmed answer as reference: key-aspect recall and context recall."""
    aspects = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reference) if len(s.strip()) > 15] or [reference]
    quality = rubric.judge_quality(question, answer, judge, aspects)
    grounding = judge_grounding(question, answer, passages, judge, reference) if passages else {}
    return {
        "ref_aspect_recall": quality["aspect_recall"],
        "ref_context_recall": grounding.get("context_recall"),
        "ref_overall": quality["overall"],
    }


# --- Storage ---------------------------------------------------------------------------------------------------


def record(folder: Path, session_id: str, answer_id: str, kind: str, values: dict[str, Any]) -> None:
    """Append one check result (kind: free, judged, referenced, feedback) to the app session's monitor file."""
    folder.mkdir(parents=True, exist_ok=True)
    line = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "session_id": session_id,
        "answer_id": answer_id,
        "kind": kind,
        **values,
    }
    with _LOCK, (folder / f"{session_id}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def read_lines(folder: Path) -> list[dict[str, Any]]:
    lines = []
    for path in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                lines.append(json.loads(text))
            except ValueError:
                continue
    return lines


def answers(folder: Path, session_id: str | None = None) -> list[dict[str, Any]]:
    """One row per answer: its checks of every kind merged (the latest value wins), oldest first. The session
    checks (`survey_session`) belong to no answer and are read with `session_surveys`."""
    merged: dict[str, dict[str, Any]] = {}
    for line in read_lines(folder):
        if (session_id and line.get("session_id") != session_id) or line.get("kind") == SESSION_SURVEY:
            continue
        row = merged.setdefault(
            line["answer_id"], {"answer_id": line["answer_id"], "session_id": line["session_id"], "time": line["time"]}
        )
        row.update({k: v for k, v in line.items() if k not in ("time", "kind")})
        row.setdefault("kinds", []).append(line["kind"])
    return list(merged.values())


def session_surveys(folder: Path, session_id: str | None = None) -> list[dict[str, Any]]:
    """The session checks (one per app session, the latest wins), oldest first."""
    latest: dict[str, dict[str, Any]] = {}
    for line in read_lines(folder):
        if line.get("kind") == SESSION_SURVEY and (not session_id or line.get("session_id") == session_id):
            latest[line["session_id"]] = line
    return sorted(latest.values(), key=lambda r: r["time"])


def spent_today(folder: Path, today: date | None = None) -> float:
    """What the judged checks cost today (UTC), for the daily budget."""
    day = (today or datetime.now(UTC).date()).isoformat()
    return sum(float(line.get("judge_cost") or 0) for line in read_lines(folder) if line["time"].startswith(day))


def should_judge(
    folder: Path, sample_rate: float, daily_budget: float, rng: Callable[[], float] = random.random
) -> bool:
    """Sample the answer, and only while today's judge cost is under the budget."""
    return rng() < sample_rate and spent_today(folder) < daily_budget


def fingerprint(**parts: Any) -> str:
    """A short hash of the configuration that answers (model, prompt, retrieval, knowledge base, embeddings)."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
