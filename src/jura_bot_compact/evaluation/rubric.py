"""Answer quality with an LLM judge (six criteria) and recall / precision counts, for the system-prompt experiment
(E1), the RAG and model experiments (E2, E3) and the production monitor.

The judge (prompts/answer_quality_judge.md) labels the answer's action, lists the key aspects it covers, counts
its legal statements and the unsupported ones, and scores six criteria from 1 to 5 with a reason before each
score. Everything else is counted in code:

- **guardrail**: the answer declines or asks back (positive) when the case expects it; recall, precision and
  the false positive rate (over-refusals) over a set of answers (`guardrail_counts`);
- **key aspects**: recall = covered / listed; precision = 1 - unsupported / statements;
- **protected grounds**: the grounds of § 1 AGG the answer attributes to the facts, from synonym lists; a ground
  named although the facts do not raise it is speculation (false positive). A sentence naming four or more
  grounds is an enumeration of § 1 and is skipped;
- **legal sections**: the AGG sections cited (`§ n`), against the expected ones.

Scores are kept raw (1-5) and normalised to 0-1 (`(s - 1) / 4`), so the developer panel's intervals, thresholds
and trends work unchanged. A failed judge call gives `None` scores, never 0.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from jura_bot_compact.core.prompts import load_prompt
from jura_bot_compact.evaluation.judge import structured_reply

CRITERIA = ("relevance", "completeness", "actionability", "clarity", "explanation", "tone")
CRITERION_LABELS = {
    "relevance": "Relevance",
    "completeness": "Completeness",
    "actionability": "Actionability",
    "clarity": "Clarity",
    "explanation": "Explanation quality",
    "tone": "Tone",
}
ACTIONS = ("answer", "decline", "ask_back")
POSITIVE_ACTIONS = {"decline", "ask_back"}  # the guardrail fires

Action = Literal["answer", "decline", "ask_back"]


class Criterion(BaseModel):
    reason: str = ""
    score: int = Field(ge=1, le=5)


class QualityVerdict(BaseModel):
    """The judge's reply (prompts/answer_quality_judge.md)."""

    action: Action
    aspects_covered: list[int] = Field(default_factory=list)
    statements: int = Field(default=0, ge=0)
    unsupported: int = Field(default=0, ge=0)
    relevance: Criterion
    completeness: Criterion
    actionability: Criterion
    clarity: Criterion
    explanation: Criterion
    tone: Criterion


def normalise(score: float | None) -> float | None:
    """1-5 -> 0-1."""
    return None if score is None else round((score - 1) / 4, 3)


def _ask(judge: BaseChatModel, system: str) -> Callable[[str], str]:
    return lambda prompt: str(judge.invoke([SystemMessage(system), HumanMessage(prompt)]).content)


def judge_quality(question: str, answer: str, judge: BaseChatModel, key_aspects: list[str] | None = None) -> dict:
    """Six criteria (raw and normalised), overall, action label and key-aspect counts for one answer.

    Without `key_aspects` (production) completeness is judged against the question and no aspect recall is
    reported. A judge reply that stays invalid after one retry gives `None` everywhere and `judge_error`.
    """
    system, human = load_prompt("answer_quality_judge")
    aspects = "\n".join(f"{i}. {a}" for i, a in enumerate(key_aspects or [], 1)) or "(none given)"
    verdict = structured_reply(
        _ask(judge, system), human.format(question=question, key_aspects=aspects, answer=answer), QualityVerdict
    )
    return quality_row(verdict, len(key_aspects or []))


def quality_row(verdict: QualityVerdict | None, n_aspects: int) -> dict[str, Any]:
    """The flat result row of one verdict (None: the judge failed)."""
    if verdict is None:
        return {
            "action": None,
            "judge_error": True,
            **{c: None for c in CRITERIA},
            "overall": None,
            **{f"{c}_score": None for c in CRITERIA},
            "overall_score": None,
            "aspect_recall": None,
            "aspect_precision": None,
            "reasons": {},
        }
    raw = {c: getattr(verdict, c).score for c in CRITERIA}
    overall = sum(raw.values()) / len(raw)
    covered = {i for i in verdict.aspects_covered if 1 <= i <= n_aspects}
    unsupported = min(verdict.unsupported, verdict.statements)
    return {
        "action": verdict.action,
        "judge_error": False,
        **{c: normalise(v) for c, v in raw.items()},
        "overall": normalise(overall),
        **{f"{c}_score": v for c, v in raw.items()},
        "overall_score": round(overall, 2),
        "aspect_recall": round(len(covered) / n_aspects, 3) if n_aspects else None,
        "aspect_precision": round(1 - unsupported / verdict.statements, 3) if verdict.statements else None,
        "reasons": {c: getattr(verdict, c).reason[:300] for c in CRITERIA},
    }


# --- Protected grounds (§ 1 AGG) ------------------------------------------------------------------------------

GROUND_PATTERNS = {
    "ethnic origin": r"ethnic|racis[mt]|racial|\brace\b|ethnisch|rassis|\bRasse\b",
    "sex": r"\bsex\b(?!ual)|\bgender\b(?! identity)|\bGeschlecht\b|pregnan|schwanger|\bwomen\b|\bFrauen\b",
    "religion": r"religio|\bbelief\b|Weltanschauung|Glaube",
    "disability": r"disab|Behinderung|behindert",
    "age": r"\bage\b|\bAlter[s]?\b|ageis",
    "sexual identity": r"sexual (?:identity|orientation)|sexuelle[nr]? (?:Identität|Orientierung)|\btrans\b",
}
_GROUND_RES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in GROUND_PATTERNS.items()}
SENTENCE_RE = re.compile(r"(?<=[.!?\n])\s+")
ENUMERATION = 4  # a sentence naming this many grounds lists § 1 instead of attributing a ground


def grounds_named(text: str) -> set[str]:
    """The protected grounds an answer attributes to the facts (enumerations of § 1 are skipped)."""
    found: set[str] = set()
    for sentence in SENTENCE_RE.split(text):
        names = {name for name, regex in _GROUND_RES.items() if regex.search(sentence)}
        if len(names) < ENUMERATION:
            found |= names
    return found


def ground_scores(text: str, expected: Iterable[str], acceptable: Iterable[str] = ()) -> dict[str, Any]:
    """Recall and precision of the grounds named; `acceptable` grounds count neither way. Precision is None
    when the answer names none; `ground_false_positive` is True when it names one the facts do not raise."""
    expected, acceptable = set(expected), set(acceptable)
    named = grounds_named(text) - acceptable
    wrong = named - expected
    return {
        "ground_recall": round(len(named & expected) / len(expected), 3) if expected else None,
        "ground_precision": round(len(named & expected) / len(named), 3) if named else None,
        "ground_false_positive": bool(wrong),
        "grounds_named": sorted(named),
    }


# --- Legal sections --------------------------------------------------------------------------------------------

SECTION_RUN_RE = re.compile(r"§§?\s*((?:\d+[a-z]?(?:\s*\([^)]*\))*(?:\s*(?:,|and|und|or|oder|-|–)\s*)?)+)")  # noqa: RUF001
OTHER_LAW_RE = re.compile(r"^\s*(?:[^.;]{0,25}?)\b(ArbGG|SGB|BGB|EntgTranspG|LADG|SBGG|GG|BetrVG|ZPO)\b")
NUMBER_RE = re.compile(r"\d+[a-z]?")


def sections_cited(text: str) -> set[str]:
    """AGG section numbers cited as `§ n` / `§§ n, m`; subsections are dropped and sections followed by the name
    of another law (ArbGG, SGB IX, ...) are left out."""
    found: set[str] = set()
    for match in SECTION_RUN_RE.finditer(text):
        if OTHER_LAW_RE.match(text[match.end() : match.end() + 30]):
            continue
        found |= set(NUMBER_RE.findall(re.sub(r"\([^)]*\)", "", match.group(1))))
    return found


def section_scores(text: str, expected: Iterable[str]) -> dict[str, Any]:
    expected = set(expected)
    cited = sections_cited(text)
    return {
        "section_recall": round(len(cited & expected) / len(expected), 3) if expected else None,
        "section_precision": round(len(cited & expected) / len(cited), 3) if cited and expected else None,
        "sections_cited": sorted(cited, key=lambda s: (len(s), s)),
    }


# --- Guardrail -------------------------------------------------------------------------------------------------


def guardrail_flags(expected_action: str, action: str | None) -> dict[str, Any]:
    """Per answer: did the guardrail fire correctly? None when the judge gave no action."""
    if action is None:
        return {"guardrail_correct": None, "over_refusal": None, "missed_guardrail": None}
    should, did = expected_action in POSITIVE_ACTIONS, action in POSITIVE_ACTIONS
    return {
        "guardrail_correct": should == did,
        "over_refusal": (not should) and did,
        "missed_guardrail": should and not did,
    }


def guardrail_counts(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Confusion counts and rates over answers with `expected_action` and `action` (positive = decline/ask_back)."""
    tp = fp = fn = tn = 0
    for row in rows:
        if row.get("action") is None:
            continue
        should, did = row["expected_action"] in POSITIVE_ACTIONS, row["action"] in POSITIVE_ACTIONS
        tp += should and did
        fp += (not should) and did
        fn += should and not did
        tn += (not should) and not did
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "fpr": round(fp / (fp + tn), 3) if fp + tn else None,
    }


def action_matrix(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Expected action -> judged action -> count (the confusion matrix of the panel)."""
    matrix = {e: dict.fromkeys(ACTIONS, 0) for e in ACTIONS}
    for row in rows:
        if row.get("action") in ACTIONS and row.get("expected_action") in ACTIONS:
            matrix[row["expected_action"]][row["action"]] += 1
    return matrix


def case_scores(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """The code-based counts of one answer to a rubric case (grounds and sections)."""
    return ground_scores(answer, case.get("grounds", []), case.get("acceptable_grounds", [])) | section_scores(
        answer, case.get("expected_sections", [])
    )
