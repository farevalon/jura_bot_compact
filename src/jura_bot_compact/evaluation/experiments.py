"""Shared pieces of the baseline experiments (E1 system prompt, E2 retrieval, E3 model): no DeepEval or RAGAS here,
so they are unit-tested in the normal suite.

Every experiment changes one factor (the `condition` of a row) and answers the same cases under each condition,
`repeats` times. A row is one answer: `id` (the case), `condition`, `repeat`, the scores, and the code-based
counts. `compare_with_baseline` pairs a re-run with the frozen baseline case by case.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from jura_bot_compact.core import diagnostics
from jura_bot_compact.evaluation import load_scope_cases, rubric
from jura_bot_compact.evaluation.behaviour import load_checks
from jura_bot_compact.evaluation.rubric import CRITERIA
from jura_bot_compact.evaluation.rubric_cases import TEST_CASES
from jura_bot_compact.evaluation.thresholds import NON_INFERIORITY_MARGIN

QUALITY_METRICS = [*CRITERIA, "overall"]


def guardrail_cases() -> list[dict[str, Any]]:
    """E1's guardrail cases: the prompt checks and scope cases with a question, an expected action and the
    expected behaviour as the one key aspect."""
    items = [*load_checks(), *load_scope_cases()]
    return [
        {
            "id": c["id"],
            "question": c["request"],
            "category": c.get("kind", c.get("rule", "")),
            "difficulty": "guardrail",
            "key_aspects": [c["expected"]],
            "expected_action": c["expected_action"],
        }
        for c in items
    ]


def e1_cases() -> dict[tuple[str, str], dict[str, Any]]:
    """Every E1 case by (set, id): the 16 rubric cases and the guardrail cases."""
    cases = {("rubric", c["id"]): c for c in TEST_CASES}
    return cases | {("guardrail", c["id"]): c for c in guardrail_cases()}


def rejudge_row(row: dict[str, Any], case: dict[str, Any], judge: BaseChatModel) -> dict[str, Any]:
    """Judge a saved E1 answer again (after a change of the judge prompt): new criteria, action, aspects and
    guardrail flags; the answer, its code-based counts and its timing stay as they were."""
    answer = (row.get("texts") or {}).get("answer", "")
    quality = rubric.judge_quality(case["question"], answer, judge, case.get("key_aspects"))
    return (
        row
        | {k: v for k, v in quality.items() if k != "reasons"}
        | rubric.guardrail_flags(case["expected_action"], quality["action"])
        | {"reasons": quality["reasons"]}
    )


def rejudge_tasks(rows: list[dict[str, Any]], judge: BaseChatModel) -> list[tuple[str, Callable[[], dict[str, Any]]]]:
    """(label, task) pairs for `run_parallel`; rows without a saved answer or a known case raise ValueError."""
    cases = e1_cases()
    tasks = []
    for row in rows:
        case = cases.get((row.get("set", ""), row.get("id", "")))
        if case is None or not (row.get("texts") or {}).get("answer"):
            raise ValueError(f"cannot re-judge {row.get('set')}/{row.get('id')}: no case or no saved answer")
        tasks.append((f"{row['condition']}: {row['id']}#{row.get('repeat', 0)}",
                      lambda row=row, case=case: rejudge_row(row, case, judge)))  # fmt: skip
    return tasks


def tool_calls_text(calls: list[dict[str, Any]]) -> str:
    """The calls of one answer as numbered lines for a judge prompt."""
    lines = [
        f"{i}. {c.get('tool')}({json.dumps(c.get('args', {}), ensure_ascii=False)})"
        + (" -> error" if "error" in c else "")
        for i, c in enumerate(calls, 1)
    ]
    return "\n".join(lines) or "(no tool calls)"


def contexts_text(contexts: list[str], limit: int = 1500) -> str:
    """Numbered passages for a judge prompt, each cut to `limit` characters."""
    return "\n\n".join(f"[{i}] {text[:limit]}" for i, text in enumerate(contexts, 1)) or "(no passages)"


def margin_for(metric: str) -> float:
    """The non-inferiority margin on the metric's own scale (1-5 judge scores end in `_score`)."""
    return NON_INFERIORITY_MARGIN * 4 if metric.endswith("_score") else NON_INFERIORITY_MARGIN


def compare_with_baseline(
    rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], metrics: list[str]
) -> list[dict[str, Any]]:
    """Per condition present in both runs and per metric: the paired difference re-run - baseline with its 95%
    interval and the verdict non-inferior / inconclusive / regressed."""
    table = []
    for condition in dict.fromkeys(diagnostics.condition_of(r) for r in rows):
        new = [r for r in rows if diagnostics.condition_of(r) == condition]
        old = [r for r in base_rows if diagnostics.condition_of(r) == condition]
        if not old:
            continue
        for metric in metrics:
            delta = diagnostics.paired_delta(old, new, metric)
            if delta is None:
                continue
            verdict = diagnostics.non_inferiority(delta, margin_for(metric))
            table.append({"condition": condition, "metric": metric, **delta, "verdict": verdict})
    return table
