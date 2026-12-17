"""Shared pieces of the baseline experiments (E1 system prompt, E2 retrieval, E3 model): no DeepEval or RAGAS here,
so they are unit-tested in the normal suite.

Every experiment changes one factor (the `condition` of a row) and answers the same cases under each condition,
`repeats` times. A row is one answer: `id` (the case), `condition`, `repeat`, the scores, and the code-based
counts. `compare_with_baseline` pairs a re-run with the frozen baseline case by case.
"""

from __future__ import annotations

import json
from typing import Any

from jura_bot_compact.core import diagnostics
from jura_bot_compact.evaluation.rubric import CRITERIA
from jura_bot_compact.evaluation.thresholds import NON_INFERIORITY_MARGIN

QUALITY_METRICS = [*CRITERIA, "overall"]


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
