"""Pass thresholds of the evaluation metrics, in one place for the test suites and the developer panel.

`DEEPEVAL` and `RAGAS` are keyed by the names the suites use when they build their metrics; `REPORT` maps the
column names saved in `evaluation/results/*.json` to their threshold, so the developer panel can draw them
(also for runs saved before the thresholds were stored in the report). Every metric here is "higher is better".
"""

from __future__ import annotations

from typing import Any

DEEPEVAL = {
    "Legal correctness": 0.5,
    "Answer Relevancy": 0.7,
    "Faithfulness": 0.7,
    "Contextual Precision": 0.5,
    "Contextual Recall": 0.5,
    "Prompt Alignment": 0.6,
    "Task Completion": 0.6,
    "Expected behaviour": 0.5,
    "Conversation": 0.5,
}
RAGAS = {
    "faithfulness": 0.6,
    "answer_relevancy": 0.6,
    "llm_context_precision_with_reference": 0.4,
    "context_recall": 0.4,
}
TOOL_CHECKS = {"selection_recall": 1.0, "parameter_accuracy": 0.8}

REPORT = {
    **{k: v for k, v in DEEPEVAL.items() if k not in ("Legal correctness", "Expected behaviour", "Conversation")},
    "Legal correctness [GEval]": DEEPEVAL["Legal correctness"],
    "Expected behaviour [GEval]": DEEPEVAL["Expected behaviour"],
    **{
        name: DEEPEVAL["Conversation"]
        for name in (
            "Conversation Completeness",
            "Turn Relevancy",
            "Knowledge Retention",
            "Consistent legal guidance [Conversational GEval]",
        )
    },
    **RAGAS,
    **TOOL_CHECKS,
}


def for_columns(rows: list[dict[str, Any]]) -> dict[str, float]:
    """The thresholds of the metric columns that occur in a run's rows."""
    columns = {k for row in rows for k in row}
    return {k: v for k, v in REPORT.items() if k in columns}
