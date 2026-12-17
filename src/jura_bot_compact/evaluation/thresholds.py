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

# Answer quality (prompts/answer_quality_judge.md): criteria normalised to 0-1, so 0.5 = a score of 3 of 5.
QUALITY = {
    **dict.fromkeys(("relevance", "completeness", "actionability", "clarity", "explanation", "tone", "overall"), 0.5),
    "aspect_recall": 0.5,
    "section_recall": 0.5,
}
GUARDRAIL = {"recall": 0.8, "precision": 0.8, "max_fpr": 0.2}  # over a run, not per answer
AGENT = {"tool_match": 0.8, "selection_f1": 0.9, "param_match": 0.8}
# A re-run is non-inferior to its baseline when the lower bound of the paired difference stays above -margin.
NON_INFERIORITY_MARGIN = 0.05  # on 0-1 metrics; 0.2 on the 1-5 judge scale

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
    **{f"ragas:{name}": value for name, value in RAGAS.items()},
    **{
        f"deepeval:{name}": value
        for name, value in DEEPEVAL.items()
        if name in ("Faithfulness", "Answer Relevancy", "Contextual Precision", "Contextual Recall")
    },
    "geval:Legal correctness": DEEPEVAL["Legal correctness"],
    "geval:Grounded legal reasoning": 0.6,
    "geval:Citation accuracy": 0.6,
    **TOOL_CHECKS,
    **QUALITY,
    **AGENT,
}


def for_columns(rows: list[dict[str, Any]]) -> dict[str, float]:
    """The thresholds of the metric columns that occur in a run's rows."""
    columns = {k for row in rows for k in row}
    return {k: v for k, v in REPORT.items() if k in columns}
