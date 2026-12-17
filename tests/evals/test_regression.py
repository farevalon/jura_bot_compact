"""Answer quality and prompt engineering, per system prompt: traced end-to-end evals (DeepEval).

Each question of jura_bot's evaluation set (the goldens: question + expected answer from jura_bot's reference
points) runs through the real agent once per system prompt (`--eval-prompts`). DeepEval's LangChain integration
traces every model and tool call; `assert_test(golden=...)` scores the trace with the metrics in metrics.py:
legal correctness (custom GEval), task completion, answer relevancy, faithfulness to the retrieved passages
and prompt alignment with the output rules. A score below its threshold fails the test (regression gate).
"""

from __future__ import annotations

from dataclasses import replace

from deepeval import assert_test
from deepeval.dataset import Golden

from jura_bot_compact.evaluation.harness import reference_text, sample_row
from jura_bot_compact.evaluation.judge import norm_recall
from tests.evals.metrics import answer_metrics


def test_answer_quality(prompt, question_index, questions, settings, run_traced, judge, report):
    question = questions[question_index]
    golden = Golden(input=question["question"], expected_output=reference_text(question))
    sample = run_traced(question, replace(settings, strategy="hybrid", system_prompt=prompt))
    metrics = answer_metrics(judge)
    try:
        assert_test(golden=golden, metrics=metrics)
    finally:
        scores = {m.__name__: None if m.score is None else round(m.score, 3) for m in metrics}
        scores["norm_recall"] = round(norm_recall(sample.answer, question.get("norms", [])), 3)
        reasons = {m.__name__: m.reason for m in metrics if getattr(m, "reason", None)}
        report("deepeval_regression").append(sample_row(sample, scores) | {"reasons": reasons})
