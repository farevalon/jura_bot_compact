"""Regression tests for answer quality and prompt engineering (DeepEval), per system prompt.

Each question of jura_bot's evaluation set is answered with each system prompt (`--eval-prompts`) and graded:

- Legal correctness (GEval): result and reasoning against jura_bot's reference points and expected outcome.
- Answer relevancy: the answer addresses the question.
- Faithfulness: the answer's claims are supported by the passages the agent retrieved (RAG grounding).
- Prompt alignment: the answer follows the output rules the prompts share (citations, result line, notice).

A score below its threshold fails the test, so a prompt or model change that lowers quality shows up as a
failing test. The thresholds are a first calibration; adjust them after a baseline run, not to make one pass.
"""

from __future__ import annotations

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval, PromptAlignmentMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from jura_bot_compact.evaluation.harness import sample_row
from jura_bot_compact.evaluation.judge import norm_recall

THRESHOLDS = {"Legal correctness": 0.5, "Answer Relevancy": 0.7, "Faithfulness": 0.7, "Prompt Alignment": 0.6}

# The output rules that prompts/system.md and prompts/system_structured.md both state.
OUTPUT_RULES = [
    "Cite the retrieved passages with their numbers in square brackets, such as [1] or [2][3].",
    "End the assessment with a line 'Result: claim succeeds', 'Result: claim fails', 'Result: partly' or "
    "'Result: undecidable'.",
    "Say that this is research support, not legal advice, and point to the Federal Anti-Discrimination Agency "
    "or a lawyer for the individual case.",
    "Answer in the language of the question.",
]


def legal_correctness(judge) -> GEval:
    return GEval(
        name="Legal correctness",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        evaluation_steps=[
            "Check whether the result in the actual output (claim succeeds, fails, partly, undecidable) matches "
            "the expected result.",
            "Check how many of the expected reference points (legal reasoning and the sections of the AGG they "
            "name) the actual output covers, in substance; wording may differ.",
            "Penalise statements that contradict the expected output, invented sections, and missing time limits "
            "when the expected output names them.",
            "Do not reward length; a short answer with the right result and reasoning scores high.",
        ],
        model=judge,
        async_mode=False,
        threshold=THRESHOLDS["Legal correctness"],
    )


def test_answer_quality(prompt, question_index, answers, questions, judge, report):
    sample = answers("hybrid", prompt)[question_index]
    case = LLMTestCase(
        input=sample.question,
        actual_output=sample.answer,
        expected_output=sample.reference,
        retrieval_context=sample.contexts or None,
    )
    metrics = [
        legal_correctness(judge),
        AnswerRelevancyMetric(model=judge, async_mode=False, threshold=THRESHOLDS["Answer Relevancy"]),
        PromptAlignmentMetric(
            prompt_instructions=OUTPUT_RULES, model=judge, async_mode=False, threshold=THRESHOLDS["Prompt Alignment"]
        ),
    ]
    if sample.contexts:  # faithfulness needs retrieved passages
        metrics.append(FaithfulnessMetric(model=judge, async_mode=False, threshold=THRESHOLDS["Faithfulness"]))
    for metric in metrics:
        metric.measure(case)
    scores = {metric.__name__: round(metric.score or 0.0, 3) for metric in metrics}
    norms = questions[question_index].get("norms", [])
    row = sample_row(sample, {**scores, "norm_recall": round(norm_recall(sample.answer, norms), 3)})
    report("deepeval_regression").append(row)
    failed = [f"{m.__name__} {m.score or 0:.2f} < {m.threshold} ({m.reason})" for m in metrics if not m.is_successful()]
    assert not failed, f"{sample.id} with prompt {prompt}: " + "; ".join(failed)
