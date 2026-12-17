"""The agent, end to end: deterministic tool checks and LLM-as-a-judge with RAGAS DiscreteMetric, per prompt.

For each question (`--eval-n`, jura_bot's curated set) and each system prompt (`--eval-prompts`) the real agent
answers once (hybrid retrieval, untraced, 4 answers at a time). Then:

1. `test_tool_calls` (deterministic, no judge): tool selection (`selection_recall`: the expected tools were
   called) and parameter accuracy (dates from the question, AGG time limits, valid search arguments), by the
   rules in `evaluation/tool_checks.py`.
2. `test_llm_judge` (RAGAS DiscreteMetric, judged by `--eval-judge` or the app's judge): tool use, legal outcome,
   the prompt's output rules and the overall response quality, each a discrete verdict with a reason.

The reports `agent_tool_checks` and `agent_llm_judge` in evaluation/results/ hold the scores per answer; the
terminal summary gives the means (pass rates) per system prompt, which compares the prompts.

Run:  deepeval test run tests/evals/test_agent.py --evals --eval-n 20 \
          --eval-prompts system,system_structured,system_minimal
"""

from __future__ import annotations

import json

import pytest

from jura_bot_compact.evaluation.harness import sample_row
from jura_bot_compact.evaluation.thresholds import TOOL_CHECKS
from jura_bot_compact.evaluation.tool_checks import check_tool_calls
from tests.evals.metrics import OUTPUT_RULES, PASSING, discrete_metrics

MIN_PARAMETER_ACCURACY = TOOL_CHECKS["parameter_accuracy"]


def answer_for(answers, prompt, question_index):
    return answers("hybrid", prompt)[question_index]


def test_tool_calls(prompt, question_index, answers, report):
    sample = answer_for(answers, prompt, question_index)
    result = check_tool_calls(sample.question, sample.tool_calls)
    scores = {k: result[k] for k in ("selection_recall", "parameter_accuracy", "calls", "search_calls")}
    report("agent_tool_checks").append(
        sample_row(sample, scores) | {k: result[k] for k in ("expected", "missing", "unexpected", "checked")}
    )
    problems = sorted({p for call in result["checked"] for p in call["problems"]})
    assert result["selection_recall"] == 1.0, f"missing tools: {result['missing']}"
    assert not result["unexpected"], f"unknown tools: {result['unexpected']}"
    assert result["parameter_accuracy"] >= MIN_PARAMETER_ACCURACY, f"inaccurate arguments: {problems}"


def test_llm_judge(prompt, question_index, answers, ragas_judge, report):
    sample = answer_for(answers, prompt, question_index)
    calls = "\n".join(
        f"{i}. {c['tool']}({json.dumps(c['args'], ensure_ascii=False)})" for i, c in enumerate(sample.tool_calls, 1)
    )
    inputs = {
        "question": sample.question,
        "answer": sample.answer,
        "reference": sample.reference,
        "tool_calls": calls or "(no tool calls)",
        "rules": "\n".join(f"- {rule}" for rule in OUTPUT_RULES),
    }
    verdicts, reasons = {}, {}
    for metric in discrete_metrics():
        result = metric.score(llm=ragas_judge, **{k: inputs[k] for k in metric.get_variables()})
        verdicts[metric.name], reasons[metric.name] = result.value, result.reason
    passed = {name: value in PASSING[name] for name, value in verdicts.items()}
    row = sample_row(sample, {f"{n}_pass": p for n, p in passed.items()}) | verdicts
    report("agent_llm_judge").append(row | {"reasons": {f"{n}_pass": r for n, r in reasons.items()}})
    failed = [f"{name}={verdicts[name]} ({reasons[name]})" for name, ok in passed.items() if not ok]
    if failed:
        pytest.fail(f"RAGAS DiscreteMetric verdicts: {', '.join(failed)}")
