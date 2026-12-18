"""Experiment E3: model comparison under the app's current settings, including the agent evaluation.

Factor: the chat model (`--eval-models`, the first is the reference: the app's default). Fixed: the default system
prompt, hybrid retrieval, the tools, the knowledge base, the embeddings and the judge (the app's judge for the
default model, so every model is judged by the same one; the judge model's own answers are marked
`self_judged` and its answer quality is cross-checked by a second judge).

Cases: jura_bot's 20 English questions (goldens with the expected answer) and the two tool cases q06, q07 of
rubric_cases.py, with hand-written tool labels in evaluation/agent_expectations.json. The reference model answers
`--repeats` times (its spread is the noise floor), the others once.

Three levels of the agent evaluation, plus RAG performance and cost:
1. tool selection: deterministic (called tools vs `expected_tools`: match, recall, precision, F1); diagnostic:
   RAGAS DiscreteMetric `tool_selection` (reasonable or not, with a reason);
2. parameter extraction: deterministic (`param_match` against `expected_params`, plus the rule checks);
   diagnostic: DiscreteMetric `parameter_extraction`;
3. answer quality: the six criteria of the answer-quality judge; plus DiscreteMetric `faithfulness_verdict`;
and RAGAS and DeepEval RAG metrics on the same answers (the model writes the search queries, so the context
metrics measure its retrieval behaviour too), cost and seconds per answer.

`--eval-scorers` picks the scorers (default all four: ragas, deepeval, verdicts, judge). The tool checks are
deterministic and always run. The 2026-12-18 baseline used `verdicts,judge` (what H4 names; E2 measured RAGAS
and DeepEval on the same kind of answers) and `--repeats 1` (the noise floor comes from E1/E2's repeats).

Run (baseline):  deepeval test run tests/evals/test_model_comparison.py --evals --repeats 1 --freeze-baseline \
    --eval-models anthropic/claude-haiku-5.5,deepseek/deepseek-v4.1-flash,google/gemini-3.1-flash-lite \
    --eval-scorers verdicts,judge --max-cost 0.6
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from jura_bot_compact.core import llm
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import EVALUATION_DIR, load_questions, rubric
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS, contexts_text, tool_calls_text
from jura_bot_compact.evaluation.harness import (
    answer_question,
    judge_settings,
    reference_text,
    sample_row,
    sample_texts,
)
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.evaluation.rubric_cases import TEST_CASES
from jura_bot_compact.evaluation.thresholds import AGENT
from jura_bot_compact.evaluation.tool_checks import check_tool_calls, labelled_checks
from tests.evals.conftest import option_list
from tests.evals.metrics import AGENT_PASSING, agent_discrete_metrics
from tests.evals.test_rag_session import deepeval_scores, ragas_scores

EXPERIMENT = "model_comparison"
TOOL_METRICS = [
    "tool_match",
    "selection_recall",
    "selection_precision",
    "selection_f1",
    "param_match",
    "parameter_accuracy",
]
VERDICT_METRICS = ["tool_selection_pass", "parameter_extraction_pass", "faithfulness_verdict_pass"]
RAG_METRICS = [
    "ragas:faithfulness",
    "ragas:answer_relevancy",
    "ragas:llm_context_precision_with_reference",
    "ragas:context_recall",
    "deepeval:Faithfulness",
    "deepeval:Answer Relevancy",
    "deepeval:Contextual Precision",
    "deepeval:Contextual Recall",
    "geval:Legal correctness",
]
METRICS = [*TOOL_METRICS, *VERDICT_METRICS, *RAG_METRICS, *QUALITY_METRICS, "cost", "seconds"]


def expectations() -> dict[str, dict[str, Any]]:
    path = EVALUATION_DIR / "agent_expectations.json"
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def cases() -> list[dict[str, Any]]:
    """jura_bot's English questions with their expected answer, and the rubric cases that need tools."""
    labels = expectations()
    items = [
        {"id": q["id"], "question": q["question"], "expected": reference_text(q), "set": "curated"}
        for q in load_questions("en")
    ]
    items += [
        {
            "id": c["id"],
            "question": c["question"],
            "expected": " ".join(c["key_aspects"]),
            "set": "rubric",
            **({"today": c["today"]} if "today" in c else {}),
        }
        for c in TEST_CASES
        if c["id"] in labels
    ]
    return [item | {"labels": labels.get(item["id"], {})} for item in items]


@pytest.fixture(scope="module")
def e3_rows(request, settings, kb, tracker, judge, ragas_judge, experiment) -> list[dict[str, Any]]:
    config = request.config
    models = option_list(config, "--eval-models")
    repeats = max(1, config.getoption("--repeats"))
    jobs = [
        (model, case, r) for model in models for case in cases() for r in range(repeats if model == models[0] else 1)
    ]
    cross_judge = llm.get_chat_model(judge_settings(replace(settings, model=judge.name)), tracker, "Eval: cross-check")

    def answer(model: str, case: dict[str, Any]):
        own = UsageTracker()  # per answer, so its cost is known; merged into the run's tracker afterwards
        sample = answer_question(
            case, kb, replace(settings, model=model, strategy="hybrid", system_prompt="system"), own
        )
        tracker.records.extend(own.records)
        return sample, round(own.total_cost, 5)

    answered = run_parallel([(f"{m}: {c['id']}#{r}", lambda m=m, c=c: answer(m, c)) for m, c, r in jobs])
    samples = [s for s, _ in answered]
    scorers = set(option_list(config, "--eval-scorers"))
    ragas = (
        ragas_scores(samples, [c for _, c, _ in jobs], settings, tracker)
        if "ragas" in scorers
        else [{} for _ in samples]
    )

    def score(i: int) -> dict[str, Any]:
        (sample, cost), (model, case, r) = answered[i], jobs[i]
        tools = labelled_checks(sample.tool_calls, case["labels"])
        rules = check_tool_calls(sample.question, sample.tool_calls)
        inputs = {
            "question": sample.question,
            "tool_calls": tool_calls_text(sample.tool_calls),
            "contexts": contexts_text(sample.contexts),
            "answer": sample.answer,
        }
        verdicts, reasons = {}, {}
        for metric in agent_discrete_metrics() if "verdicts" in scorers else []:
            try:
                result = metric.score(llm=ragas_judge, **{k: inputs[k] for k in metric.get_variables()})
                verdicts[metric.name], reasons[f"{metric.name}_pass"] = result.value, result.reason
            except Exception as exc:  # boundary: a failed judge call is a missing verdict
                verdicts[metric.name], reasons[f"{metric.name}_pass"] = None, f"judge error: {exc}"[:300]
        passed = {f"{n}_pass": None if v is None else v in AGENT_PASSING[n] for n, v in verdicts.items()}
        deep, deep_reasons = deepeval_scores(sample, case, judge) if "deepeval" in scorers else ({}, {})
        quality: dict[str, Any] = {"reasons": {}}
        if "judge" in scorers:
            quality = rubric.judge_quality(sample.question, sample.answer, judge.chat, [case["expected"]])
        self_judged = model == judge.name
        cross = (
            rubric.judge_quality(sample.question, sample.answer, cross_judge, [case["expected"]])["overall"]
            if self_judged and "judge" in scorers
            else None
        )
        return sample_row(sample, {}) | {
            "condition": model,
            "repeat": r,
            "set": case["set"],
            **{k: tools[k] for k in TOOL_METRICS if k in tools},
            "parameter_accuracy": rules["parameter_accuracy"],
            "params_missed": tools["params_missed"],
            **verdicts,
            **passed,
            **ragas[i],
            **{k: deep.get(k) for k in RAG_METRICS if k.startswith(("deepeval", "geval"))},
            **{k: v for k, v in quality.items() if k not in ("reasons", "aspect_recall")},
            "cost": cost,
            "self_judged": self_judged,
            "overall_crosscheck": cross,
            "reasons": reasons | deep_reasons | quality["reasons"],
            "texts": sample_texts(sample),
        }

    rows = run_parallel([(f"score {i}", lambda i=i: score(i)) for i in range(len(answered))])
    experiment(EXPERIMENT, "chat_model", METRICS).extend(rows)
    return rows


def model_ids(config: pytest.Config) -> list[str]:
    return option_list(config, "--eval-models")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "model" in metafunc.fixturenames:
        metafunc.parametrize("model", model_ids(metafunc.config))


def test_tool_calling(model, e3_rows):
    """Levels 1 and 2, deterministic: the share of answers with exactly the expected tools, and parameter match."""
    rows = [r for r in e3_rows if r["condition"] == model]
    assert rows, f"{model}: no answers"
    match = sum(bool(r["tool_match"]) for r in rows) / len(rows)
    params = [r["param_match"] for r in rows if r["param_match"] is not None]
    param_rate = sum(params) / len(params) if params else 1.0
    print(f"\n{model}: tool match {match:.2f}, param match {param_rate:.2f}")
    assert match >= AGENT["tool_match"], f"{model}: tool match {match:.2f} < {AGENT['tool_match']}"
    assert param_rate >= AGENT["param_match"], f"{model}: param match {param_rate:.2f} < {AGENT['param_match']}"
