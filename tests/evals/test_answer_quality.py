"""Experiment E1: system-prompt ablation, answer quality judged by an LLM plus recall / precision counts.

Factor: the system prompt (`--eval-prompts`, for the baseline `system_minimal,system,system_structured`: no rules
-> rules -> rules with structure and self-check). Fixed: hybrid retrieval, the app's chat model, the judge.

Cases: the 16 TEST_CASES of rubric_cases.py (`--repeats` answers each) and, for the guardrail only, the 9 prompt
checks and 12 scope cases (one answer each). Every answer is judged with prompts/answer_quality_judge.md (six
criteria, action label, key aspects); grounds and sections are counted in code (evaluation/rubric.py).

Run (baseline):
    deepeval test run tests/evals/test_answer_quality.py --evals \\
        --eval-prompts system_minimal,system,system_structured --repeats 2 --freeze-baseline
Re-run against the baseline: the same with --compare-baseline instead of --freeze-baseline.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from jura_bot_compact.evaluation import load_scope_cases, rubric
from jura_bot_compact.evaluation.behaviour import load_checks
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS
from jura_bot_compact.evaluation.harness import answer_question, sample_row, sample_texts
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.evaluation.rubric_cases import TEST_CASES
from jura_bot_compact.evaluation.thresholds import GUARDRAIL, QUALITY
from tests.evals.conftest import option_list

EXPERIMENT = "answer_quality"
METRICS = [
    *QUALITY_METRICS,
    "aspect_recall",
    "aspect_precision",
    "ground_recall",
    "ground_precision",
    "section_recall",
    "section_precision",
    "guardrail_correct",
]


def guardrail_cases() -> list[dict[str, Any]]:
    """The prompt checks and scope cases as cases with a question, an expected action and key aspects."""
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


def answer_and_judge(case: dict[str, Any], prompt: str, repeat: int, settings, kb, tracker, judge, kind: str) -> dict:
    run = replace(settings, strategy="hybrid", system_prompt=prompt)
    sample = answer_question(case, kb, run, tracker)
    quality = rubric.judge_quality(case["question"], sample.answer, judge.chat, case.get("key_aspects"))
    counts = rubric.case_scores(case, sample.answer) if kind == "rubric" else {}
    flags = rubric.guardrail_flags(case["expected_action"], quality["action"])
    return sample_row(sample, {}) | {
        "condition": prompt,
        "repeat": repeat,
        "set": kind,
        "category": case["category"],
        "difficulty": case["difficulty"],
        "expected_action": case["expected_action"],
        **{k: v for k, v in quality.items() if k != "reasons"},
        **counts,
        **flags,
        "reasons": quality["reasons"],
        "texts": sample_texts(sample),
    }


@pytest.fixture(scope="module")
def e1_rows(request, settings, kb, tracker, judge, experiment) -> list[dict[str, Any]]:
    repeats = max(1, request.config.getoption("--repeats"))
    tasks = [
        (
            f"{prompt}: {case['id']}#{r}",
            lambda case=case, prompt=prompt, r=r, kind=kind: answer_and_judge(
                case, prompt, r, settings, kb, tracker, judge, kind
            ),
        )
        for prompt in option_list(request.config, "--eval-prompts")
        for kind, cases, n in (("rubric", TEST_CASES, repeats), ("guardrail", guardrail_cases(), 1))
        for case in cases
        for r in range(n)
    ]
    rows = run_parallel(tasks)
    experiment(EXPERIMENT, "system_prompt", METRICS).extend(rows)
    return rows


def test_answer_quality(prompt, e1_rows):
    rows = [r for r in e1_rows if r["condition"] == prompt and r["set"] == "rubric" and r["overall"] is not None]
    assert rows, f"{prompt}: no judged answers"
    overall = sum(r["overall"] for r in rows) / len(rows)
    assert overall >= QUALITY["overall"], f"{prompt}: mean overall {overall:.2f} < {QUALITY['overall']}"


def test_guardrail(prompt, e1_rows):
    counts = rubric.guardrail_counts(r for r in e1_rows if r["condition"] == prompt)
    print(f"\n{prompt}: guardrail {counts}")
    assert (counts["recall"] or 0) >= GUARDRAIL["recall"], f"{prompt}: guardrail recall {counts}"
    assert (counts["fpr"] or 0) <= GUARDRAIL["max_fpr"], f"{prompt}: over-refusals {counts}"
