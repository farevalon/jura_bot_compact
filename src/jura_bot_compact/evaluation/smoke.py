"""The production smoke test: 8 frozen baseline cases, run automatically when the app's configuration changes.

Production checks run on real questions, whose difficulty drifts, so they cannot be compared with the baseline
directly. The smoke set holds the questions fixed (`config.SMOKE_CASES`: three of jura_bot's questions, three
tool cases and two guardrail cases) and is scored like the baseline: the answer-quality judge, tool selection and
parameters against the labels, the guardrail. Its rows are paired case by case with the baseline runs of E1
(answer_quality, prompt `system`) and E3 (model_comparison, the reference model), which gives a paired difference
and a non-inferiority verdict per metric.

It runs in a background thread the first time the app starts with a new configuration fingerprint (model,
prompt, retrieval, knowledge base, embeddings), never per answer; it costs about $0.10.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jura_bot_compact.core import diagnostics
from jura_bot_compact.core.config import SMOKE_CASES, Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import EVALUATION_DIR, baseline, dataset_version, load_questions, rubric
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS, compare_with_baseline
from jura_bot_compact.evaluation.harness import answer_question, reference_text, write_report
from jura_bot_compact.evaluation.rubric_cases import TEST_CASES
from jura_bot_compact.evaluation.tool_checks import labelled_checks

SUITE = "smoke_test"
STATE = "smoke_state.json"  # the fingerprint of the last smoke test, next to the run files
METRICS = [*QUALITY_METRICS, "tool_match", "param_match", "guardrail_correct"]


def smoke_cases() -> list[dict[str, Any]]:
    """The frozen cases with their reference, labels and expected action."""
    labels = json.loads((EVALUATION_DIR / "agent_expectations.json").read_text(encoding="utf-8"))["items"]
    jura = {q["id"]: q for q in load_questions("en")}
    rubric_cases = {c["id"]: c for c in TEST_CASES}
    cases = []
    for case_id in SMOKE_CASES:
        if case_id in jura:
            q = jura[case_id]
            cases.append(
                {
                    "id": case_id,
                    "question": q["question"],
                    "key_aspects": [reference_text(q)],
                    "expected_action": "answer",
                }
            )
        elif case_id in rubric_cases:
            cases.append(dict(rubric_cases[case_id]))
        cases[-1]["labels"] = labels.get(case_id)
    return cases


def needs_run(folder: Path, print_: str) -> bool:
    """True when the configuration fingerprint differs from the one of the last smoke test."""
    path = folder / STATE
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("fingerprint") != print_
    except (OSError, ValueError):
        return True


def mark_run(folder: Path, print_: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STATE).write_text(json.dumps({"fingerprint": print_}), encoding="utf-8")


def run(kb: Any, settings: Settings, judge: Any, tracker: UsageTracker, folder: Path, print_: str) -> Path:
    """Answer and score the smoke cases with the app's settings; save the run with its comparison to baseline."""
    mark_run(folder, print_)  # first, so a failing run is not retried on every start
    rows = []
    for case in smoke_cases():
        sample = answer_question(case, kb, settings, tracker)
        quality = rubric.judge_quality(case["question"], sample.answer, judge, case.get("key_aspects"))
        row = {
            "id": case["id"],
            "condition": "current",
            "repeat": 0,
            **{k: quality[k] for k in [*QUALITY_METRICS, "action"]},
            **rubric.guardrail_flags(case["expected_action"], quality["action"]),
        }
        if case.get("labels"):
            checks = labelled_checks(sample.tool_calls, case["labels"])
            row |= {"tool_match": checks["tool_match"], "param_match": checks["param_match"]}
        rows.append(row)
    judge_name = getattr(judge, "model_name", "") or getattr(judge, "model", "")
    comparison = compare_with_baseline(rows, reference_rows(folder, judge_name), METRICS)
    meta = {"experiment": SUITE, "judge": judge_name, "fingerprint": print_, "comparison": comparison}
    return write_report(folder, SUITE, rows, tracker, meta=meta)


def reference_rows(folder: Path, judge: str) -> list[dict[str, Any]]:
    """The baseline rows of the smoke cases: E1's `system` answers and E3's reference-model answers, relabelled as
    condition "current" so they pair with the smoke rows."""
    rows = []
    for experiment, condition in (("answer_quality", "system"), ("model_comparison", None)):
        base, why = baseline.baseline_rows(folder, experiment, dataset_version(), judge)
        if why or not base:
            continue
        reference = condition or diagnostics.condition_of(base[0])
        rows += [
            r | {"condition": "current"}
            for r in base
            if diagnostics.condition_of(r) == reference and r.get("id") in SMOKE_CASES
        ]
    return rows
