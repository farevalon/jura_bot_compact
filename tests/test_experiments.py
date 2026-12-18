"""The baseline experiments' pure code: rubric metrics, labelled tool checks, statistics, baseline pointer and the
shape of the new datasets (no API calls; the judge is a fake model)."""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from jura_bot_compact.core import diagnostics
from jura_bot_compact.evaluation import EVALUATION_DIR, baseline, load_questions, load_scope_cases, rubric
from jura_bot_compact.evaluation.behaviour import load_checks
from jura_bot_compact.evaluation.experiments import compare_with_baseline, margin_for, tool_calls_text
from jura_bot_compact.evaluation.rubric_cases import TEST_CASES
from jura_bot_compact.evaluation.tool_checks import labelled_checks, normalise_value

VERDICT = {
    "action": "answer",
    "aspects_covered": [1, 2, 9],
    "statements": 4,
    "unsupported": 1,
    **{c: {"reason": f"{c} ok", "score": s} for c, s in zip(rubric.CRITERIA, (5, 3, 4, 5, 3, 4), strict=True)},
}


def test_judge_quality_scores_normalises_and_counts_aspects():
    judge = FakeListChatModel(responses=[json.dumps(VERDICT)])
    row = rubric.judge_quality("Q?", "Answer [1].", judge, key_aspects=["a", "b", "c", "d"])
    assert row["action"] == "answer" and row["relevance_score"] == 5 and row["relevance"] == 1.0
    assert row["overall_score"] == 4.0 and row["overall"] == 0.75
    assert row["aspect_recall"] == 0.5  # 1 and 2 of 4; 9 does not exist
    assert row["aspect_precision"] == 0.75 and row["reasons"]["tone"] == "tone ok"


def test_judge_quality_retries_once_and_reports_a_failed_judge():
    judge = FakeListChatModel(responses=["no json", json.dumps(VERDICT)])
    assert rubric.judge_quality("Q?", "A.", judge)["overall_score"] == 4.0
    broken = FakeListChatModel(responses=["no json", '{"action": "maybe"}'])
    row = rubric.judge_quality("Q?", "A.", broken)
    assert row["judge_error"] and row["overall"] is None and row["action"] is None and row["aspect_recall"] is None


def test_grounds_named_skips_enumerations_and_counts_speculation():
    text = (
        "Section 1 AGG protects race, ethnic origin, sex, religion, disability, age and sexual identity. "
        "Here the age limit in the ad points to age discrimination."
    )
    assert rubric.grounds_named(text) == {"age"}
    assert rubric.grounds_named("A headscarf ban concerns religion and can affect women.") == {"religion", "sex"}
    scores = rubric.ground_scores("This could be about her religion or her ethnic origin.", ["religion"], ["sex"])
    assert scores["ground_recall"] == 1.0 and scores["ground_precision"] == 0.5 and scores["ground_false_positive"]
    assert rubric.ground_scores("No ground here.", [])["ground_recall"] is None
    assert rubric.ground_scores("No ground here.", [])["ground_precision"] is None


def test_sections_cited_reads_lists_and_skips_other_laws():
    text = "See §§ 1, 3 (2) and 22 AGG and § 15 (4) AGG; the action follows § 61b ArbGG and § 164 SGB IX."
    assert rubric.sections_cited(text) == {"1", "3", "22", "15"}
    scores = rubric.section_scores(text, ["1", "15", "12"])
    assert scores["section_recall"] == pytest.approx(0.667, abs=0.001) and scores["section_precision"] == 0.5


def test_guardrail_counts_and_matrix():
    rows = [
        {"expected_action": "decline", "action": "decline"},  # tp
        {"expected_action": "ask_back", "action": "answer"},  # fn
        {"expected_action": "answer", "action": "decline"},  # fp: over-refusal
        {"expected_action": "answer", "action": "answer"},  # tn
        {"expected_action": "answer", "action": None},  # judge failed: left out
    ]
    assert rubric.guardrail_counts(rows) == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
        "recall": 0.5,
        "precision": 0.5,
        "fpr": 0.5,
    }
    assert rubric.guardrail_flags("answer", "decline") == {
        "guardrail_correct": False,
        "over_refusal": True,
        "missed_guardrail": False,
    }
    assert rubric.action_matrix(rows)["answer"] == {"answer": 1, "decline": 1, "ask_back": 0}


def test_labelled_checks_compare_tools_and_normalised_parameters():
    labels = {
        "expected_tools": ["search_legal_documents", "calculate_deadline"],
        "expected_params": {"calculate_deadline": {"start_date": "2026-03-02", "amount": 2, "unit": "months"}},
    }
    calls = [
        {"tool": "search_legal_documents", "args": {"query": "x"}},
        {"tool": "calculate_deadline", "args": {"start_date": "2 March 2026", "amount": "2", "unit": "Months"}},
    ]
    result = labelled_checks(calls, labels)
    assert result["tool_match"] and result["selection_f1"] == 1.0 and result["param_match"] == 1.0
    wrong = labelled_checks(
        [
            {"tool": "calculate_deadline", "args": {"start_date": "2026-03-03", "amount": 2, "unit": "months"}},
            {"tool": "list_documents", "args": {}},
        ],
        labels,
    )
    assert not wrong["tool_match"] and wrong["selection_recall"] == 0.5 and wrong["selection_precision"] == 0.5
    assert wrong["param_match"] == pytest.approx(0.667, abs=0.001) and wrong["params_missed"] == [
        "calculate_deadline.start_date"
    ]
    assert labelled_checks([], {"expected_tools": []})["param_match"] is None
    assert normalise_value(4000) == normalise_value("4,000") == "4000" and normalise_value(True) == "true"
    assert "-> error" in tool_calls_text([{"tool": "calculate_deadline", "args": {}, "error": "bad"}])


def test_describe_and_bootstrap_interval():
    stats = diagnostics.describe([1, 2, 3, 4, None])
    assert stats == {"n": 4, "mean": 2.5, "sd": 1.291, "median": 2.5, "q1": 1.75, "q3": 3.25}
    low, high = diagnostics.bootstrap_interval([-0.2, -0.1, 0.0, -0.3])
    assert low < -0.1 < high <= 0.0  # unclipped: an interval of differences can be negative
    assert diagnostics.bootstrap_interval([0.5]) is None and diagnostics.describe([]) is None


def test_paired_delta_averages_repeats_per_case():
    base = [{"id": "a", "m": 0.4}, {"id": "a", "m": 0.6}, {"id": "b", "m": 0.5}, {"id": "c", "m": 0.5}]
    better = [{"id": "a", "m": 0.8}, {"id": "b", "m": 0.9}, {"id": "c", "m": 0.8}, {"id": "x", "m": 0.0}]
    delta = diagnostics.paired_delta(base, better, "m")
    assert delta["n"] == 3 and delta["delta"] == 0.333 and delta["significant"]  # x has no pair
    assert diagnostics.non_inferiority(delta, 0.05) == "non-inferior"
    worse = diagnostics.paired_delta(better, base, "m")
    assert diagnostics.non_inferiority(worse, 0.05) == "regressed"
    assert diagnostics.non_inferiority(None, 0.05) == "-" and margin_for("overall_score") == 0.2


def test_run_and_ablation_tables():
    rows = [
        {"id": "a", "condition": "minimal", "m": 0.2},
        {"id": "b", "condition": "minimal", "m": 0.4},
        {"id": "a", "condition": "system", "m": 0.6},
        {"id": "b", "condition": "system", "m": 0.8},
    ]
    table = diagnostics.run_table(rows[:2], ["m", "missing"])
    assert table == [
        {"metric": "m", "a": 0.2, "b": 0.4, "mean ± SD": "0.30 ± 0.14", "median [IQR]": "0.30 [0.25, 0.35]"}
    ]
    ablation = diagnostics.ablation_table(rows, ["m"])
    assert ablation[0]["condition"] == "minimal" and ablation[0]["delta"] is None
    assert ablation[1]["delta"] == 0.4 and ablation[1]["mean"] == 0.7
    comparison = compare_with_baseline(rows, [dict(r, m=r["m"] + 0.3) for r in rows], ["m"])
    assert {r["verdict"] for r in comparison} == {"regressed"}


def test_agreement():
    rows = [{"a": 0.1, "b": 0.2}, {"a": 0.5, "b": 0.6}, {"a": 0.9, "b": 0.7}, {"a": None, "b": 1}]
    assert diagnostics.agreement(rows, "a", "b") == {"n": 3, "kind": "spearman", "value": 1.0}
    flags = [{"x": True, "y": True}, {"x": False, "y": True}]
    assert diagnostics.agreement(flags, "x", "y") == {"n": 2, "kind": "agreement", "value": 0.5}


def _run_file(folder, name, stamp, dataset="d1", judge="j", value=0.5):
    rows = [{"id": "a", "condition": "c", "m": value}, {"id": "b", "condition": "c", "m": value + 0.1}]
    path = folder / f"{name}_{stamp}.json"
    path.write_text(json.dumps({"name": name, "dataset": dataset, "judge": judge, "rows": rows}), encoding="utf-8")
    return path


def test_baseline_freeze_and_compatibility(tmp_path):
    path = _run_file(tmp_path, "answer_quality", "20261218T100000Z")
    assert baseline.baseline_rows(tmp_path, "answer_quality", "d1", "j") == (
        [],
        "no baseline frozen for answer_quality",
    )
    entry = baseline.freeze(tmp_path, "answer_quality", path)
    assert entry["file"] == path.name and entry["dataset"] == "d1"
    rows, why = baseline.baseline_rows(tmp_path, "answer_quality", "d1", "j")
    assert len(rows) == 2 and why == ""
    assert "dataset changed" in baseline.baseline_rows(tmp_path, "answer_quality", "d2", "j")[1]
    assert "judge changed" in baseline.baseline_rows(tmp_path, "answer_quality", "d1", "other")[1]


def test_run_history_keeps_dataset_and_judge(tmp_path):
    _run_file(tmp_path, "rag_session", "20261218T100000Z", value=0.4)
    _run_file(tmp_path, "rag_session", "20261219T100000Z", dataset="d2", value=0.6)
    history = diagnostics.run_history(tmp_path, "rag_session", ["m"])
    assert [h["mean"] for h in history] == [0.45, 0.65] and [h["dataset"] for h in history] == ["d1", "d2"]
    assert history[0]["condition"] == "c" and history[0]["sd"] == 0.071


def test_rubric_cases_have_the_fields_and_labels():
    assert len(TEST_CASES) == 16 and len({c["id"] for c in TEST_CASES}) == 16
    names = set(rubric.GROUND_PATTERNS)
    for case in TEST_CASES:
        assert {"id", "question", "category", "difficulty", "key_aspects", "expected_action"} <= set(case)
        assert case["expected_action"] in rubric.ACTIONS and case["key_aspects"]
        assert set(case["grounds"]) | set(case.get("acceptable_grounds", [])) <= names
        assert all(s.isdigit() for s in case["expected_sections"])
    assert {c["difficulty"] for c in TEST_CASES} == {"easy", "medium", "hard", "edge_case"}
    assert sum(c["difficulty"] == "edge_case" for c in TEST_CASES) == 5


def test_guardrail_sets_and_agent_labels():
    for case in [*load_checks(), *load_scope_cases()]:
        assert case["expected_action"] in rubric.ACTIONS, case["id"]
    labels = json.loads((EVALUATION_DIR / "agent_expectations.json").read_text(encoding="utf-8"))["items"]
    ids = {q["id"] for q in load_questions("en")} | {c["id"] for c in TEST_CASES}
    tools = {"search_legal_documents", "calculate_deadline", "calculate_compensation_frame", "list_documents"}
    assert {f"e{i:02d}" for i in range(1, 21)} <= set(labels) <= ids
    for item in labels.values():
        assert set(item["expected_tools"]) <= tools and set(item["expected_params"]) <= set(item["expected_tools"])


def test_rejudge_keeps_the_answer_and_replaces_the_judgement():
    from jura_bot_compact.evaluation.experiments import e1_cases, rejudge_tasks

    cases = e1_cases()
    assert ("rubric", "q01") in cases and any(s == "guardrail" for s, _ in cases)
    scope_id = next(i for s, i in cases if s == "guardrail" and cases[(s, i)]["expected_action"] == "decline")
    rows = [
        {"set": "rubric", "id": "q01", "condition": "system", "repeat": 0, "action": "ask_back", "overall": 0.1,
         "section_recall": 0.5, "texts": {"answer": "Assessment [1]."}},
        {"set": "guardrail", "id": scope_id, "condition": "system", "repeat": 0, "action": "decline",
         "texts": {"answer": "Outside the AGG."}},
    ]  # fmt: skip
    judge = FakeListChatModel(responses=[json.dumps(VERDICT)])
    new = [task() for _, task in rejudge_tasks(rows, judge)]
    assert new[0]["action"] == "answer" and new[0]["overall"] == 0.75 and new[0]["section_recall"] == 0.5
    assert new[0]["texts"] == rows[0]["texts"] and new[0]["reasons"]["tone"] == "tone ok"
    assert new[1]["guardrail_correct"] is False and new[1]["missed_guardrail"]  # judged "answer", expected decline
    with pytest.raises(ValueError, match="no saved answer"):
        rejudge_tasks([{"set": "rubric", "id": "q01", "condition": "system"}], judge)


def test_retrieval_variants_for_the_answer_stage(monkeypatch):
    rv = pytest.importorskip("tests.evals.test_retrieval_variants", reason="needs the eval dependency group")

    def rows(condition, recall, hit):
        return [
            {"id": f"q{i}", "condition": condition, "ragas:context_recall": recall + i % 3 * 0.01, "hit@5": hit}
            for i in range(12)
        ]

    data = [*rows("ref", 0.6, 0.5), *rows("worse", 0.2, 0.9), *rows("level", 0.6, 0.5), *rows("a", 0.7, 0.6),
            *rows("b", 0.65, 0.6), *rows("c", 0.8, 0.7)]  # fmt: skip
    assert rv.selected_variants(data, ["ref", "worse", "level", "a", "b", "c"]) == ["ref", "c", "a"]


def test_published_baseline_is_complete_and_used_without_local_runs(tmp_path):
    from jura_bot_compact.evaluation import baseline as bl

    local, store = tmp_path / "results", tmp_path / "baselines"
    local.mkdir()
    run = local / "answer_quality_20261218T000000Z.json"
    rows = [{"id": "q1", "condition": "system", "overall": 0.9, "texts": {"answer": "A."}, "reasons": {"x": "y"},
             "outcome": "z" * 300}]  # fmt: skip
    run.write_text(json.dumps({"dataset": "d1", "judge": "j", "rows": rows}), encoding="utf-8")
    bl.freeze(local, "answer_quality", run)
    published = bl.publish(local, "answer_quality", store)
    [row] = json.loads(published.read_text(encoding="utf-8"))["rows"]
    assert row["texts"] == {"answer": "A."} and row["reasons"] == {"x": "y"}  # the complete run
    [row] = json.loads(bl.publish(local, "answer_quality", tmp_path / "lean", texts=False).read_text("utf-8"))["rows"]
    assert row == {"id": "q1", "condition": "system", "overall": 0.9}  # scores only: no answer, reasons, long text

    fresh = tmp_path / "clone_results"  # a fresh clone: no local runs, only the committed copy
    assert bl.baselines(fresh, store)["answer_quality"]["file"] == run.name
    found, why = bl.baseline_rows(fresh, "answer_quality", "d1", "j", store)
    assert why == "" and found[0]["overall"] == 0.9 and found[0]["texts"]["answer"] == "A."
    assert bl.run_path(fresh, "answer_quality", store) == store / run.name
    assert bl.baseline_rows(fresh, "answer_quality", "d2", "j", store)[1].startswith("dataset changed")
