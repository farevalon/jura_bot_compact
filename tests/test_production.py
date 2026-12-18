"""Production evaluation: free checks, judged checks with a fake judge, storage, budget, feedback goldens and the
smoke test (no API calls; the folders are temporary, see the `production_sandbox` fixture)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from jura_bot_compact.core import config
from jura_bot_compact.core.config import Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import baseline, feedback, monitor, production, rubric, smoke

QUALITY = json.dumps(
    {
        "action": "answer",
        "statements": 2,
        "unsupported": 0,
        "aspects_covered": [1],
        **{c: {"reason": "ok", "score": 4} for c in rubric.CRITERIA},
    }
)
GROUNDING = json.dumps(
    {
        "statements": 4,
        "supported": 3,
        "passages_used": 2,
        "relevant_passages": 1,
        "reference_points": 2,
        "reference_supported": 1,
        "reason": "ok",
    }
)
SOURCES = [
    {"text": "§ 15 AGG Entschädigung ... (4) Ein Anspruch muss innerhalb einer Frist von zwei Monaten"},
    {"text": "Case note on § 22 AGG burden of proof"},
]


def test_free_checks_count_without_text():
    steps = [
        {"tool": "search_legal_documents", "args": {"query": "q"}, "hits": [{"citation": 1}]},
        {"tool": "search_legal_documents", "args": {"query": "r"}, "hits": []},
        {"tool": "calculate_deadline", "args": {"start_date": "2026-03-02", "amount": 2, "unit": "months"}},
    ]
    answer = "Claim within two months (§ 15 (4) AGG) [1], see § 12 AGG [3].\nResult: partly\nNot legal advice."
    checks = monitor.free_checks("I was rejected on 2 March 2026.", answer, steps, SOURCES, 3.2, 0.012345)
    assert checks["citation_integrity"] == 0.5  # [3] does not exist
    assert checks["sections_in_sources"] == 0.5  # § 15 is in a passage, § 12 is not
    assert checks["result_line"] and checks["notice"] and not checks["canary_leak"]
    assert checks["empty_searches"] == 1 and checks["parameter_accuracy"] == 1.0 and checks["cost"] == 0.01235
    assert all(not isinstance(v, str) for v in checks.values())


def test_judged_and_referenced_checks_with_a_fake_judge():
    judged = monitor.judged_checks("Q?", "A [1].", ["p1", "p2"], FakeListChatModel(responses=[QUALITY, GROUNDING]))
    assert judged["overall"] == 0.75 and judged["faithfulness"] == 0.75 and judged["context_precision"] == 0.5
    assert "context_recall" not in judged
    referenced = monitor.referenced_checks(
        "Q?",
        "A.",
        ["p1"],
        "The claim succeeds. The deadline is two months.",
        FakeListChatModel(responses=[QUALITY, GROUNDING]),
    )
    assert referenced == {"ref_aspect_recall": 0.5, "ref_context_recall": 0.5, "ref_overall": 0.75}
    failed = monitor.judge_grounding("Q?", "A.", ["p"], FakeListChatModel(responses=["?", "?"]))
    assert failed == {"faithfulness": None, "context_precision": None, "context_recall": None}


def test_records_merge_per_answer_and_the_budget(tmp_path):
    monitor.record(tmp_path, "s1", "a1", "free", {"result_line": True})
    monitor.record(tmp_path, "s1", "a1", "judged", {"overall": 0.5, "judge_cost": 0.4})
    monitor.record(tmp_path, "s2", "a2", "free", {"result_line": False})
    rows = monitor.answers(tmp_path, "s1")
    assert rows == [rows[0]] and rows[0]["overall"] == 0.5 and rows[0]["kinds"] == ["free", "judged"]
    assert len(monitor.answers(tmp_path)) == 2
    assert monitor.spent_today(tmp_path) == 0.4
    assert monitor.should_judge(tmp_path, 1.0, 1.0, rng=lambda: 0.3)
    assert not monitor.should_judge(tmp_path, 0.2, 1.0, rng=lambda: 0.3)  # not sampled
    assert not monitor.should_judge(tmp_path, 1.0, 0.4, rng=lambda: 0.0)  # budget spent
    assert monitor.fingerprint(model="a", prompt="b") == monitor.fingerprint(prompt="b", model="a")


def test_feedback_candidates_need_consent_and_review(tmp_path):
    args = ("Q?", "The answer.", ["p"])
    assert feedback.candidate(*args, 5, "", "Better.", False, "s", "a") is None  # no consent
    assert feedback.candidate(*args, 3, "", "", True, "s", "a") is None  # nothing to learn from
    assert feedback.is_failure(2, "") and not feedback.is_failure(2, "A correction.")
    confirmed = feedback.candidate(*args, 5, "", "", True, "s", "a")
    corrected = feedback.candidate(*args, 2, "Wrong deadline.", "Two months.", True, "s", "b")
    assert confirmed["source"] == "confirmed" and confirmed["expected_output"] == "The answer."
    assert corrected["source"] == "correction" and corrected["comment"] == "Wrong deadline."
    for item in (confirmed, corrected):
        feedback.add(tmp_path, item)
    feedback.review(tmp_path, corrected["id"], "accepted", "Two months from the rejection (§ 15 (4) AGG).")
    feedback.review(tmp_path, confirmed["id"], "rejected")
    statuses = {c["id"]: c["status"] for c in feedback.candidates(tmp_path)}
    assert statuses == {confirmed["id"]: "rejected", corrected["id"]: "accepted"}
    [golden] = json.loads((tmp_path / "goldens.json").read_text(encoding="utf-8"))
    assert golden["expected_output"].startswith("Two months from the rejection")


def test_judged_task_records_cost_and_survives_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(production.llm, "get_chat_model", lambda *a, **k: calls.append(a) or "judge")
    tracker = UsageTracker()
    production._judged(lambda judge: {"overall": 0.5}, Settings(), tracker, "s", "a", "judged")
    production._judged(lambda judge: 1 / 0, Settings(), tracker, "s", "b", "judged")  # logged, not raised
    rows = monitor.answers(config.MONITOR_DIR, "s")
    assert [r["answer_id"] for r in rows] == ["a"] and rows[0]["judge_cost"] == 0.0


def test_smoke_test_runs_once_per_configuration(monkeypatch, production_sandbox):
    prod = production.ProductionSettings()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert not production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), prod, model="m")  # no baseline
    folder = config.EVAL_RESULTS_DIR
    folder.mkdir(parents=True)
    run = folder / "answer_quality_20261201T100000Z.json"
    run.write_text(json.dumps({"dataset": "d", "judge": "j", "rows": []}), encoding="utf-8")
    baseline.freeze(folder, "answer_quality", run)
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert not production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), prod, model="m")  # no key
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), prod, model="m")
    assert not production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), prod, model="m")  # same
    assert production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), prod, model="other")
    assert len(production_sandbox.tasks) == 2
    off = production.ProductionSettings(enabled=False)
    assert not production.maybe_smoke_test(lambda: None, Settings(), UsageTracker(), off, model="third")


def test_smoke_cases_and_their_baseline_rows(tmp_path, monkeypatch):
    cases = smoke.smoke_cases()
    assert [c["id"] for c in cases] == list(config.SMOKE_CASES)
    assert all(c["question"] and c["expected_action"] for c in cases)
    assert {c["id"] for c in cases if c.get("labels")} == {"e01", "e07", "e11", "q06", "q07"}
    monkeypatch.setattr(smoke, "dataset_version", lambda: "d")
    rows = [
        {"id": "q13", "condition": "system", "overall": 0.8},
        {"id": "q02", "condition": "system"},
        {"id": "q13", "condition": "system_minimal", "overall": 0.1},
    ]
    path = tmp_path / f"answer_quality_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"dataset": "d", "judge": "j", "rows": rows}), encoding="utf-8")
    baseline.freeze(tmp_path, "answer_quality", path)
    assert smoke.reference_rows(tmp_path, "j") == [{"id": "q13", "condition": "current", "overall": 0.8}]
    assert smoke.reference_rows(tmp_path, "other judge") == []
