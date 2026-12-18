"""Human evaluation: survey scoring and statistics, the survey under answers and per session, the expert review
and the human ratings in the production views. No network."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from jura_bot_compact.evaluation import baseline, monitor, survey
from tests.test_app import assessed_session, isolated  # noqa: F401


def test_items_scales_and_questionnaires():
    items = [survey.rotating_item(f"answer-{i}") for i in range(400)]
    assert survey.rotating_item("a1") == survey.rotating_item("a1") and set(items) == set(survey.QUALITY_ITEMS)
    assert survey.unit(1) == 0.0 and survey.unit(5) == 1.0 and survey.unit(0) is None and survey.unit(True) is None
    summary = survey.likert_summary([5, 4, 4, 2, 0, None])
    assert (summary["n"], summary["median"], summary["top2"]) == (4, 4.0, 0.75) and summary["low"] <= summary["mean"]
    assert survey.likert_summary([])["n"] == 0
    assert survey.umux_lite(7, 7) == {"umux_lite": 100.0, "sus_equivalent": 87.9}
    assert survey.sus([3] * 10) == 50.0 and survey.sus([5, 1] * 5) == 100.0
    with pytest.raises(ValueError):
        survey.sus([3] * 9)
    assert survey.cronbach_alpha([[1, 1], [3, 3], [5, 5]]) == 1.0 and survey.cronbach_alpha([[1, 2]]) is None
    assert {survey.with_umux(f"s{i}") for i in range(50)} == {True, False}


def test_agreement_statistics():
    assert survey.krippendorff_alpha({"a": [1, 1], "b": [3, 3], "c": [5, 5]}) == 1.0
    assert survey.krippendorff_alpha({"a": [1, 5], "b": [5, 1], "c": [3, 3]}) < 0
    assert survey.krippendorff_alpha({"a": [4]}) is None
    assert survey.weighted_kappa([(1, 1), (3, 3), (5, 5)]) == 1.0 and survey.weighted_kappa([(1, 1)]) is None
    rows = [{"h_clarity": h, "clarity_score": j} for h, j in [(5, 5), (4, 5), (2, 3), (1, 1)]]
    [clarity] = [a for a in survey.judge_agreement(rows) if a["criterion"] == "clarity"]
    assert clarity["n"] == 4 and clarity["within_one"] == 1.0 and clarity["bias"] == 0.5 and clarity["rho"] > 0.9
    rated = [{"stars": s, "overall": o, "result_line": r} for s, o, r in [(5, 0.9, True), (4, 0.8, True),
                                                                         (2, 0.4, False), (1, 0.3, False)]]  # fmt: skip
    drivers = survey.drivers(rated, "stars", ["overall", "result_line", "missing"])
    assert next(d["feature"] for d in drivers) in ("overall", "result_line") and len(drivers) == 2
    rows = [{"stars": 2, "h_reasons": ["too_long", "sources"]}, {"h_reasons": ["too_long"]}, {}]
    assert survey.reason_counts(rows)["too_long"] == 2 and survey.response_rate(rows) == pytest.approx(0.333, 0.01)
    assert survey.human_columns([{"stars": 5, "h_trust": 1}])[0] | {} == {"stars": 5, "h_trust": 1, "csat": 1.0,
                                                                       "hu_trust": 0.0}  # fmt: skip


def _rows(n=30):
    return [
        {"id": f"q{i % 10:02d}", "condition": c, "repeat": i // 10, "clarity_score": 4, "action": "answer",
         "texts": {"answer": f"Answer {i} {c}."}}
        for i in range(n) for c in ("a", "b", "c")
    ] + [{"id": "q99", "condition": "a", "repeat": 0}]  # fmt: skip  # no saved answer: never sampled


def _likert_review(key, reviewer="expert-1", value=4, **extra):
    condition, qid, repeat = key.split("|")
    review = {"reviewer": reviewer, "run": "r1", "key": key, "condition": condition, "id": qid,
              "repeat": int(repeat), "seconds": 60, **extra}  # fmt: skip
    return review | {survey.field(i): value for i in survey.EXPERT_ITEMS}


def test_baseline_sample_reviews_and_summaries(tmp_path):
    order = survey.baseline_sample(_rows(), size=12, duplicates=3, condition="")
    assert len(order) == 15 and len(set(order)) == 12 and set(order[12:]) <= set(order[:12])
    assert {k.split("|")[0] for k in order[:12]} == {"a", "b", "c"} and not any("q99" in k for k in order)
    assert survey.baseline_sample(_rows(), size=12, duplicates=3, condition="") == order  # the same for everyone
    for reviewer in ("e1", "e2"):
        for k in order[:3]:
            survey.save_review(tmp_path, "answer_quality", _likert_review(k, reviewer))
    reviews = survey.load_reviews(tmp_path, "answer_quality", "r1")
    assert len(reviews) == 6 and survey.load_reviews(tmp_path, "answer_quality", "other") == []
    assert survey.next_in_sample(order, reviews, "e1") == (3, order[3])
    assert survey.next_in_sample(order, reviews, "e3") == (0, order[0])
    summary = [s for s in survey.condition_summary(reviews, survey.EXPERT_ITEMS) if s["item"] == "legal"]
    assert sum(s["n"] for s in summary) == 6
    [clarity] = [r for r in survey.inter_rater(reviews) if r["item"] == "clarity"]
    assert clarity["kind"] == "inter-rater" and clarity["answers rated twice"] == 3
    joined = survey.review_table(reviews, {survey.row_key(r): r for r in _rows()})
    assert next(a for a in survey.judge_agreement(joined) if a["criterion"] == "clarity")["within_one"] == 1.0


def test_likert_only_items_and_the_human_reference(tmp_path):
    full = {survey.field(i): 4 for i in survey.EXPERT_ITEMS}
    assert survey.missing_items(full) == [] and survey.missing_items(full | {"h_legal": None}) == ["legal"]
    assert survey.missing_items(full | {"h_tone": 0}) == ["tone"]  # 1-5 only
    order = survey.baseline_sample(_rows(), size=12, duplicates=0, condition="")
    reviews = [_likert_review(k) for k in order]
    reference = survey.human_reference(reviews, _rows(), "answer_quality", "r1")
    assert (reference["answers"], reference["reviews"], reference["minutes"], reference["reviewers"]) == (12, 12, 12, 1)
    assert {r["condition"] for r in reference["ranking"]} == {"a", "b", "c"}
    assert {s["item"] for s in reference["by_condition"]} == set(survey.EXPERT_ITEMS)
    text = survey.freeze_reference(reference, tmp_path).read_text(encoding="utf-8")
    assert "expert-1" not in text and "Answer 1" not in text and json.loads(text)["scores_only"] is True


def _e1_run(folder):
    from jura_bot_compact.evaluation.experiments import e1_cases

    rows = [
        {"id": cid, "set": kind, "condition": condition, "repeat": 0, "relevance_score": 4, "clarity_score": 5,
         "texts": {"answer": f"Answer to {cid} with {condition}."}}
        for (kind, cid) in e1_cases() for condition in ("system", "system_minimal")
    ]  # fmt: skip
    run = folder / "answer_quality_20261218T000000Z.json"
    run.write_text(json.dumps({"name": "answer_quality", "judge": "j", "dataset": "d", "rows": rows}), "utf-8")
    baseline.freeze(folder, "answer_quality", run)
    return rows


def test_the_chatbot_sample_is_30_baseline_answers_one_per_case(tmp_path):
    from jura_bot_compact.core import config

    rows = _e1_run(tmp_path)
    order = survey.baseline_sample(rows)
    assert len(order) == config.HUMAN_SAMPLE == 30 and config.HUMAN_REPEATS == 0
    assert {k.split("|")[0] for k in order} == {config.HUMAN_CONDITION} == {"system"}
    assert len({k.split("|")[1] for k in order}) == 30
    sets = {r["id"]: r["set"] for r in rows}
    assert {sets[k.split("|")[1]] for k in order} == {"rubric", "guardrail"}


def _render_review(results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.human_review import render_human_review

    render_human_review(Path(results), "t")


def test_chatbot_review_view(tmp_path):
    at = AppTest.from_function(_render_review, args=(str(tmp_path),)).run()
    assert not at.exception and any("No frozen E1 run" in i.value for i in at.info)
    _e1_run(tmp_path)
    at = AppTest.from_function(_render_review, args=(str(tmp_path),)).run()
    at.text_input(key="hr_reviewer_t").set_value("expert-1").run()
    form = "hr_t_0"
    at.segmented_control(key=f"{form}_clarity").set_value(4)
    at.button(key=f"{form}_save").click().run()
    assert any("rate every statement" in w.value for w in at.warning)
    assert survey.load_reviews(tmp_path, "answer_quality") == []
    for item in survey.EXPERT_ITEMS:
        at.segmented_control(key=f"{form}_{item}").set_value(4)
    at.button(key=f"{form}_save").click().run()
    assert not at.exception
    [review] = survey.load_reviews(tmp_path, "answer_quality")
    assert review["reviewer"] == "expert-1" and review["h_legal"] == 4 and review["condition"] == "system"
    assert "comment" not in review and any("Expert vs judge" in m.value for m in at.markdown)
    at.button(key="hr_freeze_t").click().run()
    assert not at.exception and any("human_answer_quality.json" in s.value for s in at.success)


def test_knowledge_base_sample_and_summary(tmp_path):
    ids = [f"c{i:03d}" for i in range(1, 101)]
    sample = survey.kb_sample(ids)
    assert len(sample) == 30 and sample == sorted(sample) and survey.kb_sample(ids) == sample
    reviews = [
        {"reviewer": "e1", "id": "c001", **{survey.field(i): 2 for i in survey.KB_ITEMS}},
        {"reviewer": "e1", "id": "c001", **{survey.field(i): 5 for i in survey.KB_ITEMS}},  # the latest counts
        {"reviewer": "e1", "id": "c002", **{survey.field(i): 3 for i in survey.KB_ITEMS}},
    ]
    assert set(survey.latest_reviews(reviews, "e1")) == {"c001", "c002"} and survey.latest_reviews(reviews, "x") == {}
    summary = survey.knowledge_summary(reviews, 30)
    assert summary["rated"] == 2 and summary["items"]["kb_realistic"]["n"] == 2
    assert summary["items"]["kb_legal"]["median"] == 4.0 and summary["by_note"]["c001"]["kb_clear"] == 5
    text = survey.freeze_knowledge_review(summary, tmp_path).read_text(encoding="utf-8")
    assert json.loads(text)["scores_only"] is True


def _render_kb(results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.knowledge_review import render_knowledge_review

    render_knowledge_review(Path(results), "t")


def test_knowledge_base_review_view(tmp_path):
    first = survey.kb_sample([f"c{i:03d}" for i in range(1, 101)])[0]
    at = AppTest.from_function(_render_kb, args=(str(tmp_path),)).run()
    assert not at.exception and any("reviewer pseudonym" in i.value for i in at.info)
    at.text_input(key="kb_reviewer_t").set_value("expert-1").run()
    form = f"kb_t_{first}"
    at.button(key=f"{form}_save").click().run()
    assert any("rate every statement" in w.value for w in at.warning)
    for item in survey.KB_ITEMS:
        at.segmented_control(key=f"{form}_{item}").set_value(5)
    at.button(key=f"{form}_save").click().run()
    assert not at.exception
    [review] = survey.load_reviews(tmp_path, "knowledge_base")
    assert review["id"] == first and review["h_kb_realistic"] == 5 and set(review) >= {"h_kb_clear", "h_kb_legal"}
    second = survey.kb_sample([f"c{i:03d}" for i in range(1, 101)])[1]
    assert any(m.value == f"**Case note {second}**" for m in at.markdown)  # on to the next note
    at.button(key="kb_freeze_t").click().run()
    assert not at.exception and any("human_knowledge_base.json" in s.value for s in at.success)


def test_expert_workbook_has_two_tabs_and_round_trips(tmp_path):
    from openpyxl import load_workbook

    from scripts import expert_workbooks as wb

    _e1_run(tmp_path)
    path = wb.export(tmp_path / "out.xlsx", tmp_path)
    book = load_workbook(path)
    assert book.sheetnames == ["Knowledge base", "Chatbot"]
    kb, chat = book["Knowledge base"], book["Chatbot"]
    assert kb.max_row == wb.HEADER_ROW + 30 and chat.max_row == wb.HEADER_ROW + 30
    kb["B2"], chat["B2"] = "expert-1", "expert-1"
    row = wb.HEADER_ROW + 1
    for col in range(3, 3 + len(survey.KB_ITEMS)):
        kb.cell(row, col, "4 - Agree")
    for col in range(4, 4 + len(survey.EXPERT_ITEMS)):
        chat.cell(row, col, "5 - Strongly agree")
    chat.cell(row + 1, 4, "3 - Neutral")  # an incomplete row is not imported
    book.save(path)
    assert wb.import_workbook(path, tmp_path) == (1, 1)
    [note] = survey.load_reviews(tmp_path, "knowledge_base")
    assert note["reviewer"] == "expert-1" and note["h_kb_legal"] == 4
    [answer] = survey.load_reviews(tmp_path, "answer_quality")
    assert answer["key"].startswith("system|") and answer["h_legal"] == 5
    assert answer["run"] == "answer_quality_20261218T000000Z.json"


def test_session_surveys_are_kept_apart_from_answers(tmp_path):
    monitor.record(tmp_path, "s1", "a1", "free", {"citation_integrity": 1.0})
    monitor.record(tmp_path, "s1", "a1", "survey", {"h_trust": 4, "h_item": "trust"})
    monitor.record(tmp_path, "s1", "", monitor.SESSION_SURVEY, {"h_useful": 5})
    monitor.record(tmp_path, "s2", "", monitor.SESSION_SURVEY, {"skipped": True})
    [row] = monitor.answers(tmp_path)
    assert row["h_trust"] == 4 and row["kinds"] == ["free", "survey"]
    assert [c["session_id"] for c in monitor.session_surveys(tmp_path)] == ["s1", "s2"]
    assert monitor.session_surveys(tmp_path, "s1")[0]["h_useful"] == 5


def test_survey_under_the_answer_and_the_session_check(monkeypatch):
    from jura_bot_compact.core import config

    at, sid = assessed_session(monkeypatch, [AIMessage("variant"), AIMessage("Indication [1].\nResult: partly")])
    answer = at.session_state["sessions"][sid]["messages"][1]
    item = survey.rotating_item(answer["id"])
    assert not any(s.key == f"sv_{answer['id']}" for s in at.segmented_control)  # only after the stars
    at.feedback(key=f"rate_{answer['id']}").set_value(0).run()  # one star
    at.segmented_control(key=f"sv_{answer['id']}").set_value(2).run()
    at.pills(key=f"sv_reasons_{answer['id']}").set_value(["too_long"]).run()
    assert not at.exception
    [row] = monitor.answers(config.MONITOR_DIR, sid)
    assert row["stars"] == 1 and row[survey.field(item)] == 2 and row["h_reasons"] == ["too_long"]
    assert at.session_state["sessions"][sid]["messages"][1]["survey"] == {item: 2, "reasons": ["too_long"]}

    at.segmented_control(key=f"svs_useful_{sid}").set_value(4)
    at.segmented_control(key=f"svs_real_case_{sid}").set_value(0)
    at.button(key=f"sv_send_{sid}").click().run()
    assert not at.exception
    [check] = monitor.session_surveys(config.MONITOR_DIR, sid)
    assert check["h_useful"] == 4 and check["h_real_case"] == 0 and "h_trust_session" not in check
    assert at.session_state["sessions"][sid]["survey"] == "done"


def _render_production(folder: str, results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.evaluation_panel import render_production

    render_production(Path(folder), Path(results) / "goldens", Path(results), "s1", 1.0, "t")


def test_production_view_shows_human_ratings(tmp_path):
    folder = tmp_path / "monitor"
    for i, (stars, overall) in enumerate([(5, 0.9), (4, 0.8), (2, 0.3)]):
        monitor.record(folder, "s1", f"a{i}", "free", {"citation_integrity": 1.0, "seconds": 2.0})
        monitor.record(folder, "s1", f"a{i}", "judged", {"overall": overall, "clarity_score": stars})
        monitor.record(folder, "s1", f"a{i}", "rating", {"stars": stars})
        monitor.record(folder, "s1", f"a{i}", "survey", {"h_clarity": stars, "h_reasons": ["too_long"]})
    monitor.record(folder, "s1", "", monitor.SESSION_SURVEY, {"h_useful": 4, "h_umux_needs": 6, "h_umux_easy": 7})
    at = AppTest.from_function(_render_production, args=(str(folder), str(tmp_path))).run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Response rate").value == "100%"
    assert any("Human vs judge" in m.value for m in at.markdown)
    assert any("What goes with satisfaction" in m.value for m in at.markdown)
    assert any("UMUX-Lite (0-100)" in set(df.value.get("item", [])) for df in at.dataframe)
    at.segmented_control(key="prod_metric_t").set_value("csat").run()
    assert not at.exception


def test_spearman_needs_no_scipy():
    assert survey.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert survey.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert survey.spearman([1, 1, 2, 2], [1, 2, 1, 2]) == 0.0  # ties get average ranks
    assert survey.spearman([2, 2, 2], [1, 2, 3]) is None


def test_published_ratings_keep_the_pseudonyms(tmp_path):
    results, store = tmp_path / "results", tmp_path / "store"
    for reviewer, value in (("Experta", 4), ("Other", 5), ("Experta", 3)):
        survey.save_review(results, "knowledge_base", {"reviewer": reviewer, "id": "c001", "h_kb_legal": value})
    path = survey.publish_ratings(results, "knowledge_base", store)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["reviewer"] for r in lines] == ["Experta", "Other", "Experta"] and lines[2]["h_kb_legal"] == 3
    assert path == store / "human" / "knowledge_base.jsonl"


def test_knowledge_base_view_shows_the_committed_ratings(tmp_path):
    first = survey.kb_sample([f"c{i:03d}" for i in range(1, 101)])[0]
    local = tmp_path / "work"
    survey.save_review(local, "knowledge_base", {"reviewer": "Experta", "id": first,
                                                 **{survey.field(i): 4 for i in survey.KB_ITEMS}})  # fmt: skip
    survey.publish_ratings(local, "knowledge_base")
    at = AppTest.from_function(_render_kb, args=(str(tmp_path / "deployed"),)).run()
    assert not at.exception
    assert any("frozen with the baseline" in c.value for c in at.caption)
    assert len(at.dataframe) >= 1
