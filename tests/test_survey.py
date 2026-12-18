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


def test_compact_sample_required_items_and_human_reference(tmp_path):
    from jura_bot_compact.core import config

    order = survey.baseline_sample(_rows())
    assert len(order) == config.HUMAN_SAMPLE + config.HUMAN_REPEATS == 30
    full = {survey.field(i): 4 for i in survey.JUDGE_CRITERIA} | {"legal": "yes"}
    assert survey.missing_items(full) == [] and survey.missing_items(full | {"h_tone": 0}) == []  # can't judge counts
    assert survey.missing_items({**full, "legal": None, "h_clarity": None}) == ["clarity", "legal"]
    reviews = [
        {"reviewer": "expert-1", "run": "r1", "key": k, "condition": k.split("|")[0], "id": k.split("|")[1],
         "repeat": int(k.split("|")[2]), **full, "action": "answer", "comment": "secret remark", "seconds": 60}
        for k in order
    ]  # fmt: skip
    reference = survey.human_reference(reviews, _rows(), "answer_quality", "r1")
    assert reference["answers"] == config.HUMAN_SAMPLE and reference["reviews"] == 30 and reference["minutes"] == 30
    assert reference["reviewers"] == 1 and reference["legal"] == {"yes": 24} and reference["action_agreement"] == 1.0
    assert {r["condition"] for r in reference["ranking"]} == {"a", "b", "c"}
    assert next(c for c in reference["consistency"] if c["item"] == "clarity")["kind"] == "intra-rater"
    path = survey.freeze_reference(reference, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert path.name == "human_answer_quality.json" and "secret remark" not in text and "expert-1" not in text
    assert "Answer 1" not in text and json.loads(text)["scores_only"] is True


def test_baseline_sample_reviews_and_summaries(tmp_path):
    order = survey.baseline_sample(_rows(), size=12, duplicates=3)
    assert len(order) == 15 and len(set(order)) == 12 and set(order[12:]) <= set(order[:12])
    assert {k.split("|")[0] for k in order[:12]} == {"a", "b", "c"} and not any("q99" in k for k in order)
    assert survey.baseline_sample(_rows(), size=12, duplicates=3) == order  # the same for every reviewer

    for reviewer, value in (("e1", 4), ("e2", 4)):
        for k in order[:3]:
            condition, qid, repeat = k.split("|")
            survey.save_review(tmp_path, "answer_quality", {"reviewer": reviewer, "run": "r1", "key": k,
                               "condition": condition, "id": qid, "repeat": int(repeat), "h_clarity": value,
                               "action": "answer"})  # fmt: skip
    reviews = survey.load_reviews(tmp_path, "answer_quality", "r1")
    assert len(reviews) == 6 and survey.load_reviews(tmp_path, "answer_quality", "other") == []
    assert survey.next_in_sample(order, reviews, "e1") == (3, order[3])
    assert survey.next_in_sample(order, reviews, "e3") == (0, order[0])
    summary = [s for s in survey.condition_summary(reviews) if s["item"] == "clarity"]
    assert sum(s["n"] for s in summary) == 6
    [clarity] = [r for r in survey.inter_rater(reviews) if r["item"] == "clarity"]
    assert clarity["kind"] == "inter-rater" and clarity["answers rated twice"] == 3
    joined = survey.review_table(reviews, {survey.row_key(r): r for r in _rows()})
    assert next(a for a in survey.judge_agreement(joined) if a["criterion"] == "clarity")["within_one"] == 1.0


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


def _render_review(results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.human_review import render_human_review

    render_human_review(Path(results), "t")


def test_expert_review_view(tmp_path):
    rows = _rows(6)
    run = tmp_path / "answer_quality_20261218T000000Z.json"
    run.write_text(json.dumps({"name": "answer_quality", "judge": "j", "dataset": "d", "rows": rows}), "utf-8")
    baseline.freeze(tmp_path, "answer_quality", run)
    at = AppTest.from_function(_render_review, args=(str(tmp_path),)).run()
    assert not at.exception and any("reviewer pseudonym" in i.value for i in at.info)
    at.text_input(key="hr_reviewer_t").set_value("expert-1").run()
    assert any("0 of" in p.value.get("text", "") if isinstance(p.value, dict) else True for p in at.get("progress"))
    form = "hr_t_0"
    at.segmented_control(key=f"{form}_clarity").set_value(4)
    at.segmented_control(key=f"{form}_action").set_value("answer")
    at.button(key=f"{form}_save").click().run()
    assert not at.exception and survey.load_reviews(tmp_path, "answer_quality") == []  # required items missing
    assert any("Please rate" in w.value for w in at.warning)
    for item in survey.JUDGE_CRITERIA:
        at.segmented_control(key=f"{form}_{item}").set_value(4)
    at.segmented_control(key=f"{form}_legal").set_value("yes")
    at.button(key=f"{form}_save").click().run()
    assert not at.exception
    [review] = survey.load_reviews(tmp_path, "answer_quality")
    assert review["reviewer"] == "expert-1" and review["h_clarity"] == 4 and review["run"] == run.name
    assert any("Human vs judge" in m.value for m in at.markdown)
    at.button(key="hr_freeze_t").click().run()
    assert not at.exception and any("human_answer_quality.json" in s.value for s in at.success)
    at.segmented_control(key="hr_sus_0_t").set_value(5)
    at.button(key="hr_sus_save_t").click().run()
    assert any("Answer all ten" in w.value for w in at.warning)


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


def test_knowledge_base_summary(tmp_path):
    reviews = [
        {"reviewer": "e1", "id": "c001", "realism": 2, "legal": "no", "problems": ["deadline"], "correction": "x"},
        {"reviewer": "e1", "id": "c001", "realism": 4, "legal": "yes", "problems": [], "correction": ""},  # latest
        {"reviewer": "e1", "id": "c002", "realism": 0, "legal": "cant_tell", "problems": ["wrong_law"]},
        {"reviewer": "e1", "id": "c003", "realism": 5, "legal": "partly", "correction": "Result: partly."},
    ]
    assert set(survey.latest_reviews(reviews, "e1")) == {"c001", "c002", "c003"}
    assert survey.latest_reviews(reviews, "other") == {}
    summary = survey.knowledge_summary(reviews, 100)
    assert (summary["rated"], summary["realism_mean"], summary["realistic_share"]) == (3, 4.5, 1.0)  # 0 not counted
    assert summary["legal"] == {"yes": 1, "cant_tell": 1, "partly": 1} and summary["corrected"] == 1
    assert summary["problems"] == {"wrong_law": 1} and summary["by_note"]["c001"] == {"realism": 4, "legal": "yes"}
    text = survey.freeze_knowledge_review(summary, tmp_path).read_text(encoding="utf-8")
    assert "Result: partly" not in text and json.loads(text)["scores_only"] is True


def _render_kb(results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.knowledge_review import render_knowledge_review

    render_knowledge_review(Path(results), "t")


def test_knowledge_base_review_view(tmp_path):
    at = AppTest.from_function(_render_kb, args=(str(tmp_path),)).run()
    assert not at.exception and any("reviewer pseudonym" in i.value for i in at.info)
    at.text_input(key="kb_reviewer_t").set_value("expert-1").run()
    assert at.selectbox(key="kb_note_t").value == "c001"
    at.button(key="kb_t_c001_save").click().run()
    assert any("Please rate" in w.value for w in at.warning) and survey.load_reviews(tmp_path, "knowledge_base") == []
    at.segmented_control(key="kb_t_c001_realism").set_value(4)
    at.segmented_control(key="kb_t_c001_legal").set_value("yes")
    at.button(key="kb_t_c001_save").click().run()
    assert not at.exception
    [review] = survey.load_reviews(tmp_path, "knowledge_base")
    assert review["id"] == "c001" and review["realism"] == 4 and review["reviewer"] == "expert-1"
    assert at.selectbox(key="kb_note_t").value == "c002"  # on to the next unrated note
    at.button(key="kb_freeze_t").click().run()
    assert not at.exception and any("human_knowledge_base.json" in s.value for s in at.success)


def test_test_case_items_and_summary(tmp_path):
    from jura_bot_compact.evaluation import dataset_review

    items = dataset_review.items()
    sizes = {name: sum(i["set"] == name for i in items) for name in dataset_review.SETS}
    assert sizes == {"e1": 37, "reference": 20, "tools": 22} and len({i["key"] for i in items}) == len(items)
    assert all(i["question"] and i["expected"] for i in items)
    assert "what a good answer states" in items[0]["expected"]
    assert dataset_review.missing({"realism": 0, "legal": "cant_tell"}) == []
    assert dataset_review.missing({"realism": None}) == ["realism", "legal"]
    reviews = [
        {"reviewer": "e1", "id": "e1:q01", "realism": 4, "legal": "yes", "corrections": {}},
        {"reviewer": "e1", "id": "tools:e01", "realism": 2, "legal": "partly", "problems": ["wrong_expectation"],
         "corrections": {"expected tools": "search_legal_documents"}},
    ]  # fmt: skip
    result = dataset_review.summary(reviews, items)
    assert result["all"]["rated"] == 2 and result["all"]["realism_mean"] == 3.0 and result["all"]["corrected"] == 1
    assert result["by_set"]["tools"] | {} == {"items": 22, "rated": 1, "realism_mean": 2.0, "realistic_share": 0.0,
                                              "legal": {"partly": 1}, "problems": {"wrong_expectation": 1},
                                              "corrected": 1}  # fmt: skip
    text = dataset_review.freeze(result, tmp_path).read_text(encoding="utf-8")
    assert "search_legal_documents" not in text and json.loads(text)["scores_only"] is True


def _render_tc(results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.ui.test_case_review import render_test_case_review

    render_test_case_review(Path(results), "t")


def test_test_case_review_view(tmp_path):
    at = AppTest.from_function(_render_tc, args=(str(tmp_path),)).run()
    assert not at.exception and any("reviewer pseudonym" in i.value for i in at.info)
    at.text_input(key="tc_reviewer_t").set_value("expert-1").run()
    first = at.selectbox(key="tc_item_t").value
    form = f"tc_t_{first.replace(':', '_')}"
    at.button(key=f"{form}_save").click().run()
    assert any("Please rate" in w.value for w in at.warning) and survey.load_reviews(tmp_path, "test_cases") == []
    at.segmented_control(key=f"{form}_realism").set_value(3)
    at.segmented_control(key=f"{form}_legal").set_value("partly")
    at.text_area(key=f"{form}_fix_1").set_value("ask_back")
    at.button(key=f"{form}_save").click().run()
    assert not at.exception
    [review] = survey.load_reviews(tmp_path, "test_cases")
    assert review["id"] == first and review["realism"] == 3 and review["corrections"] == {"expected action": "ask_back"}
    assert at.selectbox(key="tc_item_t").value != first  # on to the next unrated case
    at.selectbox(key="tc_set_t").set_value("tools").run()
    assert not at.exception and at.selectbox(key="tc_item_t").value.startswith("tools:")
    at.button(key="tc_freeze_t").click().run()
    assert not at.exception and any("human_test_cases.json" in s.value for s in at.success)


def test_expert_workbooks_round_trip(tmp_path):
    from openpyxl import load_workbook

    from scripts import expert_workbooks as wb

    kb, tc = wb.export_knowledge_base(tmp_path), wb.export_test_cases(tmp_path)
    book = load_workbook(kb)
    assert book.sheetnames[:2] == ["Instructions", "Overview"] and len(book.sheetnames) == 102
    book["Instructions"]["B3"] = "expert-1"
    sheet = book["KB c001"]
    labels = {sheet.cell(r, 1).value: r for r in range(1, sheet.max_row + 1)}
    sheet.cell(labels[survey.REALISM_QUESTION], 2, "4 - Rather realistic")
    sheet.cell(labels["Are the legal assessment and the result correct?"], 2, "partly")
    sheet.cell(labels[wb.KB_ANSWERS[2][0]], 2, "deadline, nonsense")
    book.save(kb)
    assert wb.import_workbook(kb, tmp_path) == ("knowledge_base", 1)
    [review] = survey.load_reviews(tmp_path, "knowledge_base")
    expected = {"reviewer": "expert-1", "id": "c001", "realism": 4, "legal": "partly", "problems": ["deadline"]}
    assert {k: review[k] for k in expected} == expected and review["source"] == "excel"

    book = load_workbook(tc)
    assert len(book.sheetnames) == 2 + 79 and "E1 q01" in book.sheetnames and "Tool e01" in book.sheetnames
    sheet = book["E1 q01"]
    labels = {sheet.cell(r, 1).value: r for r in range(1, sheet.max_row + 1)}
    sheet.cell(labels["How close to a real question from a person seeking advice is this?"], 2, "5 - Very realistic")
    sheet.cell(labels["Is the expected answer legally correct?"], 2, "yes")
    sheet.cell(labels["Correct expected sections (optional)"], 2, "§ 1, § 7, § 15 AGG")
    book.save(tc)
    assert wb.import_workbook(tc, tmp_path) == ("test_cases", 1)
    [review] = survey.load_reviews(tmp_path, "test_cases")
    assert review["id"] == "e1:q01" and review["realism"] == 5
    assert review["corrections"] == {"expected sections": "§ 1, § 7, § 15 AGG"}
