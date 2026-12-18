"""The Evaluations views of the developer panel: chart specs from hand-made rows, and both views rendered
headless from fake run files (no API calls)."""

from __future__ import annotations

import json

from streamlit.testing.v1 import AppTest

from jura_bot_compact.evaluation import baseline, feedback, monitor
from jura_bot_compact.ui import evaluation_panel as panel

ROWS = [
    {"id": f"q{i}", "condition": c, "repeat": 0, "overall": base + i / 100, "tool_match": 1.0, "cost": cost,
     "expected_action": "decline" if i == 0 else "answer", "action": "decline" if i == 0 or c == "b" else "answer",
     "ragas:faithfulness": 0.5 + i / 20, "deepeval:Faithfulness": 0.45 + i / 20}
    for c, base, cost in (("a", 0.5, 0.01), ("b", 0.7, 0.02)) for i in range(5)
]  # fmt: skip


def _run_file(folder, suite, stamp, rows, **meta):
    path = folder / f"{suite}_{stamp}.json"
    path.write_text(json.dumps({"name": suite, "dataset": "d", "judge": "j", "rows": rows, **meta}), encoding="utf-8")
    return path


def test_specs_and_tables():
    assert panel.pareto_front([("a", 1, 0.5), ("b", 2, 0.4), ("c", 0.5, 0.3)]) == ["a", "c"]
    fit = panel.best_fit_table(ROWS, ["overall", "cost"])
    assert list(fit["condition"]) == ["a", "b"] and fit.loc[1, "overall"] == 0.72
    assert panel.pareto_spec(fit, "overall")["series"][1]["data"] == [[0.01, 0.52], [0.02, 0.72]]
    box = panel.boxplot_spec(ROWS, "overall")
    assert box["series"][0]["data"][0] == [0.5, 0.51, 0.52, 0.53, 0.54]
    assert len(panel.paired_spec(ROWS, "overall")["series"]) == 5
    assert len(panel.heatmap_spec(ROWS[:5], ["overall", "tool_match"])["series"][0]["data"]) == 10
    assert panel.numeric_metrics(ROWS, ["overall"])[0] == "overall"


def test_session_trend_marks_configuration_changes():
    rows = [
        {"session_id": s, "time": f"2026-12-1{d}T10:00:00", "overall": v, "model": m, "prompt": "system",
         "strategy": "hybrid"}
        for s, d, v, m in (("s1", 1, 0.6, "x"), ("s1", 1, 0.8, "x"), ("s2", 2, 0.5, "x"), ("s3", 3, 0.9, "y"))
    ]  # fmt: skip
    frame = panel.session_trend(rows, "overall")
    assert list(frame["mean"]) == [0.7, 0.5, 0.9] and list(frame["change"]) == [False, False, True]
    assert panel.trend_spec(frame, "overall")["series"][1]["markLine"]["data"] == [
        {"xAxis": "s3", "name": "config changed"}
    ]


def _render_baseline(folder):
    from jura_bot_compact.ui.evaluation_panel import render_baseline

    render_baseline(folder, "t")


def _render_production(folder, goldens, results):
    from jura_bot_compact.ui.evaluation_panel import render_production

    render_production(folder, goldens, results, "s1", 1.0, "t")


def test_baseline_view_renders_ablation_and_rerun(tmp_path):
    old = _run_file(tmp_path, "answer_quality", "20261201T100000Z", ROWS)
    baseline.freeze(tmp_path, "answer_quality", old)
    worse = [r | {"overall": r["overall"] - 0.3} for r in ROWS]
    _run_file(tmp_path, "answer_quality", "20261202T100000Z", worse)
    _run_file(tmp_path, "model_comparison", "20261202T110000Z", ROWS)
    at = AppTest.from_function(_render_baseline, args=(tmp_path,)).run()
    assert not at.exception
    assert any("Which model fits best" in m.value for m in at.markdown)  # newest experiment first: E3
    at.selectbox(key="exp_t").set_value("answer_quality").run()
    assert not at.exception
    assert any("regressed" in e.value for e in at.error)  # the newest run against the frozen baseline
    assert len(at.dataframe) >= 4


def test_production_view_renders_and_reviews(tmp_path):
    folder, goldens = tmp_path / "monitor", tmp_path / "goldens"
    monitor.record(folder, "s1", "a1", "free", {"citation_integrity": 0.5, "result_line": True})
    monitor.record(folder, "s1", "a1", "judged", {"overall": 0.6, "judge_cost": 0.01})
    item = feedback.candidate("Q?", "A.", [], 2, "Wrong.", "Better.", True, "s1", "a1")
    feedback.add(goldens, item)
    at = AppTest.from_function(_render_production, args=(folder, goldens, tmp_path)).run()
    assert not at.exception
    assert any(m.label == "Goldens to review" and m.value == "1" for m in at.metric)
    at.button(key=f"accept_{item['id']}_t").click().run()
    assert not at.exception
    assert feedback.candidates(goldens)[0]["status"] == "accepted"


def test_expert_ratings_join_the_other_evaluations(tmp_path):
    from jura_bot_compact.evaluation import survey

    run = _run_file(tmp_path, "answer_quality", "20261201T100000Z", ROWS)
    baseline.freeze(tmp_path, "answer_quality", run)
    for i, row in enumerate(ROWS[:4]):  # condition a, cases q0-q3: the expert's ratings rise with the judge's
        ratings = {survey.field(item): 2 + i % 4 for item in survey.EXPERT_ITEMS}
        survey.save_review(tmp_path, "answer_quality", {"reviewer": "x", "run": run.name, "key": survey.row_key(row),
                                                        **ratings})  # fmt: skip
    rows = survey.with_expert(ROWS, survey.expert_reviews(tmp_path, run.name))
    assert [r.get("expert:overall") for r in rows[:5]] == [0.25, 0.5, 0.75, 1.0, None]
    [overall] = [t for t in survey.expert_comparison(rows) if t["measure"] == "overall"]
    assert overall["n"] == 4 and overall["expert mean"] == 0.625 and overall["rho with expert overall"] == 1.0
    at = AppTest.from_function(_render_baseline, args=(tmp_path,)).run()
    assert not at.exception
    assert any("Human expert vs the other evaluations" in m.value for m in at.markdown)
    assert any(m.label == "Expert overall" and m.value == "0.625" for m in at.metric)


def test_baseline_view_shows_the_committed_baseline_without_local_runs(tmp_path):
    from jura_bot_compact.core import config
    from jura_bot_compact.evaluation import survey

    local = tmp_path / "work"
    local.mkdir()
    run = _run_file(local, "answer_quality", "20261201T100000Z", ROWS)
    baseline.freeze(local, "answer_quality", run)
    baseline.publish(local, "answer_quality")  # into config.BASELINE_DIR (a temporary folder in tests)
    review = {"reviewer": "Experta", "run": run.name, "key": survey.row_key(ROWS[0]), survey.field("relevance"): 5}
    survey.save_review(local, "answer_quality", review)
    survey.publish_ratings(local, "answer_quality", run=run.name)
    deployed = tmp_path / "deployed"  # a deployment: no local results at all
    assert panel._experiment_runs(deployed)["answer_quality"][0]["path"] == config.BASELINE_DIR / run.name
    at = AppTest.from_function(_render_baseline, args=(deployed,)).run()
    assert not at.exception and not at.info
    assert any("Human expert vs the other evaluations" in m.value for m in at.markdown)


def test_retrieval_conditions_are_named():
    rows = panel.readable_conditions([{"condition": c} for c in ("none", "keyword", "dense", "hybrid", "system")])
    assert [r["condition"] for r in rows] == [
        "No RAG",
        "RAG keyword (BM25)",
        "RAG semantic (vector)",
        "RAG hybrid",
        "system",
    ]
