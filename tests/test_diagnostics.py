"""Developer diagnostics: parameters, tool log, log tail, evaluation runs, and the developer panel in the app."""

import json
import logging
from datetime import datetime

import pandas as pd
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from jura_bot_compact.core import config, diagnostics
from jura_bot_compact.core.config import Settings
from jura_bot_compact.core.logs import JsonFormatter, log_context, log_event
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import thresholds
from jura_bot_compact.evaluation.harness import write_report
from jura_bot_compact.ui import devtools
from tests.test_app import MAIN, fakes, isolated, open_settings, submit_case  # noqa: F401


def test_parameters_cover_model_embeddings_and_retrieval(kb):
    params = diagnostics.parameters(Settings(top_k=7), kb)
    assert params["Embeddings and knowledge base"]["chunks"] == len(kb.chunks)
    assert params["Embeddings and knowledge base"]["chunk size (characters)"] == config.CHUNK_SIZE
    assert params["Retrieval and agent"]["top k (passages per search)"] == 7
    text = diagnostics.parameters_text(params)
    assert "[Model]" in text and "prompts/system.md" in text
    assert diagnostics.parameters(Settings())["Embeddings and knowledge base"]["chunks"] == "not loaded"


def test_tool_log_has_one_row_per_call():
    session = {"messages": [
        {"role": "user", "content": "case"},
        {"role": "assistant", "content": "a", "feature": "Assessment", "model": "m", "seconds": 3,
         "steps": [{"tool": "search_legal_documents", "args": {"query": "§ 22"}, "hits": [1, 2], "candidates": 9,
                    "strategy": "hybrid"},
                   {"tool": "calculate_deadline", "args": {}, "error": "bad date"}]},
        {"role": "assistant", "content": "b"},
    ]}  # fmt: skip
    rows = diagnostics.tool_log(session)
    assert [r["tool"] for r in rows] == ["search_legal_documents", "calculate_deadline", "(no tool call)"]
    assert rows[0]["result"] == "2 hits of 9 (hybrid)" and rows[1]["result"] == "error: bad date"
    assert '"§ 22"' in rows[0]["arguments"]


def test_structured_log_lines_carry_ids_and_fields(tmp_path):
    handler = logging.FileHandler(tmp_path / "app.jsonl", encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("jura_bot_compact.test_logs")
    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    try:
        with log_context(session_id="s1", answer_id="a1"):
            log_event(logger, "tool_call", tool="calculate_deadline", ms=3)
        log_event(logger, "answer_failed", logging.WARNING, error="TimeoutError")
        logger.info("plain message")
    finally:
        handler.close()
        logger.removeHandler(handler)
    records = [json.loads(line) for line in (tmp_path / "app.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records[0] | {"time": None} == {
        "time": None, "level": "INFO", "logger": "jura_bot_compact.test_logs", "event": "tool_call",
        "session": "s1", "answer": "a1", "tool": "calculate_deadline", "ms": 3,
    }  # fmt: skip
    assert "answer" not in records[1] and records[1]["error"] == "TimeoutError"
    assert records[2]["event"] == "message" and records[2]["message"] == "plain message"


def test_read_log_filters_by_level_event_and_text(tmp_path):
    log = tmp_path / "app.jsonl"
    lines = [
        {"time": "2026-12-17T10:00:00", "level": "INFO", "event": "answered", "answer": "a1", "tools": 3},
        {"time": "2026-12-17T10:00:01", "level": "WARNING", "event": "answer_failed", "error": "TimeoutError"},
        {"time": "2026-12-17T10:00:02", "level": "INFO", "event": "tool_call", "answer": "a2", "tool": "x"},
    ]
    log.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")
    assert [r["event"] for r in diagnostics.read_log(log, level="WARNING")] == ["answer_failed"]
    assert [r["event"] for r in diagnostics.read_log(log, events=["tool_call"])] == ["tool_call"]
    assert [r.get("answer") for r in diagnostics.read_log(log, contains="A1")] == ["a1"]
    assert diagnostics.read_log(log, lines=1)[0]["message"] == "not json"  # old plain lines still show
    assert diagnostics.event_names(diagnostics.read_log(log)) == ["answer_failed", "answered", "message", "tool_call"]
    table = diagnostics.log_table(diagnostics.read_log(log, events=["answered"]))
    assert table == [{"time": "2026-12-17 10:00:00", "level": "INFO", "event": "answered", "session": "",
                      "answer": "a1", "details": "tools=3"}]  # fmt: skip
    assert diagnostics.read_log(tmp_path / "missing.jsonl") == []


def test_report_thresholds_history_and_reasons(tmp_path):
    def run(stamp, score, reasons=None, thresholds=None):
        rows = [
            {
                "id": "e01",
                "config": {"prompt": p, "model": "m"},
                "Faithfulness": score,
                "calls": 4,
                "tool_use_pass": True,
                **({"reasons": reasons} if reasons else {}),
            }
            for p in ("system", "minimal")
        ]
        data = {"name": "rag", "rows": rows, **({"thresholds": thresholds} if thresholds else {})}
        (tmp_path / f"rag_{stamp}.json").write_text(json.dumps(data), encoding="utf-8")  # fmt: skip

    run("20261215T100000Z", 0.5)  # an old run without thresholds
    run("20261217T100000Z", 0.9, {"Faithfulness": "all claims supported"}, {"Faithfulness": 0.8})
    old = diagnostics.load_run(tmp_path / "rag_20261215T100000Z.json")
    assert old["thresholds"] == {"Faithfulness": thresholds.DEEPEVAL["Faithfulness"]}
    history = diagnostics.suite_history(tmp_path, "rag")
    assert [h["Faithfulness"] for h in history] == [0.5, 0.9] and "calls" not in history[0]
    new = diagnostics.load_run(tmp_path / "rag_20261217T100000Z.json")
    details = {d["metric"]: d for d in diagnostics.row_details(new["rows"][0], new["thresholds"])}
    assert details["Faithfulness"] == {"metric": "Faithfulness", "score": 0.9, "threshold": 0.8, "passed": True,
                                       "reason": "all claims supported"}  # fmt: skip
    assert details["tool_use_pass"]["passed"] is True and details["calls"]["passed"] is None
    assert diagnostics.config_labels([r["config"] for r in new["rows"]]) == ["prompt=system", "prompt=minimal"]
    assert diagnostics.config_labels([{"a": 1}, {"a": 1}]) == ["all", "all"]


def test_chart_specs_mark_the_thresholds():
    table = pd.DataFrame([{"config": "system", "Faithfulness": 0.9, "Contextual Recall": 0.4}])
    spec = devtools.threshold_chart_spec(table, ["Faithfulness", "Contextual Recall"], {"Faithfulness": 0.7})
    assert spec["series"][-1]["name"] == "pass threshold"
    assert list(spec["dataset"]["source"]["pass threshold"].fillna(-1)) == [0.7, -1]
    history = [
        {"time": datetime(2026, 12, 15), "Faithfulness": 0.5},
        {"time": datetime(2026, 12, 17), "Faithfulness": 0.9},
    ]
    line = devtools.history_chart_spec(history, "Faithfulness", 0.7)["series"][0]
    assert line["markLine"]["data"] == [{"yAxis": 0.7, "name": "pass threshold"}]
    assert "markLine" not in devtools.history_chart_spec(history, "Faithfulness", None)["series"][0]


def test_write_report_saves_thresholds_and_optionally_reasons(tmp_path, monkeypatch):
    rows = [{"id": "e01", "Faithfulness": 0.9, "reasons": {"Faithfulness": "ok"}}]
    path = write_report(tmp_path, "rag", rows, UsageTracker(), thresholds.for_columns(rows))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["thresholds"] == {"Faithfulness": 0.7} and saved["rows"][0]["reasons"] == {"Faithfulness": "ok"}
    monkeypatch.setenv("EVAL_SAVE_REASONS", "0")
    path = write_report(tmp_path / "off", "rag", rows, UsageTracker())
    assert "reasons" not in json.loads(path.read_text(encoding="utf-8"))["rows"][0]


def test_eval_runs_and_summary(tmp_path):
    rows = [{"id": "e01", "config": {"prompt": "system"}, "score": 1.0, "passed": True},
            {"id": "e02", "config": {"prompt": "system"}, "score": 0.5, "passed": False}]  # fmt: skip
    data = {"name": "agent", "usage": {"calls": 4, "cost": 0.01}, "rows": rows}
    (tmp_path / "agent_20261217T100000Z.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")  # not a run
    runs = diagnostics.eval_runs(tmp_path)
    assert [(r["suite"], r["rows"], r["cost"]) for r in runs] == [("agent", 2, 0.01)]
    metrics, summary = diagnostics.run_summary(tmp_path / runs[0]["file"])
    assert metrics == ["passed", "score"]
    assert summary == [{"config": "all", "n": 2, "passed": 0.5, "score": 0.75}]


def test_developer_section_and_drawer(monkeypatch, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "rag_20261217T100000Z.json").write_text(
        json.dumps({"name": "rag", "usage": {"calls": 2, "cost": 0.002},
                    "rows": [{"id": "e01", "config": "hybrid", "faithfulness": 0.9}]}),
        encoding="utf-8",
    )  # fmt: skip
    monkeypatch.setattr(config, "EVAL_RESULTS_DIR", results)
    fakes(monkeypatch, [AIMessage("variant"), AIMessage("Indication [1]."), AIMessage("Why?\nHow long?\nWho?")])
    at = submit_case(AppTest.from_file(MAIN, default_timeout=30).run())
    at.button(key="jb_primary_assess").click().run()
    open_settings(at, "developer")
    assert any("[Embeddings and knowledge base]" in c.value for c in at.code)
    assert any("Assessment" in set(df.value.get("feature", [])) for df in at.dataframe)  # the tool log
    assert any("faithfulness" in df.value.columns for df in at.dataframe)  # the evaluation run
    assert len(at.get("echarts_chart")) >= 2  # per configuration with thresholds, and over time
    assert not any(b.key == "developer_button" for b in at.button)
    at.toggle(key="dev_mode").set_value(True).run()
    at.button(key="developer_button").click().run()
    assert not at.exception


def _drilldown_script(results: str, logs: str) -> None:
    """Render the evaluation and log tabs with the first row of each table selected."""
    from pathlib import Path
    from types import SimpleNamespace

    import streamlit as st

    from jura_bot_compact.ui import devtools

    original = st.dataframe

    def selected(*args, **kwargs):
        original(*args, **{k: v for k, v in kwargs.items() if k not in ("on_select", "selection_mode")})
        return SimpleNamespace(selection=SimpleNamespace(rows=[0]))

    devtools.st.dataframe = selected
    try:
        devtools.render_eval_runs(Path(results), "t")
        devtools.render_app_log(Path(logs), "t")
    finally:
        devtools.st.dataframe = original


def test_drilldowns_show_reasons_and_the_answer_trace(tmp_path):
    rows = [{"id": "e01", "config": {"prompt": "system"}, "Faithfulness": 0.4,
             "reasons": {"Faithfulness": "claim 3 is not in the passages"}}]  # fmt: skip
    (tmp_path / "rag_20261217T100000Z.json").write_text(json.dumps({"name": "rag", "rows": rows}), encoding="utf-8")
    lines = [{"level": "INFO", "event": "tool_call", "answer": "a1", "tool": "x"},
             {"level": "INFO", "event": "answered", "answer": "a1", "tools": 1},
             {"level": "INFO", "event": "answered", "answer": "a2", "tools": 0}]  # fmt: skip
    (tmp_path / "app.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    at = AppTest.from_function(_drilldown_script, args=(str(tmp_path), str(tmp_path)), default_timeout=30).run()
    assert not at.exception
    details = next(df.value for df in at.dataframe if "reason" in df.value.columns)
    assert details.iloc[0]["reason"] == "claim 3 is not in the passages" and not details.iloc[0]["passed"]
    assert any("2 log lines" in m.value for m in at.markdown)  # the trace of answer a1
