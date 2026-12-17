"""Developer diagnostics: parameters, tool log, log tail, evaluation runs, and the developer panel in the app."""

import json

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from jura_bot_compact.core import config, diagnostics
from jura_bot_compact.core.config import Settings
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


def test_log_tail_filters_by_level_and_text(tmp_path):
    log = tmp_path / "app.log"
    log.write_text(
        "2026-12-17 10:00:00,1 INFO app answered tools=3\n2026-12-17 10:00:01,1 WARNING app answer failed\n"
        "2026-12-17 10:00:02,1 INFO app answered tools=5\n",
        encoding="utf-8",
    )
    assert diagnostics.log_tail(log, level="WARNING") == ["2026-12-17 10:00:01,1 WARNING app answer failed"]
    assert len(diagnostics.log_tail(log, lines=1, contains="ANSWERED")) == 1
    assert diagnostics.log_tail(tmp_path / "missing.log") == []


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
    assert summary == [{"config": "prompt=system", "n": 2, "passed": 0.5, "score": 0.75}]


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
    assert not any(b.key == "developer_button" for b in at.button)
    at.toggle(key="dev_mode").set_value(True).run()
    at.button(key="developer_button").click().run()
    assert not at.exception
