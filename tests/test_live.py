"""The live feed, the evaluation progress files and the live dashboard (developer mode); no network."""

from __future__ import annotations

import json
import logging
import threading

import pandas as pd
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from jura_bot_compact.core import live
from jura_bot_compact.core.logs import log_context, log_event
from jura_bot_compact.evaluation import monitor
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.ui import live_dashboard as ld
from tests.test_app import APP_TIMEOUT, MAIN, fakes, isolated, submit_case  # noqa: F401


def test_feed_filters_by_session_and_calls_only_this_threads_listener(tmp_path):
    feed = live.LiveFeed(size=10)
    seen: list[str] = []
    with feed.watch(lambda e: seen.append(e["event"])):
        feed.add({"time": "2026-12-18T10:00:00.000+00:00", "event": "a", "session": "s1"})
        other = threading.Thread(target=feed.add, args=({"time": "2026-12-18T10:00:01.000+00:00", "event": "b"},))
        other.start()
        other.join()
    feed.add({"time": "2026-12-18T10:00:02.000+00:00", "event": "c", "session": "s1"})
    assert seen == ["a"]  # b came from another thread, c after the block
    assert [e["event"] for e in feed.events("s1")] == ["a", "c"]
    assert [e["event"] for e in feed.events(since="2026-12-18T10:00:00.500+00:00")] == ["b", "c"]

    log = tmp_path / "app.jsonl"
    log.write_text(
        "not json\n" + json.dumps({"time": "2026-12-18T09:00:00.000+00:00", "event": "answered", "session": "s1"})
        + "\n", encoding="utf-8",
    )  # fmt: skip
    feed.seed(log)
    feed.seed(log)  # once only
    assert [e["event"] for e in feed.events("s1")] == ["answered", "a", "c"]


def test_logged_events_and_emits_reach_the_feed_with_their_ids():
    feed = live.LiveFeed()
    handler = live.FeedHandler(feed)
    logger = logging.getLogger("jura_bot_compact.test_live")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with log_context(session_id="s9", answer_id="a9"):
            log_event(logger, "tool_call", tool="search_legal_documents", ms=12)
            logger.info("plain message without an event")  # stays out of the feed
        events = feed.events("s9")
    finally:
        logger.removeHandler(handler)
    assert [(e["event"], e["answer"], e["tool"]) for e in events] == [("tool_call", "a9", "search_legal_documents")]

    before = len(live.FEED.events())
    with log_context(session_id="s8"):
        live.emit("tool_start", tool="calculate_deadline", args=live.short({"q": "x" * 500}))
    last = live.FEED.events()[before:][-1]
    assert last["session"] == "s8" and len(last["args"]) == live.ARGS_CHARS


def test_evaluation_progress_is_recorded_per_task(tmp_path):
    path = live.start_run(tmp_path, "answer_quality", lambda: (3, 0.0125))
    try:
        results = run_parallel(
            [(f"system: q{i}#0", lambda i=i: {"id": f"q{i}", "condition": "system", "overall": 0.5 + i / 10,
                                                "guardrail_correct": True, "texts": {"answer": "secret"}})
             for i in range(3)]
        )  # fmt: skip
    finally:
        live.finish_run("answer_quality_x.json")
    assert len(results) == 3 and live.RECORDER is None
    lines = live.read_run(path)
    assert lines[0]["status"] == "started" and lines[-1]["status"] == "finished"
    tasks = [x for x in lines if "done" in x]
    assert [t["done"] for t in tasks] == [1, 2, 3] and {t["batch"] for t in tasks} == {1}
    assert "texts" not in tasks[0]["scores"] and tasks[0]["scores"]["guardrail_correct"] == 1.0
    assert live.run_state(lines, path.stat().st_mtime) == "finished"
    assert live.run_state(lines[:-1], 0.0) == "stopped" and live.runs(tmp_path) == [path]

    summary = ld.progress_summary(lines)
    assert (summary["done"], summary["total"], summary["calls"], summary["cost"]) == (3, 3, 3, 0.0125)
    assert summary["report"] == "answer_quality_x.json" and summary["eta"] is None
    assert "overall" in ld.score_names(lines) and "repeat" not in ld.score_names(lines)
    frame = ld.running_frame(lines, "overall")
    assert list(frame["task"]) == [1, 2, 3] and frame["mean"].iloc[-1] == 0.6
    means = ld.condition_means(lines, ["overall"])
    assert means.loc[0, "condition"] == "system" and means.loc[0, "tasks"] == 3
    assert ld.running_spec(frame, "overall")["series"][0]["name"] == "system"


EVENTS = [
    {"time": "2026-12-18T10:00:00.000+00:00", "event": "llm_start", "feature": "Assessment", "model": "m"},
    {"time": "2026-12-18T10:00:01.000+00:00", "event": "llm_call", "feature": "Assessment", "model": "m",
     "input_tokens": 100, "output_tokens": 20, "cost": 0.001},
    {"time": "2026-12-18T10:00:01.100+00:00", "event": "tool_start", "tool": "search_legal_documents", "args": "{}"},
    {"time": "2026-12-18T10:00:01.300+00:00", "event": "tool_call", "tool": "search_legal_documents", "ms": 200},
    {"time": "2026-12-18T10:00:01.400+00:00", "event": "tool_call", "tool": "calculate_deadline", "ms": 2,
     "error": "ValueError", "level": "WARNING"},
    {"time": "2026-12-18T10:00:02.000+00:00", "event": "llm_call", "feature": "Embeddings", "model": "e",
     "input_tokens": 10, "output_tokens": 0, "cost": 0.0001},
    {"time": "2026-12-18T10:00:03.000+00:00", "event": "answered", "seconds": 3.0, "answer": "a1"},
    {"time": "2026-12-18T10:00:03.100+00:00", "event": "evaluation_queued", "kind": "judged", "answer": "a1"},
    {"time": "2026-12-18T10:00:03.200+00:00", "event": "evaluation_queued", "kind": "judged", "answer": "a2"},
    {"time": "2026-12-18T10:00:05.000+00:00", "event": "evaluation_done", "kind": "judged", "answer": "a2"},
]  # fmt: skip


def test_dashboard_tables_totals_and_specs():
    rows = ld.event_rows(EVENTS)
    assert rows[0]["event"] == "evaluation_done" and rows[0]["kind"] == "Evaluation"
    assert {r["kind"] for r in rows} == {"LLM", "Tools", "Evaluation", "App"}
    t = ld.totals(EVENTS)
    assert (t["model calls"], t["input tokens"], t["tool calls"], t["tool errors"]) == (2, 110, 2, 1)
    assert (t["answers"], t["judged"], t["judging"], t["warnings"]) == (1, 1, 1, 1)
    assert (
        ld.waiting_for(EVENTS[:1]) == "m (Assessment)" and ld.waiting_for(EVENTS[:3]) == "tool search_legal_documents"
    )
    assert ld.waiting_for(EVENTS) is None
    assert ld.pending_answers(EVENTS) == {"a1"}

    calls = ld.llm_frame(EVENTS)
    assert list(calls["cumulative cost"]) == [0.001, 0.0011]
    assert len(ld.cost_spec(calls)["series"]) == 3 and ld.feature_spec(calls)["dataset"]["source"].shape[0] == 2
    tools = ld.tool_frame(EVENTS)
    assert set(tools["tool"]) == {"search_legal_documents", "calculate_deadline"} and tools["errors"].sum() == 1
    assert ld.tool_spec(tools)["series"][0]["name"] == "calls"
    assert ld.tool_frame([]).empty and ld.llm_frame([]).empty

    checked = [
        {"answer_id": "a1", "time": "2026-12-18T10:00:03+00:00", "kinds": ["free"], "citation_integrity": 1.0},
        {"answer_id": "a2", "time": "2026-12-18T10:00:04+00:00", "kinds": ["free", "judged"], "overall": 0.8},
    ]
    table = ld.metrics_frame(checked, {"a1"})
    assert list(table["status"]) == ["judging…", "judged"] and pd.isna(table.loc[0, "overall"])
    assert [s["name"] for s in ld.answer_metrics_spec(table, ["overall"])["series"]] == ["overall"]
    assert "system" in ld.prompt_names()


def _dashboard_script(monitor_dir: str, results: str) -> None:
    from pathlib import Path

    from jura_bot_compact.core import live
    from jura_bot_compact.core.logs import log_context
    from jura_bot_compact.ui.live_dashboard import render_live_dashboard

    feed = live.LiveFeed()
    with log_context(session_id="s1"):
        feed.add({"time": "2026-12-18T10:00:01.000+00:00", "event": "llm_call", "session": "s1", "feature": "Chat",
                  "model": "m", "input_tokens": 5, "output_tokens": 5, "cost": 0.001})  # fmt: skip
    params = {"Model": {"chat model": "m", "system prompt": "prompts/system_structured.md"},
              "Embeddings and knowledge base": {"embedding model": "e", "laws in use": "AGG"}}  # fmt: skip
    render_live_dashboard(params, "s1", "t", feed, Path(monitor_dir), Path(results))


def test_live_dashboard_renders_setup_session_and_runs(tmp_path):
    monitor.record(tmp_path / "monitor", "s1", "a1", "free", {"citation_integrity": 1.0, "seconds": 2.0})
    monitor.record(tmp_path / "monitor", "s1", "a1", "judged", {"overall": 0.9})
    live.start_run(tmp_path / "results", "rag_session")
    live.task_done("hybrid: q1#0", 1, 2, {"id": "q1", "condition": "hybrid", "faithfulness": 0.7})
    live.finish_run()
    at = AppTest.from_function(_dashboard_script, args=(str(tmp_path / "monitor"), str(tmp_path / "results")))
    at.run()
    assert not at.exception
    assert any("chat model: `m`" in m.value for m in at.markdown)
    assert any(e.label == "System prompt in use: `system_structured`" for e in at.expander)
    assert at.selectbox(key="live_prompt_t").value == "system_structured"
    assert next(m for m in at.metric if m.label == "Model calls").value == "1"
    assert any("overall" in df.value.columns for df in at.dataframe)  # the metrics of the answers
    at.selectbox(key="live_prompt_t").set_value("judge")
    at.segmented_control(key="live_prompt_view_t").set_value("source").run()
    assert any("---HUMAN---" in c.value for c in at.code)
    at.segmented_control(key="live_view_t").set_value("runs").run()
    assert not at.exception and any(m.label == "Cost so far" for m in at.metric)
    assert any("faithfulness" in df.value.columns for df in at.dataframe)
    at.segmented_control(key="live_view_t").set_value("sessions").run()
    assert not at.exception
    at.toggle(key="live_on_t").set_value(False).run()
    assert not at.exception


def test_answer_shows_a_live_trace_in_developer_mode(monkeypatch):

    fakes(monkeypatch, [AIMessage("variant"), AIMessage("Indication [1]."), AIMessage("Why?\nHow long?\nWho?")])
    at = AppTest.from_file(MAIN, default_timeout=APP_TIMEOUT)
    at.session_state["dev_mode"] = True
    at = submit_case(at.run())
    at.button(key="jb_primary_assess").click().run()
    assert not at.exception
    assert any(c.value.startswith("Live trace") for c in at.caption)  # kept under the answer
    session = at.session_state["sessions"][at.session_state["session_id"]]
    assert all("trace" in m for m in session["messages"] if m["role"] == "assistant")
