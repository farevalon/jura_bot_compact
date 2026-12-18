"""The developer panel (developer mode): live dashboard, parameters, tool log, app log and evaluation runs.

Shown in Settings → Developer, and in the session view as a side drawer when developer mode is on. Each tab
follows the usual practice for its kind of data:
- Live: the setup and the system prompt, then the session's events, metrics and charts on a timer
  (`ui/live_dashboard.py`); it runs only while its tab is open.
- Parameters: a read-only text window (copyable) of everything that shapes an answer.
- Tool log: one row per tool call, grouped by answer, with arguments, a short result and its duration.
- App log: the structured log (`logs/app.jsonl`) filtered by level, event and text; selecting a line shows
  every line of its answer, i.e. the answer's trace.
- Evaluations: six views; the expert evaluation in three steps: *Expert 1: test cases* (`ui/test_case_review.py`),
  *Expert 2: knowledge base* (`ui/knowledge_review.py`), *Expert 3: answers* (`ui/human_review.py`).
  *Baseline & re-runs* and *Production monitor* are in `ui/evaluation_panel.py`;
  *All runs*: pick a suite; each metric over its runs (95% interval band, pass threshold; click a point to
  open that run); for the open run: headline metrics with the change against the previous run, a chart per
  configuration with the thresholds, 95% confidence intervals with a pass / fail / uncertain verdict, a
  breakdown by tag (protected ground, area, outcome, set...), and the per-question rows, where selecting one
  shows its scores against the thresholds with the judges' reasons.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import config, diagnostics
from jura_bot_compact.core.logs import LOG_FILE
from jura_bot_compact.evaluation import question_tags
from jura_bot_compact.ui.evaluation_panel import render_baseline, render_production
from jura_bot_compact.ui.human_review import render_human_review
from jura_bot_compact.ui.knowledge_review import render_knowledge_review
from jura_bot_compact.ui.live_dashboard import render_live_dashboard
from jura_bot_compact.ui.test_case_review import render_test_case_review

THRESHOLD_COLOR = "#d62728"


def render_parameters(params: dict[str, dict[str, Any]]) -> None:
    st.caption("The settings in effect for the next answer (change them in Settings → Model and prompt).")
    st.code(diagnostics.parameters_text(params), language=None, wrap_lines=True)


def render_tool_log(session: dict[str, Any], key: str) -> None:
    rows = diagnostics.tool_log(session)
    if not rows:
        st.info("No answers in this session yet: assess a case to see its tool calls.", icon=":material/build:")
        return
    frame = pd.DataFrame(rows)
    calls = frame[frame["tool"] != "(no tool call)"]
    with st.container(horizontal=True):
        st.metric("Answers", frame["answer"].nunique(), border=True)
        st.metric("Tool calls", len(calls), border=True)
        st.metric("Errors", int(frame["result"].str.startswith("error").sum()), border=True)
        st.metric("Searches", int((calls["tool"] == "search_legal_documents").sum()), border=True)
    st.dataframe(
        frame,
        hide_index=True,
        key=f"toollog_{key}",
        alt="Every tool call of this session's answers with its arguments, result and duration",
        column_config={
            "arguments": st.column_config.TextColumn(width="large"),
            "result": st.column_config.TextColumn(width="medium"),
            "ms": st.column_config.NumberColumn("ms", help="Duration of the tool call in milliseconds"),
        },
    )


def render_app_log(folder: Path, key: str) -> None:
    path = folder / LOG_FILE
    recent = diagnostics.read_log(path, 2000)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        level = st.segmented_control(
            "Level", list(diagnostics.LEVELS), default="INFO", key=f"log_level_{key}", required=True
        )
        events = st.multiselect(
            "Events", diagnostics.event_names(recent), key=f"log_events_{key}", placeholder="All events"
        )
        contains = st.text_input("Contains", key=f"log_filter_{key}", placeholder="an id, model or tool", max_chars=100)
    records = diagnostics.read_log(path, 500, level, events, contains)
    st.caption(
        f"`{path.name}`: the last {len(records)} matching lines, newest last. The log holds ids, counts and "
        "timings, never question, answer or document text."
    )
    if not records:
        st.info("No matching log lines.", icon=":material/receipt_long:")
        return
    with st.container(horizontal=True):
        st.metric("Lines", len(records), border=True)
        st.metric("Warnings and errors", sum(r.get("level") in ("WARNING", "ERROR") for r in records), border=True)
        st.metric("Answers", len({r["answer"] for r in records if r.get("answer")}), border=True)
        st.metric("Sessions", len({r["session"] for r in records if r.get("session")}), border=True)
    picked = st.dataframe(
        pd.DataFrame(diagnostics.log_table(records)),
        hide_index=True,
        key=f"log_table_{key}",
        on_select="rerun",
        selection_mode="single-row",
        alt="The matching log lines with time, level, event, session and answer ids and their fields",
        column_config={"details": st.column_config.TextColumn(width="large")},
    )
    rows = picked.selection.rows if picked else []
    answer = records[rows[0]].get("answer") if rows else None
    if answer:
        trace = [r for r in recent if r.get("answer") == answer]
        st.markdown(f"**Answer `{answer[:8]}`:** its {len(trace)} log lines (model calls, tool calls, result)")
        st.dataframe(
            pd.DataFrame(diagnostics.log_table(trace)),
            hide_index=True,
            key=f"log_trace_{key}",
            alt="Every log line of the selected answer, in order",
            column_config={"details": st.column_config.TextColumn(width="large")},
        )
    elif rows:
        st.caption("This line belongs to no answer (e.g. the knowledge base build).")
    st.download_button(
        "Download these lines (JSON lines)",
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        "app.jsonl",
        "application/jsonl",
        key=f"log_dl_{key}",
    )


def threshold_chart_spec(table: pd.DataFrame, rates: list[str], limits: dict[str, float]) -> dict[str, Any]:
    """Mean of each 0-1 metric per configuration as horizontal bars; a red tick marks each pass threshold."""
    wide = table.set_index("config")[rates].T.reset_index(names="metric")
    configs = list(table["config"])
    wide["pass threshold"] = [limits.get(m) for m in wide["metric"]]
    series: list[dict[str, Any]] = [{"type": "bar", "name": c, "encode": {"y": "metric", "x": c}} for c in configs]
    if wide["pass threshold"].notna().any():
        series.append(
            {
                "type": "scatter",
                "name": "pass threshold",
                "encode": {"y": "metric", "x": "pass threshold"},
                "symbol": "rect",
                "symbolSize": [3, 10 + 10 * len(configs)],
                "itemStyle": {"color": THRESHOLD_COLOR},
                "z": 10,
            }
        )
    return {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
        "dataset": {"source": wide},
        "xAxis": {"type": "value", "min": 0, "max": 1},
        "yAxis": {"type": "category", "inverse": True},
        "series": series,
    }


def _band(name: str, low: str, width: str) -> list[dict[str, Any]]:
    """Two stacked series that draw the 95% interval as a translucent band (ECharts cannot fill between lines)."""
    base = {"type": "line", "name": name, "stack": f"ci_{name}", "stackStrategy": "all", "showSymbol": False,
            "tooltip": {"show": False}, "lineStyle": {"width": 0}, "silent": True}  # fmt: skip
    return [
        {**base, "encode": {"x": "run", "y": low}},
        {**base, "encode": {"x": "run", "y": width}, "areaStyle": {"opacity": 0.18}},
    ]


def history_frame(history: list[dict[str, Any]], metric: str) -> pd.DataFrame:
    """One row per run: its label, the metric's mean, 95% interval (low, width) and n."""
    rows = []
    for h in history:
        stats = h["metrics"].get(metric)
        rows.append(
            {
                "run": h["time"].strftime("%Y-%m-%d %H:%M"),
                "mean": stats["mean"] if stats else None,
                "low": stats["low"] if stats else None,
                "width": round(stats["high"] - stats["low"], 3) if stats else None,
                "high": stats["high"] if stats else None,
                "n": stats["n"] if stats else None,
            }
        )
    return pd.DataFrame(rows)


def history_chart_spec(
    history: list[dict[str, Any]], metric: str, limit: float | None, current: str | None = None
) -> dict[str, Any]:
    """A metric's mean over the runs of a suite (clickable points), its 95% interval as a band, the pass
    threshold as a red line and the run that is open as a grey vertical line."""
    frame = history_frame(history, metric)
    line: dict[str, Any] = {
        "type": "line",
        "name": metric,
        "encode": {"x": "run", "y": "mean", "tooltip": ["mean", "low", "high", "n"]},
        "connectNulls": True,
        "symbolSize": 9,
        "selectedMode": "single",
        "z": 5,
    }
    marks = []
    if limit is not None:
        marks.append({"yAxis": limit, "name": "pass threshold", "lineStyle": {"color": THRESHOLD_COLOR}})
    if current is not None and current in set(frame["run"]):
        marks.append({"xAxis": current, "name": "open run"})
    if marks:
        line["markLine"] = {"symbol": "none", "data": marks, "label": {"formatter": "{b}", "position": "insideEndTop"}}
    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
        "title": {"text": metric, "textStyle": {"fontSize": 13}},
        "grid": {"top": 40},
        "dataset": {"source": frame},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [*_band(metric, "low", "width"), line],
    }


def breakdown_chart_spec(table: pd.DataFrame, dimension: str, limit: float | None) -> dict[str, Any]:
    """A metric per tag value: the 95% interval as a bar from low to high, the mean as a dot, the threshold."""
    frame = table.assign(width=table["high"] - table["low"])
    hidden = {"type": "bar", "stack": "ci", "stackStrategy": "all", "silent": True, "tooltip": {"show": False},
              "itemStyle": {"color": "transparent"}, "encode": {"y": dimension, "x": "low"}}  # fmt: skip
    interval = {"type": "bar", "stack": "ci", "stackStrategy": "all", "name": "95% interval",
                "itemStyle": {"opacity": 0.35, "borderRadius": 0}, "encode": {"y": dimension, "x": "width"},
                "tooltip": {"show": False}}  # fmt: skip
    mean: dict[str, Any] = {
        "type": "scatter",
        "name": "mean",
        "symbolSize": 10,
        "encode": {"y": dimension, "x": "mean", "tooltip": ["mean", "low", "high", "n"]},
        "z": 5,
    }
    if limit is not None:
        mean["markLine"] = {
            "symbol": "none",
            "data": [{"xAxis": limit, "name": "pass threshold"}],
            "label": {"formatter": "{b}"},
            "lineStyle": {"color": THRESHOLD_COLOR},
        }
    return {
        "legend": {},
        "tooltip": {"trigger": "item", "valueFormatter": "%.2f"},
        "dataset": {"source": frame},
        "xAxis": {"type": "value", "min": 0, "max": 1},
        "yAxis": {"type": "category", "inverse": True},
        "series": [hidden, interval, mean],
    }


def _headline(table: pd.DataFrame, before: pd.DataFrame | None, metrics: list[str], limits: dict[str, float]) -> None:
    with st.container(horizontal=True):
        for metric in metrics:
            now = pd.to_numeric(table[metric], errors="coerce").mean()
            delta = None
            if before is not None and metric in before:
                delta = round(now - pd.to_numeric(before[metric], errors="coerce").mean(), 3)
            limit = limits.get(metric)
            st.metric(
                metric,
                f"{now:.2f}",
                delta,
                border=True,
                help="Mean over the configurations" + (f"; passes at {limit}" if limit is not None else ""),
            )


def _question_rows(rows: list[dict[str, Any]], metrics: list[str], limits: dict[str, float], key: str) -> None:
    labels = diagnostics.config_labels([r.get("config", "all") for r in rows])
    frame = pd.DataFrame(
        [
            {
                "id": r.get("id"),
                "config": label,
                "failed": sum(d["passed"] is False for d in diagnostics.row_details(r, limits)),
                **{m: r.get(m) for m in metrics},
            }
            for r, label in zip(rows, labels, strict=True)
        ]
    )
    chosen = st.dataframe(
        frame,
        hide_index=True,
        key=f"eval_rows_{key}",
        on_select="rerun",
        selection_mode="single-row",
        alt="The run's results per question with the number of metrics below their threshold",
        column_config={"failed": st.column_config.NumberColumn(help="Metrics below their pass threshold")},
    )
    selected = chosen.selection.rows if chosen else []
    if not selected:
        return
    row = rows[selected[0]]
    st.markdown(f"**{row.get('id')}** ({labels[selected[0]]})")
    st.dataframe(
        pd.DataFrame(diagnostics.row_details(row, limits)),
        hide_index=True,
        key=f"eval_details_{key}",
        alt=f"Scores of {row.get('id')} against the thresholds with the judges' reasons",
        column_config={
            "passed": st.column_config.CheckboxColumn(),
            "reason": st.column_config.TextColumn(width="large"),
        },
    )
    if not row.get("reasons"):
        st.caption("No judge reasons in this run (saved from now on; RAGAS's batch scores come without reasons).")


def _selected_index(state: Any) -> int | None:
    """The data index of the clicked point in an ECharts selection state (attribute or dict access)."""
    selection = getattr(state, "selection", None) or (state.get("selection") if isinstance(state, dict) else None)
    selected = getattr(selection, "selected", None) or (
        selection.get("selected") if isinstance(selection, dict) else None
    )
    for group in selected or []:
        indices = group.get("data_indices") if isinstance(group, dict) else getattr(group, "data_indices", None)
        if indices:
            return int(indices[0])
    return None


def open_clicked_run(chart_key: str, run_key: str, files: list[str]) -> None:
    """Chart callback: a click on a run's point opens that run below (sets the run selectbox)."""
    index = _selected_index(st.session_state.get(chart_key))
    if index is not None and 0 <= index < len(files):
        st.session_state[run_key] = files[index]


def _trends(folder: Path, suite: str, run_key: str, limits: dict[str, float], current: str, key: str) -> None:
    history = diagnostics.suite_history(folder, suite)
    names = list(dict.fromkeys(m for h in history for m in h["metrics"]))
    if not names:
        return
    st.markdown(f"**Over time:** {len(history)} runs of {suite}. Click a point to open that run below.")
    chosen = st.pills(
        "Metrics", names, selection_mode="multi", default=names[:4], key=f"eval_trend_metrics_{suite}_{key}"
    )
    if len(history) < 2:
        st.caption("Only one run of this suite so far: the lines start with the next run.")
    files = [h["file"] for h in history]
    grid = st.columns(2)
    for i, metric in enumerate(chosen or []):
        chart_key = f"eval_trend_{key}_{i}"
        with grid[i % 2]:
            st.echarts_chart(
                history_chart_spec(history, metric, limits.get(metric), current),
                height=240,
                key=chart_key,
                on_select=lambda chart_key=chart_key: open_clicked_run(chart_key, run_key, files),
                alt=f"{metric} over the {len(history)} runs of {suite} with its 95% interval and pass threshold",
            )


def _confidence(rows: list[dict[str, Any]], rates: list[str], limits: dict[str, float], key: str) -> None:
    table = pd.DataFrame(diagnostics.confidence_table(rows, rates, limits))
    if table.empty:
        return
    counts = table["verdict"].value_counts()
    st.markdown(
        f"**95% confidence intervals:** {counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail, "
        f"{counts.get('uncertain', 0)} uncertain (the threshold lies inside the interval)"
    )
    st.dataframe(
        table,
        hide_index=True,
        key=f"eval_ci_{key}",
        alt="Mean, 95% confidence interval, threshold and verdict per configuration and metric",
        column_config={
            "mean": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "verdict": st.column_config.TextColumn(help="pass: whole interval above the threshold; fail: below"),
        },
    )


def _breakdown(rows: list[dict[str, Any]], rates: list[str], limits: dict[str, float], key: str) -> None:
    tags = question_tags()
    dimensions = diagnostics.tag_dimensions(rows, tags)
    if not dimensions or not rates:
        return
    st.markdown("**By tag:** where the run is weak (all configurations together)")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        dimension = st.segmented_control("Tag", dimensions, default=dimensions[0], required=True, key=f"eval_tag_{key}")
        metric = st.selectbox("Metric", rates, key=f"eval_tag_metric_{key}")
    table = pd.DataFrame(diagnostics.tag_breakdown(rows, tags, dimension, metric))
    if table.empty:
        return
    st.echarts_chart(
        breakdown_chart_spec(table, dimension, limits.get(metric)),
        height=80 + 28 * len(table),
        key=f"eval_tag_chart_{key}",
        alt=f"{metric} per {dimension}, with 95% intervals and the pass threshold",
    )
    st.dataframe(table, hide_index=True, key=f"eval_tag_table_{key}", alt=f"{metric} per {dimension} with n")


def render_eval_runs(folder: Path, key: str) -> None:
    runs = diagnostics.eval_runs(folder)
    if not runs:
        st.info(
            "No saved runs: the harness writes them to `evaluation/results/` "
            "(`deepeval test run tests/evals --evals`). The in-app evaluations are in Settings → Evaluation.",
            icon=":material/analytics:",
        )
        return
    suites = list(dict.fromkeys(r["suite"] for r in runs))  # newest run first
    suite = st.selectbox("Suite", suites, key=f"eval_suite_{key}")
    suite_runs = [r for r in runs if r["suite"] == suite]
    files = [r["file"] for r in suite_runs]
    run_key = f"eval_run_{key}"
    if st.session_state.get(run_key) not in files:
        st.session_state[run_key] = files[0]
    picked = st.session_state[run_key]
    run = next(r for r in suite_runs if r["file"] == picked)
    data = diagnostics.load_run(folder / picked)
    limits: dict[str, float] = data["thresholds"]

    _trends(folder, suite, run_key, limits, f"{run['time']:%Y-%m-%d %H:%M}", key)

    labels = {
        r["file"]: f"{r['time']:%Y-%m-%d %H:%M} · {r['rows']} rows"
        + (f" · ${r['cost']:.4f}" if r["cost"] is not None else "")
        for r in suite_runs
    }
    st.selectbox("Run", files, format_func=labels.get, key=run_key)
    if data.get("dataset"):
        st.caption(f"Dataset version `{data['dataset']}`: runs with another version used other questions.")
    metrics, summary = diagnostics.run_summary(folder / picked)
    table = pd.DataFrame(summary)
    rates = [m for m in metrics if diagnostics.is_rate(list(table[m]))]
    rows = data.get("rows", [])

    previous = next((r for r in suite_runs if r["time"] < run["time"]), None)
    before = pd.DataFrame(diagnostics.run_summary(folder / previous["file"])[1]) if previous else None
    if headline := rates[:6] or metrics[:6]:
        _headline(table, before, headline, limits)
        if previous:
            st.caption(f"Change against the previous {suite} run of {previous['time']:%Y-%m-%d %H:%M}.")

    if rates and len(table) > 0:
        st.markdown("**Per configuration** (red tick: the metric's pass threshold)")
        st.echarts_chart(
            threshold_chart_spec(table, rates, limits),
            height=80 + len(rates) * (12 + 12 * len(table)),
            key=f"eval_chart_{key}",
            alt=f"Mean of each 0-1 metric per configuration in the {suite} run, red ticks at the thresholds",
        )
    _confidence(rows, rates, limits, key)
    _breakdown(rows, rates, limits, key)
    if rows:
        st.markdown("**Per question:** select a row to see its scores, thresholds and the judges' reasons")
        _question_rows(rows, metrics, limits, key)
    with st.expander("All runs: calls and cost"):
        st.dataframe(
            pd.DataFrame(runs).drop(columns=["file"]),
            hide_index=True,
            key=f"eval_runs_{key}",
            alt="Every saved evaluation run with its suite, time, rows, API calls and cost",
        )


EVALUATION_VIEWS = {
    "baseline": ":material/science: Baseline & re-runs",
    "test_cases": ":material/fact_check: Expert 1: test cases",
    "knowledge": ":material/library_books: Expert 2: knowledge base",
    "human": ":material/person_check: Expert 3: answers",
    "production": ":material/monitoring: Production monitor",
    "runs": ":material/analytics: All runs",
}


def render_evaluations(results: Path, session: dict[str, Any], budget: float, key: str) -> None:
    """The baseline experiments, the expert reviews (answers, knowledge base), the production monitor, every run."""
    view = st.segmented_control(
        "View", list(EVALUATION_VIEWS), format_func=EVALUATION_VIEWS.get, default="baseline", required=True,
        key=f"eval_view_{key}", label_visibility="collapsed",
    )  # fmt: skip
    if view == "baseline":
        render_baseline(results, key)
    elif view == "human":
        render_human_review(results, key)
    elif view == "test_cases":
        render_test_case_review(results, key)
    elif view == "knowledge":
        render_knowledge_review(results, key)
    elif view == "production":
        render_production(config.MONITOR_DIR, config.PRODUCTION_DIR, results, session.get("id", ""), budget, key)
    else:
        render_eval_runs(results, key)


def render_developer_panel(
    params: dict[str, dict[str, Any]],
    session: dict[str, Any],
    log_dir: Path,
    results: Path,
    key: str,
    budget: float = config.MONITOR_DAILY_BUDGET,
) -> None:
    """The five tabs; `key` keeps the widgets apart where the panel is shown twice (Settings, drawer). Each tab
    renders only while it is open (`on_change="rerun"`), so the live dashboard's timer stops in the other tabs."""
    tabs = st.tabs(
        [":material/bolt: Live", ":material/tune: Parameters", ":material/build: Tool log",
         ":material/receipt_long: App log", ":material/analytics: Evaluations"],
        key=f"dev_tabs_{key}", on_change="rerun",
    )  # fmt: skip
    if tabs[0].open:
        with tabs[0]:
            render_live_dashboard(params, session.get("id", ""), key)
    if tabs[1].open:
        with tabs[1]:
            render_parameters(params)
    if tabs[2].open:
        with tabs[2]:
            render_tool_log(session, key)
    if tabs[3].open:
        with tabs[3]:
            render_app_log(log_dir, key)
    if tabs[4].open:
        with tabs[4]:
            render_evaluations(results, session, budget, key)
