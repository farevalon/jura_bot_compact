"""The developer panel (developer mode): parameters, tool log, app log and evaluation runs, in four tabs.

Shown in Settings → Developer, and in the session view as a side drawer when developer mode is on. Each tab
follows the usual practice for its kind of data:
- Parameters: a read-only text window (copyable) of everything that shapes an answer.
- Tool log: one row per tool call, grouped by answer, with arguments, a short result and its duration.
- App log: the structured log (`logs/app.jsonl`) filtered by level, event and text; selecting a line shows
  every line of its answer, i.e. the answer's trace.
- Evaluations: pick a run; headline metrics with the change against the previous run of the same suite, a
  chart per configuration with each metric's pass threshold, the metric over all runs of the suite, and the
  per-question rows, where selecting one shows its scores against the thresholds with the judges' reasons.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import diagnostics
from jura_bot_compact.core.logs import LOG_FILE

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


def history_chart_spec(history: list[dict[str, Any]], metric: str, limit: float | None) -> dict[str, Any]:
    """One metric's mean over the runs of a suite, oldest first, with its pass threshold as a red line."""
    frame = pd.DataFrame(
        {"run": [h["time"].strftime("%Y-%m-%d %H:%M") for h in history], metric: [h.get(metric) for h in history]}
    )
    line: dict[str, Any] = {"type": "line", "name": metric, "encode": {"x": "run", "y": metric}, "connectNulls": True}
    if limit is not None:
        line["markLine"] = {
            "symbol": "none",
            "data": [{"yAxis": limit, "name": "pass threshold"}],
            "label": {"formatter": "pass threshold {c}", "position": "insideEndTop"},
            "itemStyle": {"color": THRESHOLD_COLOR},
        }
    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
        "dataset": {"source": frame},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [line],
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


def render_eval_runs(folder: Path, key: str) -> None:
    runs = diagnostics.eval_runs(folder)
    if not runs:
        st.info(
            "No saved runs: the harness writes them to `evaluation/results/` "
            "(`deepeval test run tests/evals --evals`). The in-app evaluations are in Settings → Evaluation.",
            icon=":material/analytics:",
        )
        return
    labels = {
        r["file"]: f"{r['suite']} · {r['time']:%Y-%m-%d %H:%M} · {r['rows']} rows"
        + (f" · ${r['cost']:.4f}" if r["cost"] is not None else "")
        for r in runs
    }
    picked = st.selectbox("Run", list(labels), format_func=labels.get, key=f"eval_run_{key}")
    run = next(r for r in runs if r["file"] == picked)
    data = diagnostics.load_run(folder / picked)
    limits: dict[str, float] = data["thresholds"]
    metrics, summary = diagnostics.run_summary(folder / picked)
    table = pd.DataFrame(summary)
    rates = [m for m in metrics if diagnostics.is_rate(list(table[m]))]

    previous = next((r for r in runs if r["suite"] == run["suite"] and r["time"] < run["time"]), None)
    before = pd.DataFrame(diagnostics.run_summary(folder / previous["file"])[1]) if previous else None
    if headline := rates[:6] or metrics[:6]:
        _headline(table, before, headline, limits)
        if previous:
            st.caption(f"Change against the previous {run['suite']} run of {previous['time']:%Y-%m-%d %H:%M}.")

    if rates and len(table) > 0:
        st.markdown("**Per configuration** (red tick: the metric's pass threshold)")
        configs = len(table)
        st.echarts_chart(
            threshold_chart_spec(table, rates, limits),
            height=80 + len(rates) * (12 + 12 * configs),
            key=f"eval_chart_{key}",
            alt=f"Mean of each 0-1 metric per configuration in the {run['suite']} run, red ticks at the thresholds",
        )
    st.dataframe(
        table,
        hide_index=True,
        key=f"eval_summary_{key}",
        alt="Means of every metric per configuration",
        column_config={m: st.column_config.ProgressColumn(m, min_value=0, max_value=1, format="%.2f") for m in rates},
    )

    history = diagnostics.suite_history(folder, run["suite"])
    if history_metrics := sorted({m for h in history for m in h if m not in ("time", "file")}):
        st.markdown(f"**Over time:** {len(history)} runs of {run['suite']} (mean over all rows of each run)")
        metric = st.selectbox("Metric", history_metrics, key=f"eval_history_metric_{key}")
        if len(history) < 2:
            st.caption("Only one run of this suite so far: the line starts with the next run.")
        st.echarts_chart(
            history_chart_spec(history, metric, limits.get(metric)),
            height=260,
            key=f"eval_history_{key}",
            alt=f"{metric} over the {len(history)} runs of the {run['suite']} suite against its pass threshold",
        )

    if rows := data.get("rows", []):
        st.markdown("**Per question:** select a row to see its scores, thresholds and the judges' reasons")
        _question_rows(rows, metrics, limits, key)
    with st.expander("All runs: calls and cost"):
        st.dataframe(
            pd.DataFrame(runs).drop(columns=["file"]),
            hide_index=True,
            key=f"eval_runs_{key}",
            alt="Every saved evaluation run with its suite, time, rows, API calls and cost",
        )


def render_developer_panel(
    params: dict[str, dict[str, Any]], session: dict[str, Any], log_dir: Path, results: Path, key: str
) -> None:
    """The four tabs; `key` keeps the widgets apart where the panel is shown twice (Settings, drawer)."""
    tabs = st.tabs(
        [":material/tune: Parameters", ":material/build: Tool log", ":material/receipt_long: App log",
         ":material/analytics: Evaluations"],
        key=f"dev_tabs_{key}",
    )  # fmt: skip
    with tabs[0]:
        render_parameters(params)
    with tabs[1]:
        render_tool_log(session, key)
    with tabs[2]:
        render_app_log(log_dir, key)
    with tabs[3]:
        render_eval_runs(results, key)
