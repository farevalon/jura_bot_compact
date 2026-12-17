"""The developer panel (developer mode): parameters, tool log, app log and evaluation runs, in four tabs.

Shown in Settings → Developer, and in the session view as a side drawer when developer mode is on. Each tab
follows the usual practice for its kind of data:
- Parameters: a read-only text window (copyable) of everything that shapes an answer.
- Tool log: one row per tool call, grouped by answer, with arguments and a short result; errors stand out.
- App log: the tail of `logs/app.log` with a level and text filter, newest last, and a download.
- Evaluations: pick a run; headline metrics with the change against the previous run of the same suite,
  a grouped bar chart per configuration, the means table and the per-question rows; usage over all runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import diagnostics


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
        alt="Every tool call of this session's answers with its arguments and result",
        column_config={
            "arguments": st.column_config.TextColumn(width="large"),
            "result": st.column_config.TextColumn(width="medium"),
        },
    )


def render_app_log(path: Path, key: str) -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        level = st.segmented_control(
            "Level", list(diagnostics.LEVELS), default="INFO", key=f"log_level_{key}", required=True
        )
        lines = st.number_input("Lines", 50, 2000, 200, step=50, key=f"log_lines_{key}")
        contains = st.text_input("Contains", key=f"log_filter_{key}", placeholder="e.g. answered", max_chars=100)
    tail = diagnostics.log_tail(path, int(lines), level, contains)
    st.caption(f"`{path.name}`: {len(tail)} lines (ids, counts and timings only, never question or answer text).")
    text = "\n".join(tail) or "(no matching lines)"
    st.code(text, language=None, height=360, wrap_lines=True)
    st.download_button("Download these lines", text, "app.log", "text/plain", key=f"log_dl_{key}")


def _is_rate(series: pd.Series) -> bool:
    values = series.dropna()
    return not values.empty and bool(values.between(0, 1).all())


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
    metrics, summary = diagnostics.run_summary(folder / picked)
    table = pd.DataFrame(summary)
    rates = [m for m in metrics if _is_rate(table[m])]

    previous = next((r for r in runs if r["suite"] == run["suite"] and r["time"] < run["time"]), None)
    before = pd.DataFrame(diagnostics.run_summary(folder / previous["file"])[1]) if previous else None
    headline = rates[:6] or metrics[:6]
    if headline:
        with st.container(horizontal=True):
            for metric in headline:
                now = pd.to_numeric(table[metric], errors="coerce").mean()
                delta = None
                if before is not None and metric in before:
                    delta = round(now - pd.to_numeric(before[metric], errors="coerce").mean(), 3)
                st.metric(metric, f"{now:.2f}", delta, border=True, help="Mean over the configurations")
        if previous:
            st.caption(f"Change against the previous {run['suite']} run of {previous['time']:%Y-%m-%d %H:%M}.")
    if rates and len(table) > 0:
        st.bar_chart(
            table.set_index("config")[rates],
            stack=False,
            horizontal=True,
            alt=f"Mean of each 0-1 metric per configuration in the {run['suite']} run",
        )
    st.dataframe(
        table,
        hide_index=True,
        key=f"eval_summary_{key}",
        alt="Means of every metric per configuration",
        column_config={m: st.column_config.ProgressColumn(m, min_value=0, max_value=1, format="%.2f") for m in rates},
    )
    with st.expander("Rows per question"):
        st.dataframe(
            pd.DataFrame(diagnostics.run_rows(folder / picked)).astype(str),
            hide_index=True,
            key=f"eval_rows_{key}",
            alt="The run's results per question",
        )
    with st.expander("All runs: calls and cost"):
        st.dataframe(
            pd.DataFrame(runs).drop(columns=["file"]),
            hide_index=True,
            key=f"eval_runs_{key}",
            alt="Every saved evaluation run with its suite, time, rows, API calls and cost",
        )


def render_developer_panel(
    params: dict[str, dict[str, Any]], session: dict[str, Any], log_path: Path, results: Path, key: str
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
        render_app_log(log_path, key)
    with tabs[3]:
        render_eval_runs(results, key)
