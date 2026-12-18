"""The live dashboard of developer mode: the current setup, what the agent, the models, the tools and the
evaluations do as it happens, how the metrics fill up, and charts for this session and across sessions.

Where "live" comes from (`core/live.py`):
- While an answer is written, Streamlit runs no other code of the session, so the answer shows its own live
  trace (`render_trace`, in the answer's status box) from the events of its thread.
- Between answers the dashboard refreshes every few seconds (`st.fragment(run_every=...)`): new log events,
  background judges finishing, and evaluation runs of another process (their progress files).
"""

from __future__ import annotations

import string
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import config, live
from jura_bot_compact.core.prompts import load_prompt, prompt_profile
from jura_bot_compact.evaluation import monitor, survey
from jura_bot_compact.ui.evaluation_panel import (
    PRODUCTION_FREE,
    PRODUCTION_HUMAN,
    PRODUCTION_JUDGED,
    PRODUCTION_REFERENCED,
    session_trend,
    trend_spec,
)

KINDS = {
    "LLM": ("llm_start", "llm_call", "usage_not_recorded"),
    "Tools": ("tool_start", "tool_call"),
    "Evaluation": ("evaluation_queued", "evaluation_done", "evaluation_failed", "evaluation_task"),
}
INTERVALS = {"2 s": 2, "5 s": 5, "15 s": 15}
SETUP_KEYS = {
    "Model": ["chat model", "temperature", "max tokens", "reasoning", "system prompt", "judge model (evaluations)"],
    "Embeddings and knowledge base": ["embedding model", "vector store", "chunk size (characters)", "chunks",
                                      "laws in use"],
    "Retrieval and agent": ["strategy", "top k (passages per search)", "query translation",
                            "max tool steps per question"],
}  # fmt: skip


# ---------- data ----------
def kind_of(event: str) -> str:
    return next((k for k, names in KINDS.items() if event in names), "App")


def event_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Events as table rows, newest first: time, kind, event, what (model, tool or check), duration, tokens, cost."""
    rows = []
    for e in reversed(events):
        name = str(e.get("event"))
        what = e.get("tool") or e.get("model") or e.get("kind") or e.get("label") or ""
        if e.get("feature") and e.get("model"):
            what = f"{e['feature']} · {e['model']}"
        tokens = (e.get("input_tokens") or 0) + (e.get("output_tokens") or 0)
        seconds = e.get("seconds") if e.get("seconds") is not None else (e["ms"] / 1000 if e.get("ms") else None)
        rows.append(
            {
                "time": str(e.get("time", ""))[11:23],
                "kind": kind_of(name),
                "event": name,
                "what": what,
                "detail": e.get("args") or e.get("error") or "",
                "seconds": seconds,
                "tokens": tokens or None,
                "cost": e.get("cost"),
                "answer": str(e.get("answer") or "")[:8],
                "level": e.get("level", "INFO"),
            }
        )
    return rows


def totals(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Running totals of a list of events: model calls, tokens, cost, tool calls, answers and evaluations."""
    calls = [e for e in events if e.get("event") == "llm_call"]
    tools = [e for e in events if e.get("event") == "tool_call"]
    queued = sum(e.get("event") == "evaluation_queued" for e in events)
    judged = sum(e.get("event") == "evaluation_done" and e.get("kind") != "free" for e in events)
    failed = sum(e.get("event") == "evaluation_failed" for e in events)
    return {
        "model calls": len(calls),
        "input tokens": sum(e.get("input_tokens") or 0 for e in calls),
        "output tokens": sum(e.get("output_tokens") or 0 for e in calls),
        "cost": round(sum(e.get("cost") or 0.0 for e in calls), 5),
        "tool calls": len(tools),
        "tool errors": sum("error" in e for e in tools),
        "answers": sum(e.get("event") == "answered" for e in events),
        "judged": judged,
        "judging": max(0, queued - judged - failed),
        "warnings": sum(e.get("level") in ("WARNING", "ERROR") for e in events),
    }


def waiting_for(events: list[dict[str, Any]]) -> str | None:
    """What the answer is waiting for right now: the last model call or tool call that started and has not ended."""
    for e in reversed(events):
        name = e.get("event")
        if name in ("llm_call", "tool_call", "answered"):
            return None
        if name == "llm_start":
            return f"{e.get('model')} ({e.get('feature')})"
        if name == "tool_start":
            return f"tool {e.get('tool')}"
    return None


def llm_frame(events: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per model or embedding call: time, feature, model, tokens, cost and the cumulative cost."""
    rows = [
        {
            "time": str(e.get("time", ""))[11:19],
            "feature": e.get("feature", "-"),
            "model": e.get("model", "-"),
            "input tokens": e.get("input_tokens") or 0,
            "output tokens": e.get("output_tokens") or 0,
            "cost": e.get("cost") or 0.0,
        }
        for e in events
        if e.get("event") == "llm_call"
    ]
    frame = pd.DataFrame(rows, columns=["time", "feature", "model", "input tokens", "output tokens", "cost"])
    frame["call"] = range(1, len(frame) + 1)
    frame["cumulative cost"] = frame["cost"].cumsum().round(5)
    return frame


def tool_frame(events: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {"tool": e.get("tool"), "ms": e.get("ms") or 0, "error": "error" in e}
        for e in events
        if e.get("event") == "tool_call"
    ]
    frame = pd.DataFrame(rows, columns=["tool", "ms", "error"])
    if frame.empty:
        return pd.DataFrame(columns=["tool", "calls", "mean ms", "errors"])
    return (
        frame.groupby("tool")
        .agg(calls=("ms", "size"), **{"mean ms": ("ms", "mean")}, errors=("error", "sum"))
        .round(0)
        .reset_index()
    )


def metrics_frame(rows: list[dict[str, Any]], judging: set[str]) -> pd.DataFrame:
    """This session's answers with their checks as they arrive; `judging` = answers whose judge is still running."""
    names = [
        n
        for n in (*PRODUCTION_HUMAN, *PRODUCTION_JUDGED, *PRODUCTION_FREE, *PRODUCTION_REFERENCED)
        if any(n in r for r in rows)
    ]
    table = []
    for n, row in enumerate(rows, 1):
        status = (
            "judging…" if row["answer_id"] in judging else ("judged" if "judged" in row.get("kinds", []) else "free")
        )
        table.append(
            {"answer": n, "id": row["answer_id"][:8], "time": row["time"][11:19], "status": status,
             "seconds": row.get("seconds"), "cost": row.get("cost"), **{m: row.get(m) for m in names}}
        )  # fmt: skip
    return pd.DataFrame(table)


def pending_answers(events: list[dict[str, Any]]) -> set[str]:
    """Answers with a judged check queued that has not finished or failed yet."""
    open_: dict[str, int] = {}
    for e in events:
        answer = e.get("answer")
        if not answer:
            continue
        if e.get("event") == "evaluation_queued":
            open_[answer] = open_.get(answer, 0) + 1
        elif e.get("event") == "evaluation_failed" or (e.get("event") == "evaluation_done" and e.get("kind") != "free"):
            open_[answer] = open_.get(answer, 0) - 1
    return {a for a, n in open_.items() if n > 0}


def progress_summary(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """An evaluation run so far: its name, the current batch's done / total, calls, cost, elapsed time and ETA."""
    tasks = [line for line in lines if "done" in line]
    last = tasks[-1] if tasks else {}
    done, total = last.get("done", 0), last.get("total", 0)
    elapsed = (lines[-1].get("elapsed") or 0.0) if lines else 0.0
    batch_start = next((t.get("elapsed", 0.0) for t in tasks if t.get("batch") == last.get("batch")), 0.0)
    rate = (elapsed - batch_start) / done if done else None
    return {
        "name": next((line.get("name") for line in lines if line.get("name")), "-"),
        "batch": last.get("batch", 0),
        "done": done,
        "total": total,
        "tasks": len(tasks),
        "calls": (lines[-1].get("calls") or 0) if lines else 0,
        "cost": (lines[-1].get("cost") or 0.0) if lines else 0.0,
        "elapsed": elapsed,
        "eta": round(rate * (total - done)) if rate is not None and total > done else None,
        "report": next((line.get("report") for line in lines if line.get("report")), None),
    }


def _group(scores: dict[str, Any]) -> str:
    return str(scores.get("condition") or scores.get("config") or scores.get("set") or "all")


def running_frame(lines: list[dict[str, Any]], metric: str) -> pd.DataFrame:
    """The running mean of a metric per condition after each finished task (the metric filling up)."""
    sums: dict[str, list[float]] = {}
    rows = []
    for n, line in enumerate((x for x in lines if x.get("scores")), 1):
        value = line["scores"].get(metric)
        if not isinstance(value, int | float):
            continue
        group = _group(line["scores"])
        sums.setdefault(group, []).append(float(value))
        rows.append({"task": n, "condition": group, "mean": round(sum(sums[group]) / len(sums[group]), 3)})
    return pd.DataFrame(rows, columns=["task", "condition", "mean"])


def score_names(lines: list[dict[str, Any]]) -> list[str]:
    skip = {"repeat", "seconds", "contexts", "cost", "tokens", "input_tokens", "output_tokens", "statements"}
    names = dict.fromkeys(k for x in lines for k, v in (x.get("scores") or {}).items() if isinstance(v, int | float))
    return [n for n in names if n not in skip]


def condition_means(lines: list[dict[str, Any]], metrics: list[str]) -> pd.DataFrame:
    groups: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        if line.get("scores"):
            groups.setdefault(_group(line["scores"]), []).append(line["scores"])
    rows = []
    for group, items in groups.items():
        row: dict[str, Any] = {"condition": group, "tasks": len(items)}
        for m in metrics:
            values = [float(i[m]) for i in items if isinstance(i.get(m), int | float)]
            row[m] = round(sum(values) / len(values), 3) if values else None
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- chart specs ----------
def cost_spec(frame: pd.DataFrame) -> dict[str, Any]:
    """Tokens per call as bars (left axis) and the cumulative cost as a line (right axis)."""
    return {
        "legend": {},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": frame},
        "xAxis": {"type": "category", "name": "call"},
        "yAxis": [{"type": "value", "name": "tokens"}, {"type": "value", "name": "US$", "position": "right"}],
        "series": [
            {"type": "bar", "name": "input tokens", "stack": "t", "encode": {"x": "call", "y": "input tokens",
             "tooltip": ["time", "feature", "model", "input tokens"]}},
            {"type": "bar", "name": "output tokens", "stack": "t", "encode": {"x": "call", "y": "output tokens"}},
            {"type": "line", "name": "cumulative cost", "yAxisIndex": 1, "encode": {"x": "call",
             "y": "cumulative cost"}},
        ],
    }  # fmt: skip


def feature_spec(frame: pd.DataFrame) -> dict[str, Any]:
    """Calls and cost per feature (chat, query translation, embeddings, follow-ups, judges)."""
    table = frame.groupby("feature").agg(calls=("call", "size"), cost=("cost", "sum")).round(5).reset_index()
    return {
        "legend": {},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": table},
        "xAxis": [{"type": "value", "name": "calls"}, {"type": "value", "name": "US$", "position": "top"}],
        "yAxis": {"type": "category", "inverse": True},
        "grid": {"left": 150},
        "series": [
            {"type": "bar", "name": "calls", "encode": {"y": "feature", "x": "calls"}},
            {"type": "bar", "name": "cost", "xAxisIndex": 1, "encode": {"y": "feature", "x": "cost"}},
        ],
    }


def tool_spec(table: pd.DataFrame) -> dict[str, Any]:
    return {
        "legend": {},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": table},
        "xAxis": [{"type": "value", "name": "calls"}, {"type": "value", "name": "ms", "position": "top"}],
        "yAxis": {"type": "category", "inverse": True},
        "grid": {"left": 190},
        "series": [
            {"type": "bar", "name": "calls", "encode": {"y": "tool", "x": "calls"}},
            {"type": "bar", "name": "mean ms", "xAxisIndex": 1, "encode": {"y": "tool", "x": "mean ms"}},
        ],
    }


def answer_metrics_spec(frame: pd.DataFrame, metrics: list[str]) -> dict[str, Any]:
    """One group of bars per answer, one bar per 0-1 check; missing bars are checks still running."""
    return {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
        "dataset": {"source": frame.assign(answer=frame["answer"].astype(str))},
        "xAxis": {"type": "category", "name": "answer"},
        "yAxis": {"type": "value", "min": 0, "max": 1},
        "series": [{"type": "bar", "name": m, "encode": {"x": "answer", "y": m}} for m in metrics],
    }


def running_spec(frame: pd.DataFrame, metric: str) -> dict[str, Any]:
    """The running mean of a metric per condition over the finished tasks."""
    groups = list(dict.fromkeys(frame["condition"]))
    return {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
        "title": {"text": f"{metric}: running mean", "textStyle": {"fontSize": 13}},
        "grid": {"top": 50},
        "xAxis": {"type": "value", "name": "task", "minInterval": 1},
        "yAxis": {"type": "value", "scale": True},
        "series": [
            {
                "type": "line",
                "name": g,
                "showSymbol": False,
                "data": frame.loc[frame["condition"] == g, ["task", "mean"]].values.tolist(),
            }
            for g in groups
        ],
    }


# ---------- views ----------
class _Keep(dict):
    """Placeholders the viewer cannot fill stay as they are (`{question}` in a judge prompt)."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def prompt_names() -> list[str]:
    return sorted(p.stem for p in config.PROMPTS_DIR.glob("*.md"))


def render_prompt_viewer(current: str, laws: str, key: str) -> None:
    """Any prompt file, rendered as the model gets it (the secret marker hidden) or as written."""
    names = prompt_names()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        name = st.selectbox(
            "Prompt", names, index=names.index(current) if current in names else 0, key=f"live_prompt_{key}",
            format_func=lambda n: f"{n} (in use)" if n == current else n,
        )  # fmt: skip
        view = st.segmented_control(
            "View", ["rendered", "source"], default="rendered", required=True, key=f"live_prompt_view_{key}",
            format_func=str.capitalize,
        )  # fmt: skip
    system, human = load_prompt(name)
    profile = prompt_profile(system)
    st.caption(f"`prompts/{name}.md` · {profile['words']} words · {profile['sections']} sections · "
               f"{profile['rules']} rules")  # fmt: skip
    values = _Keep(today=date.today().isoformat(), canary="[internal marker]", laws=laws)
    with st.container(height=420, border=True):
        if view == "source":
            st.code(system + (f"\n\n---HUMAN---\n\n{human}" if human else ""), language="markdown", wrap_lines=True)
        else:
            st.markdown(string.Formatter().vformat(system, (), values))
            if human:
                st.markdown("**Human message**")
                st.code(human, language="markdown", wrap_lines=True)


def render_setup(params: dict[str, dict[str, Any]], key: str) -> None:
    """The setup of the agent, the model and the embeddings, and the system prompt in use."""
    model = params.get("Model", {})
    prompt = str(model.get("system prompt", "prompts/system.md")).removeprefix("prompts/").removesuffix(".md")
    laws = str(params.get("Embeddings and knowledge base", {}).get("laws in use", "-"))
    with st.container(horizontal=True):
        for group, names in SETUP_KEYS.items():
            values = params.get(group, {})
            with st.container(border=True):
                st.markdown(f"**{group}**")
                st.markdown("\n".join(f"- {n}: `{values[n]}`" for n in names if n in values))
    with st.expander(f"System prompt in use: `{prompt}`", icon=":material/article:"):
        render_prompt_viewer(prompt, laws, key)


def render_trace(placeholder: Any, events: list[dict[str, Any]]) -> None:
    """The live trace of the answer being written (developer mode): totals, what it waits for, the events."""
    t = totals(events)
    with placeholder.container():
        wait = waiting_for(events)
        st.caption(
            f"Live trace · {t['model calls']} model calls · {t['input tokens'] + t['output tokens']:,} tokens · "
            f"${t['cost']:.4f} · {t['tool calls']} tool calls" + (f" · waiting for {wait}" if wait else "")
        )
        st.dataframe(
            pd.DataFrame(event_rows(events)).drop(columns=["answer", "level"], errors="ignore").head(30),
            hide_index=True,
            height=220,
            alt="The model and tool calls of the answer being written, newest first",
        )


def _session_view(feed: live.LiveFeed, session_id: str, monitor_dir: Path, key: str) -> None:
    events = feed.events(session_id)
    t = totals(events)
    with st.container(horizontal=True):
        st.metric("Answers", t["answers"], border=True)
        st.metric("Model calls", t["model calls"], border=True)
        st.metric("Tokens", f"{t['input tokens'] + t['output tokens']:,}", border=True,
                  help=f"{t['input tokens']:,} in / {t['output tokens']:,} out")  # fmt: skip
        st.metric("Cost", f"${t['cost']:.4f}", border=True, help="This session's calls, judges included")
        st.metric("Tool calls", t["tool calls"], border=True, help=f"{t['tool errors']} with an error")
        st.metric("Judged", t["judged"], border=True, help=f"{t['judging']} still running in the background")
    st.markdown("**Events** (newest first): the agent, the models, the tools and the evaluations of this session")
    kinds = st.pills("Show", [*KINDS, "App"], selection_mode="multi", default=[*KINDS, "App"],
                     key=f"live_kinds_{key}")  # fmt: skip
    rows = [r for r in event_rows(events) if r["kind"] in (kinds or [])]
    if rows:
        st.dataframe(
            pd.DataFrame(rows[:300]),
            hide_index=True,
            height=300,
            key=f"live_events_{key}",
            alt="The latest events of this session with their kind, model or tool, duration, tokens and cost",
            column_config={
                "cost": st.column_config.NumberColumn(format="$%.5f"),
                "detail": st.column_config.TextColumn(width="medium"),
            },
        )
    else:
        st.caption("No events in this session yet: assess a case.")

    st.markdown("**Metrics of this session's answers** (filled in as the checks finish)")
    checked = survey.human_columns(monitor.answers(monitor_dir, session_id))
    if checked:
        table = metrics_frame(checked, pending_answers(events))
        rates = [m for m in ("csat", *PRODUCTION_JUDGED, *PRODUCTION_FREE[:2]) if m in table and table[m].notna().any()]
        st.dataframe(
            table,
            hide_index=True,
            key=f"live_metrics_{key}",
            alt="Each answer of this session with its free and judged checks; empty cells are still running",
            column_config={m: st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
                           for m in (*PRODUCTION_HUMAN, *PRODUCTION_JUDGED, *PRODUCTION_REFERENCED,
                                     *PRODUCTION_FREE[:2])},
        )  # fmt: skip
        if rates:
            st.echarts_chart(answer_metrics_spec(table, rates), height=260, key=f"live_metric_chart_{key}",
                             alt="The 0-1 checks of each answer of this session")  # fmt: skip
    else:
        st.caption("No checked answers yet (Settings → Developer → Production evaluation).")

    calls = llm_frame(events)
    if not calls.empty:
        left, right = st.columns(2)
        with left:
            st.markdown("**Tokens per call and cumulative cost**")
            st.echarts_chart(cost_spec(calls), height=280, key=f"live_cost_{key}",
                             alt="Tokens of each model call of this session and the cumulative cost")  # fmt: skip
        with right:
            st.markdown("**Calls and cost per feature**")
            st.echarts_chart(feature_spec(calls), height=280, key=f"live_features_{key}",
                             alt="Model calls and cost per feature in this session")  # fmt: skip
    tools = tool_frame(events)
    if not tools.empty:
        st.markdown("**Tool calls** (count and mean duration)")
        st.echarts_chart(tool_spec(tools), height=60 + 40 * len(tools), key=f"live_tools_{key}",
                         alt="Calls and mean duration per tool in this session")  # fmt: skip


def _sessions_view(monitor_dir: Path, key: str) -> None:
    rows = survey.human_columns(monitor.answers(monitor_dir))
    candidates = (*PRODUCTION_JUDGED, *PRODUCTION_HUMAN, *PRODUCTION_FREE[:2], "seconds", "cost")
    names = [m for m in candidates if any(m in r for r in rows)]
    if not names:
        st.caption("No checked answers yet.")
        return
    metric = st.segmented_control("Across sessions", names, default=names[0], required=True,
                                  key=f"live_trend_{key}")  # fmt: skip
    trend = session_trend(rows, metric)
    if len(trend) > 1:
        spec = trend_spec(trend, metric)
        if metric in ("seconds", "cost"):
            spec["yAxis"] = {"type": "value"}
        st.echarts_chart(spec, height=280, key=f"live_trend_chart_{key}",
                         alt=f"{metric} per app session over time with its rolling median")  # fmt: skip
    else:
        st.caption("The trend starts with the second app session.")


def _runs_view(results: Path, key: str) -> None:
    files = live.runs(results)[:20]
    if not files:
        st.caption(
            "No evaluation run recorded yet. Runs started with "
            "`uv run --group eval python -m pytest tests/evals --evals` show their progress here while they run."
        )
        return
    states = {f.name: live.run_state(live.read_run(f), f.stat().st_mtime) for f in files}
    picked = st.selectbox("Run", [f.name for f in files], key=f"live_run_{key}",
                          format_func=lambda n: f"{n.removesuffix('.jsonl')} · {states[n]}")  # fmt: skip
    lines = live.read_run(results / live.PROGRESS_FOLDER / picked)
    s = progress_summary(lines)
    state = states[picked]
    if s["total"]:
        st.progress(s["done"] / s["total"], text=f"{state} · step {s['batch']}: {s['done']} of {s['total']} tasks")
    with st.container(horizontal=True):
        st.metric("Tasks done", s["tasks"], border=True)
        st.metric("API calls", s["calls"], border=True)
        st.metric("Cost so far", f"${s['cost']:.3f}", border=True)
        st.metric("Elapsed", f"{s['elapsed'] / 60:.1f} min", border=True)
        st.metric("Left (estimate)", f"{s['eta'] / 60:.1f} min" if s["eta"] is not None else "-", border=True)
    names = score_names(lines)
    if not names:
        st.caption("This step returns no scores yet (answers first, then the judges).")
        return
    metric = st.selectbox("Metric", names, key=f"live_run_metric_{key}")
    frame = running_frame(lines, metric)
    if not frame.empty:
        st.echarts_chart(running_spec(frame, metric), height=280, key=f"live_run_chart_{key}",
                         alt=f"The running mean of {metric} per condition as the run's tasks finish")  # fmt: skip
    st.dataframe(condition_means(lines, names), hide_index=True, key=f"live_run_means_{key}",
                 alt="The mean of every score per condition so far")  # fmt: skip


def _body(feed: live.LiveFeed, session_id: str, monitor_dir: Path, results: Path, key: str) -> None:
    view = st.segmented_control(
        "Live view", ["session", "sessions", "runs"], default="session", required=True, key=f"live_view_{key}",
        format_func={"session": ":material/bolt: This session", "sessions": ":material/timeline: Across sessions",
                     "runs": ":material/science: Evaluation runs"}.get,
        label_visibility="collapsed",
    )  # fmt: skip
    if view == "session":
        _session_view(feed, session_id, monitor_dir, key)
    elif view == "sessions":
        _sessions_view(monitor_dir, key)
    else:
        _runs_view(results, key)
    st.caption(f"Updated {pd.Timestamp.now():%H:%M:%S}")


def render_live_dashboard(
    params: dict[str, dict[str, Any]],
    session_id: str,
    key: str,
    feed: live.LiveFeed = live.FEED,
    monitor_dir: Path | None = None,
    results: Path | None = None,
) -> None:
    """The setup, then the live part, refreshed on a timer while live updates are on."""
    render_setup(params, key)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        on = st.toggle(
            "Live updates",
            value=True,
            key=f"live_on_{key}",
            help="Refresh this view on a timer. Answers show their own live trace while they are written.",
        )
        every = st.segmented_control("Every", list(INTERVALS), default="2 s", required=True,
                                     key=f"live_every_{key}", disabled=not on)  # fmt: skip
    run_every = INTERVALS[every] if on else None
    st.fragment(_body, run_every=run_every, key=f"live_body_{key}")(
        feed, session_id, monitor_dir or config.MONITOR_DIR, results or config.EVAL_RESULTS_DIR, key
    )
