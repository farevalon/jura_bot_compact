"""Streamlit rendering helpers: chat messages, tool-call results (tables and charts) and sources."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

TOOL_LABELS = {
    "search_legal_documents": ":material/search: Searched the documents",
    "calculate_deadline": ":material/event: Calculated a deadline",
    "calculate_compensation_frame": ":material/euro: Calculated the compensation frame",
    "list_documents": ":material/folder_open: Listed the documents",
}


def render_step(step: dict[str, Any], key: str) -> None:
    """Show one tool call: its arguments and a table or chart of its result."""
    st.caption(f"Arguments: `{step.get('args', {})}`")
    if "error" in step:
        st.error(step["error"], icon=":material/error:")
        return
    tool = step["tool"]
    if tool == "search_legal_documents":
        st.markdown(f"**Query variants** ({step['strategy']} search over {step['candidates']} chunks):")
        st.markdown("\n".join(f"{i}. {v}" for i, v in enumerate(step["variants"])))
        st.markdown("**Fused ranking** (Reciprocal Rank Fusion; other columns are each retriever's rank):")
        st.dataframe(
            pd.DataFrame(step["hits"]), hide_index=True, key=f"hits_{key}", alt="Passages found, ranked by fused score"
        )
    elif tool == "calculate_deadline":
        cols = st.columns(3)
        cols[0].metric("Deadline", step["deadline"], help="Moved to Monday if it falls on a weekend")
        cols[1].metric("Weekday", step["weekday"])
        cols[2].metric("Calendar days", step["calendar_days"])
        if step["moved_from_weekend"]:
            st.caption(f"The nominal end {step['nominal_end']} is on a weekend, so the deadline moves (§ 193 BGB).")
    elif tool == "calculate_compensation_frame":
        cap = step["statutory_cap"]
        cols = st.columns(2)
        cols[0].metric("Monthly salary", f"{step['monthly_salary']:,.2f}")
        cols[1].metric("Statutory cap", f"{cap:,.2f}" if cap else "none")
        st.caption(f"{step['note']} ({step['legal_basis']})")
        data = pd.DataFrame({"frame": list(step["orientation"]), "amount": list(step["orientation"].values())})
        st.bar_chart(data, x="frame", y="amount", height=220, alt="Compensation for one, two and three salaries")
    elif tool == "list_documents":
        st.dataframe(
            pd.DataFrame(step["documents"]), hide_index=True, key=f"docs_{key}", alt="Documents in the knowledge base"
        )


def render_sources(sources: list[dict[str, Any]], key: str) -> None:
    with st.expander(f":material/menu_book: Sources ({len(sources)})", key=f"src_{key}"):
        for s in sources:
            st.markdown(f"**[{s['number']}] {s['source']}**, page {s['page']} · {s['doc_type']} · {s['language']}")
            st.text(s["text"])


def render_message(msg: dict[str, Any], trace: bool = False) -> None:
    """A chat message with its tool calls and sources; `trace` (developer mode) adds the answer's saved trace."""
    with st.chat_message(msg["role"]):
        if trace and msg.get("trace"):
            from jura_bot_compact.ui.live_dashboard import render_trace  # developer mode only

            with st.status(f"Trace: {len(msg['trace'])} events", type="compact", state="complete"):
                render_trace(st.empty(), msg["trace"])
        if steps := msg.get("steps"):
            label = f"Used {len(steps)} tool call{'s' if len(steps) != 1 else ''} in {msg.get('seconds', 0)} s"
            with st.status(label, type="compact", state="complete"):
                for i, step in enumerate(steps):
                    with st.status(TOOL_LABELS.get(step["tool"], step["tool"]), type="step", state="complete"):
                        render_step(step, f"{msg['id']}_{i}")
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"], msg["id"])


SIMILARITY = st.column_config.ProgressColumn(
    "Similarity", format="%.0f%%", min_value=0, max_value=100, help="How close the text is to your case"
)


def render_case_matches(cases: list[dict[str, Any]], key: str) -> int | None:
    """Similar cases as a table (case, question, assessment, date, similarity); returns the selected row."""
    frame = pd.DataFrame(cases, columns=["case", "question", "assessment", "date", "similarity"])
    frame["similarity"] = frame["similarity"] * 100
    frame["date"] = pd.to_datetime(frame["date"])
    event = st.dataframe(
        frame,
        hide_index=True,
        key=key,
        on_select="rerun",
        selection_mode="single-row",
        alt="Most similar cases with their question, assessment, date and similarity; select a row to read it",
        column_config={
            "case": st.column_config.TextColumn("Case", width="small"),
            "question": st.column_config.TextColumn("Question", width="large"),
            "assessment": st.column_config.TextColumn("Assessment", width="medium"),
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD", width="small"),
            "similarity": SIMILARITY,
        },
    )
    rows = event.selection.rows
    return rows[0] if rows else None


def render_law_matches(laws: list[dict[str, Any]], key: str) -> int | None:
    """Similar statute sections as a table (law, title, citation, similarity); returns the selected row."""
    frame = pd.DataFrame(laws, columns=["law", "title", "citation", "similarity"])
    frame["similarity"] = frame["similarity"] * 100
    event = st.dataframe(
        frame,
        hide_index=True,
        key=key,
        on_select="rerun",
        selection_mode="single-row",
        alt="Most similar law sections with a citation and similarity; select a row to read the section",
        column_config={
            "law": st.column_config.TextColumn("Law", width="small"),
            "title": st.column_config.TextColumn("Title", width="medium"),
            "citation": st.column_config.TextColumn("Citation", width="large"),
            "similarity": SIMILARITY,
        },
    )
    rows = event.selection.rows
    return rows[0] if rows else None
