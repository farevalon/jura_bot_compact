"""Streamlit rendering helpers: chat messages, tool-call results (tables and charts) and sources."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

TOOL_LABELS = {
    "search_legal_documents": ":material/search: Searched the documents",
    "calculate_deadline": ":material/event: Calculated a deadline",
    "calculate_statutory_interest": ":material/euro: Calculated default interest",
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
        st.dataframe(pd.DataFrame(step["hits"]), hide_index=True, key=f"hits_{key}")
    elif tool == "calculate_deadline":
        cols = st.columns(3)
        cols[0].metric("Deadline", step["deadline"], help="Moved to Monday if it falls on a weekend")
        cols[1].metric("Weekday", step["weekday"])
        cols[2].metric("Calendar days", step["calendar_days"])
        if step["moved_from_weekend"]:
            st.caption(f"The nominal end {step['nominal_end']} is on a weekend, so the deadline moves (§ 193 BGB).")
    elif tool == "calculate_statutory_interest":
        cols = st.columns(3)
        cols[0].metric("Interest", f"{step['interest']:,.2f}")
        cols[1].metric("Rate p.a.", f"{step['annual_rate_percent']:.2f} %")
        cols[2].metric("Days", step["days"])
        data = pd.DataFrame({"part": ["Principal", "Interest"], "amount": [step["principal"], step["interest"]]})
        st.bar_chart(data, x="part", y="amount", height=220, alt="Principal compared with the interest owed")
    elif tool == "list_documents":
        st.dataframe(pd.DataFrame(step["documents"]), hide_index=True, key=f"docs_{key}")


def render_sources(sources: list[dict[str, Any]], key: str) -> None:
    with st.expander(f":material/menu_book: Sources ({len(sources)})", key=f"src_{key}"):
        for s in sources:
            st.markdown(f"**[{s['number']}] {s['source']}**, page {s['page']} · {s['doc_type']} · {s['language']}")
            st.text(s["text"])


def render_message(msg: dict[str, Any]) -> None:
    with st.chat_message(msg["role"]):
        if steps := msg.get("steps"):
            label = f"Used {len(steps)} tool call{'s' if len(steps) != 1 else ''} in {msg.get('seconds', 0)} s"
            with st.status(label, type="compact", state="complete"):
                for i, step in enumerate(steps):
                    with st.status(TOOL_LABELS.get(step["tool"], step["tool"]), type="step", state="complete"):
                        render_step(step, f"{msg['id']}_{i}")
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"], msg["id"])
