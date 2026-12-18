"""Knowledge-base review (Developer → Evaluations → Knowledge base). The knowledge base is the AGG and 100
synthetic case notes; an expert reads the case notes one by one and rates how realistic each is (labelled
5-point Likert) and whether its legal assessment and result are correct, with problems, a correction and a
comment. Then the results: progress, realism, plausibility and the notes flagged. English only, like the
developer panel.

Data: `evaluation/results/human/knowledge_base.jsonl` (gitignored; the latest rating per reviewer and note
counts); *Freeze* writes the scores only to `evaluation/baselines/human_knowledge_base.json`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import config
from jura_bot_compact.evaluation import survey


@st.cache_data(max_entries=1)
def case_notes() -> dict[str, str]:
    """The case notes of the evaluation corpus by id (c001 ... c100), text without page markers."""
    return {
        path.stem: path.read_text(encoding="utf-8").replace("<!-- page -->", "").strip()
        for path in sorted(config.KNOWLEDGE_DIR.glob("c[0-9][0-9][0-9].txt"))
    }


def _title(text: str) -> str:
    lines = text.splitlines()
    return lines[1] if len(lines) > 1 else ""


def _form(note_id: str, text: str, reviewer: str, before: dict[str, Any], results: Path, key: str) -> None:
    form = f"kb_{key}_{note_id}"
    started = st.session_state.setdefault(f"{form}_started", time.time())
    with st.container(height=420, border=True):
        st.text(text)
    with st.form(form):
        st.segmented_control(survey.REALISM_QUESTION, [5, 4, 3, 2, 1, 0], format_func=survey.REALISM.get,
                             default=before.get("realism"), key=f"{form}_realism")  # fmt: skip
        st.segmented_control("Are the legal assessment and the result correct?", survey.KB_LEGAL,
                             default=before.get("legal"), key=f"{form}_legal",
                             format_func=lambda v: v.replace("_", " "))  # fmt: skip
        st.pills("Problems (optional)", survey.KB_PROBLEMS, selection_mode="multi", key=f"{form}_problems",
                 default=before.get("problems") or None, format_func=lambda v: v.replace("_", " "))  # fmt: skip
        st.text_area("Correction (optional): what should the note say instead?", key=f"{form}_correction",
                     value=before.get("correction", ""), max_chars=3000)  # fmt: skip
        st.text_area("Comment (optional)", key=f"{form}_comment", value=before.get("comment", ""), max_chars=1000)
        if st.form_submit_button("Save and next", type="primary", key=f"{form}_save"):
            state = st.session_state
            realism, legal = state.get(f"{form}_realism"), state.get(f"{form}_legal")
            if realism is None or legal is None:
                st.warning('Please rate the realism and the legal correctness ("Can\'t judge" / "cant tell" count).')
                return
            survey.save_review(results, survey.KB_REVIEW, {
                "reviewer": reviewer, "id": note_id, "realism": realism, "legal": legal,
                "problems": state.get(f"{form}_problems") or [],
                "correction": (state.get(f"{form}_correction") or "").strip(),
                "comment": (state.get(f"{form}_comment") or "").strip(),
                "seconds": round(time.time() - started),
            })  # fmt: skip
            state.pop(f"kb_note_{key}", None)  # go on with the next unrated note
            st.rerun(scope="fragment")


def _results(reviews: list[dict[str, Any]], notes: dict[str, str], results: Path, key: str) -> None:
    summary = survey.knowledge_summary(reviews, len(notes))
    with st.container(horizontal=True):
        st.metric("Notes rated", f"{summary['rated']} of {summary['notes']}", border=True)
        st.metric("Realism (mean, 1-5)", summary["realism_mean"] or "-", border=True)
        share = summary["realistic_share"]
        st.metric("Rated realistic (4-5)", f"{share:.0%}" if share is not None else "-", border=True)
        st.metric("With a correction", summary["corrected"], border=True)
    latest = survey.latest_reviews(reviews)
    table = pd.DataFrame([
        {"note": k, "title": _title(notes.get(k, "")), "realism": r.get("realism"), "legal": r.get("legal"),
         "problems": ", ".join(r.get("problems") or []), "correction": bool(r.get("correction")),
         "reviewer": r.get("reviewer")}
        for k, r in sorted(latest.items())
    ])  # fmt: skip
    st.dataframe(table, hide_index=True, key=f"kb_table_{key}",
                 alt="Each rated case note: realism, legal correctness, problems, correction",
                 column_config={"realism": st.column_config.NumberColumn(format="%d"),
                                "correction": st.column_config.CheckboxColumn()})  # fmt: skip
    with st.container(horizontal=True):
        st.download_button("Download the review (CSV, with corrections)", table.merge(
            pd.DataFrame([{"note": k, "correction text": r.get("correction", ""), "comment": r.get("comment", "")}
                          for k, r in latest.items()]), on="note").to_csv(index=False),
            file_name="knowledge_base_review.csv", mime="text/csv", icon=":material/download:",
            key=f"kb_download_{key}")  # fmt: skip
        if st.button("Freeze as part of the baseline", icon=":material/ac_unit:", key=f"kb_freeze_{key}",
                     help="Scores only, to evaluation/baselines/"):  # fmt: skip
            path = survey.freeze_knowledge_review(summary)
            st.success(f"Saved `{path.name}`: commit it with the baseline.", icon=":material/task_alt:")


@st.fragment
def render_knowledge_review(results: Path, key: str) -> None:
    """Review the case notes one by one, then see the results."""
    notes = case_notes()
    st.caption(
        f"The knowledge base is the AGG (`knowledge/agg.txt`, official text, not rated here) and {len(notes)} "
        "synthetic case notes (`knowledge/c001.txt` ... `c100.txt`, from jura_bot). Rate each case note: how "
        "realistic it is, and whether its legal assessment and result are right."
    )
    reviewer = st.text_input("Reviewer (a pseudonym)", key=f"kb_reviewer_{key}", max_chars=40,
                             placeholder="e.g. expert-1").strip()  # fmt: skip
    reviews = survey.load_reviews(results, survey.KB_REVIEW)
    if not reviewer:
        st.info("Enter a reviewer pseudonym to start or resume.", icon=":material/badge:")
    else:
        mine = survey.latest_reviews(reviews, reviewer)
        st.progress(len(mine) / len(notes) if notes else 1.0, text=f"{reviewer}: {len(mine)} of {len(notes)} rated")
        ids = list(notes)
        if f"kb_note_{key}" not in st.session_state:
            st.session_state[f"kb_note_{key}"] = next((i for i in ids if i not in mine), ids[0])
        note_id = st.selectbox(
            "Case note", ids, key=f"kb_note_{key}",
            format_func=lambda i: f"{'✓' if i in mine else '○'} {i}: {_title(notes[i])}",
        )  # fmt: skip
        if len(mine) == len(notes):
            st.success("All case notes rated. Thank you.", icon=":material/task_alt:")
        _form(note_id, notes[note_id], reviewer, mine.get(note_id, {}), results, key)
    if reviews:
        _results(reviews, notes, results, key)
