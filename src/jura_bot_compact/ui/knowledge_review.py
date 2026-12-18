"""Expert review of the knowledge base (Developer → Evaluations → Expert: knowledge base). The knowledge base is
the AGG and 100 synthetic case notes; an expert rates a fixed sample of the case notes (`config.KB_SAMPLE`) on
Likert statements only, all required: realistic, clear and complete facts, correct legal assessment and result.
Then the results per statement. English only, like the developer panel.

Data: `evaluation/results/human/knowledge_base.jsonl` (gitignored; scores only, the latest rating per reviewer
and note counts); *Freeze* writes them to `evaluation/baselines/human_knowledge_base.json`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import config
from jura_bot_compact.evaluation import survey
from jura_bot_compact.ui.human_review import likert


def read_case_notes() -> dict[str, str]:
    """The 100 synthetic case notes of the evaluation corpus by id (c001 ... c100), without page markers."""
    return {
        path.stem: path.read_text(encoding="utf-8").replace("<!-- page -->", "").strip()
        for path in sorted(config.KNOWLEDGE_DIR.glob("c[0-9][0-9][0-9].txt"))
    }


@st.cache_data(max_entries=1)
def case_notes() -> dict[str, str]:
    return read_case_notes()


def _form(note_id: str, text: str, reviewer: str, results: Path, key: str) -> None:
    form = f"kb_{key}_{note_id}"
    started = st.session_state.setdefault(f"{form}_started", time.time())
    with st.container(height=420, border=True):
        st.text(text)
    with st.form(form):
        for item, statement in survey.KB_ITEMS.items():
            likert(statement, f"{form}_{item}")
        if st.form_submit_button("Save and next", type="primary", key=f"{form}_save"):
            review = {"reviewer": reviewer, "id": note_id, "seconds": round(time.time() - started)}
            review |= {survey.field(i): st.session_state.get(f"{form}_{i}") for i in survey.KB_ITEMS}
            if survey.missing_items(review, list(survey.KB_ITEMS)):
                st.warning("Please rate every statement.")
                return
            survey.save_review(results, survey.KB_REVIEW, review)
            st.rerun(scope="fragment")


def _results(reviews: list[dict[str, Any]], sample: list[str], key: str) -> None:
    summary = survey.knowledge_summary(reviews, len(sample))
    st.markdown(f"**Results:** {summary['rated']} of {summary['notes']} case notes rated")
    table = pd.DataFrame([{"statement": survey.KB_ITEMS[i], **values} for i, values in summary["items"].items()])
    st.dataframe(table, hide_index=True, key=f"kb_summary_{key}",
                 alt="Expert ratings of the case notes per statement: n, median, top-2-box and mean",
                 column_config={"mean": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                        format="%.2f")})  # fmt: skip
    if st.button("Freeze as part of the baseline", icon=":material/ac_unit:", key=f"kb_freeze_{key}",
                 help="Scores only, to evaluation/baselines/"):  # fmt: skip
        path = survey.freeze_knowledge_review(summary)
        survey.publish_ratings(Path(st.session_state["kb_results"]), survey.KB_REVIEW)
        st.success(f"Saved `{path.name}` and the ratings: commit them with the baseline.", icon=":material/task_alt:")


@st.fragment
def render_knowledge_review(results: Path, key: str) -> None:
    """Rate the sampled case notes one by one, then see the results."""
    st.session_state["kb_results"] = str(results)
    notes = case_notes()
    sample = survey.kb_sample(list(notes))
    st.caption(
        f"The knowledge base is the AGG (official text) and {len(notes)} synthetic case notes. Rate {len(sample)} of "
        "the case notes (a fixed sample) on each statement, from 1 strongly disagree to 5 strongly agree."
    )
    reviewer = st.text_input("Reviewer (a pseudonym)", key=f"kb_reviewer_{key}", max_chars=40,
                             placeholder="e.g. expert-1").strip()  # fmt: skip
    reviews = [r for r in survey.expert_reviews(results, kind=survey.KB_REVIEW) if r.get("id") in sample]
    if reviews and not survey.load_reviews(results, survey.KB_REVIEW):
        st.caption("Showing the ratings frozen with the baseline (`evaluation/baselines/human/`).")
    if not reviewer:
        st.info("Enter a reviewer pseudonym to start or resume.", icon=":material/badge:")
    else:
        done = survey.latest_reviews(reviews, reviewer)
        st.progress(len(done) / len(sample) if sample else 1.0, text=f"{reviewer}: {len(done)} of {len(sample)} rated")
        open_notes = [n for n in sample if n not in done]
        if open_notes:
            st.markdown(f"**Case note {open_notes[0]}**")
            _form(open_notes[0], notes[open_notes[0]], reviewer, results, key)
        else:
            st.success("All case notes rated. Thank you.", icon=":material/task_alt:")
    if reviews:
        _results(reviews, sample, key)
