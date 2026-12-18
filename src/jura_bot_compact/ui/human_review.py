"""Expert review of the chatbot (Developer → Evaluations → Expert: chatbot): an expert rates the chatbot's
answers to a fixed sample of test cases from the frozen E1 run in the baseline configuration (`system` prompt,
Claude Haiku 5.5, hybrid retrieval; `config.HUMAN_CONDITION`, `config.HUMAN_SAMPLE`) on Likert statements only,
all required: the judge's six criteria and legal correctness. Then the results: per statement, and against the
judge on the same answers. English only, like the developer panel.

Data: `evaluation/results/human/answer_quality.jsonl` (gitignored): scores only; *Freeze* writes the human
reference to `evaluation/baselines/human_answer_quality.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.core import config
from jura_bot_compact.evaluation import baseline, survey
from jura_bot_compact.evaluation.experiments import e1_cases

EXPERIMENT = "answer_quality"
STATEMENTS = {  # the English statements of ui/i18n.py, kept here so the panel needs no language switch
    "relevance": "The answer addresses the question.",
    "completeness": "It covers the points that matter.",
    "actionability": "It tells the person what to do next.",
    "clarity": "It is easy to follow.",
    "explanation": "It explains why.",
    "tone": "Its tone is appropriate.",
    "legal": "It is legally correct.",
}
SCALE = {5: "Strongly agree", 4: "Agree", 3: "Neutral", 2: "Disagree", 1: "Strongly disagree"}


def read_questions() -> dict[str, str]:
    """E1's questions by case id."""
    return {cid: case["question"] for (_, cid), case in e1_cases().items()}


@st.cache_data(max_entries=1)
def questions() -> dict[str, str]:
    return read_questions()


def likert(label: str, key: str, options: dict[int, str] = SCALE) -> None:
    st.segmented_control(label, list(options), key=key, format_func=options.get)


def _review_form(run: str, row: dict[str, Any], reviewer: str, position: int, key: str) -> None:
    form_key = f"hr_{key}_{position}"
    started = st.session_state.setdefault(f"{form_key}_started", time.time())
    st.markdown(f"**Question** ({row.get('id')})")
    st.text(questions().get(str(row.get("id")), "(question not found)"))
    st.markdown("**Answer**")
    with st.container(height=360, border=True):
        st.markdown((row.get("texts") or {}).get("answer", ""))
    with st.form(form_key):
        for item, statement in STATEMENTS.items():
            likert(statement, f"{form_key}_{item}")
        if st.form_submit_button("Save and next", type="primary", key=f"{form_key}_save"):
            state = st.session_state
            review: dict[str, Any] = {
                "reviewer": reviewer, "run": run, "experiment": EXPERIMENT, "key": survey.row_key(row),
                "condition": row.get("condition", "-"), "id": row.get("id"), "repeat": row.get("repeat", 0),
                "position": position, "seconds": round(time.time() - started),
            }  # fmt: skip
            review |= {survey.field(i): state.get(f"{form_key}_{i}") for i in STATEMENTS}
            if survey.missing_items(review):
                st.warning("Please rate every statement.")
                return
            survey.save_review(Path(st.session_state["hr_results"]), EXPERIMENT, review)
            st.rerun(scope="fragment")


def _results(reviews: list[dict[str, Any]], rows: list[dict[str, Any]], run: str, key: str) -> None:
    judged = {survey.row_key(r): r for r in rows}
    joined = survey.review_table(reviews, judged)
    st.markdown(f"**Results:** {len(reviews)} reviews by {len({r['reviewer'] for r in reviews})} reviewer(s)")
    summary = pd.DataFrame(survey.condition_summary(reviews, survey.EXPERT_ITEMS)).drop(columns="condition")
    st.dataframe(
        summary,
        hide_index=True,
        key=f"hr_summary_{key}",
        alt="Expert ratings per statement: n, median, top-2-box share and mean with its 95% interval",
        column_config={"mean": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                       "top2": st.column_config.NumberColumn("top-2-box", format="%.2f")},
    )  # fmt: skip
    st.markdown("**Expert vs judge** on the same answers (weighted kappa; bias = judge minus expert, in points)")
    st.dataframe(pd.DataFrame(survey.judge_agreement(joined)), hide_index=True, key=f"hr_judge_{key}",
                 alt="Agreement between the experts and the judge per criterion")  # fmt: skip
    if len({r.get("reviewer") for r in reviews}) > 1:
        st.markdown("**Between reviewers** (Krippendorff's alpha, ordinal)")
        st.dataframe(pd.DataFrame(survey.inter_rater(reviews, survey.EXPERT_ITEMS)), hide_index=True,
                     key=f"hr_alpha_{key}", alt="Agreement between reviewers per statement")  # fmt: skip
    if st.button("Freeze as the baseline's human reference", icon=":material/ac_unit:", key=f"hr_freeze_{key}",
                 help="Scores only, to evaluation/baselines/"):  # fmt: skip
        path = survey.freeze_reference(survey.human_reference(reviews, rows, EXPERIMENT, run))
        survey.publish_ratings(Path(st.session_state["hr_results"]), EXPERIMENT, run=run)
        st.success(f"Saved `{path.name}` and the ratings: commit them with the baseline.", icon=":material/task_alt:")


@st.fragment
def render_human_review(results: Path, key: str) -> None:
    """Rate the chatbot's answers of the frozen baseline one by one, then see the results."""
    st.session_state["hr_results"] = str(results)
    run, rows = frozen_rows(results)
    if not rows:
        st.info("No frozen E1 run with answers here: run it with `--freeze-baseline` first.", icon=":material/person:")
        return
    order = survey.baseline_sample(rows)
    st.caption(
        f"The chatbot's answers to {len(order)} test cases in the baseline configuration ({config.HUMAN_CONDITION} "
        f"prompt, Claude Haiku 5.5, hybrid retrieval; run `{run}`). Rate every statement from 1 strongly disagree to "
        "5 strongly agree; the judge's scores stay hidden."
    )
    reviewer = st.text_input("Reviewer (a pseudonym)", key=f"hr_reviewer_{key}", max_chars=40,
                             placeholder="e.g. expert-1").strip()  # fmt: skip
    reviews = survey.expert_reviews(results, run)
    if reviews and not survey.load_reviews(results, EXPERIMENT, run):
        st.caption("Showing the ratings frozen with the baseline (`evaluation/baselines/human/`).")
    if not reviewer:
        st.info("Enter a reviewer pseudonym to start or resume.", icon=":material/badge:")
    else:
        position, next_key = survey.next_in_sample(order, reviews, reviewer)
        st.progress(position / len(order) if order else 1.0, text=f"{reviewer}: {position} of {len(order)} rated")
        by_key = {survey.row_key(r): r for r in rows}
        if next_key and next_key in by_key:
            _review_form(run, by_key[next_key], reviewer, position, key)
        else:
            st.success("All answers rated. Thank you.", icon=":material/task_alt:")
    if reviews:
        _results(reviews, rows, run, key)


def frozen_rows(results: Path) -> tuple[str, list[dict[str, Any]]]:
    """(run file, rows with answers) of the frozen E1 run, local or committed; ('', []) without one."""
    path = baseline.run_path(results, EXPERIMENT)
    if path is None:
        return "", []
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    return path.name, rows if any((r.get("texts") or {}).get("answer") for r in rows) else []
