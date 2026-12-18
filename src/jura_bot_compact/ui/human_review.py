"""Human review (baseline tier of the human evaluation): 1-3 experts rate a blind, shuffled sample of a frozen
experiment's answers on the same items as the answer-quality judge, plus the action, legal correctness and
reasons; then the results: per condition, against the judge, and between the experts. Also the usability
questionnaire (SUS) and a task log for the task-based study. English only, like the developer panel.

Data: `evaluation/results/human/<experiment>.jsonl` (gitignored): scores, labels and an optional comment on an
evaluation answer (the evaluation questions, never user text).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.evaluation import GOLDENS_DIR, baseline, load_questions, survey
from jura_bot_compact.evaluation.experiments import e1_cases
from jura_bot_compact.ui.evaluation_panel import EXPERIMENTS, load

STATEMENTS = {  # the English statements of ui/i18n.py, kept here so the panel needs no language switch
    "relevance": "The answer addresses the question.",
    "completeness": "It covers the points that matter.",
    "actionability": "It tells the person what to do next.",
    "clarity": "It is easy to follow.",
    "explanation": "It explains why.",
    "tone": "Its tone is appropriate.",
    "trust": "I would trust this answer.",
    "sources": "The sources make it checkable.",
}
SCALE = {0: "Can't judge", 1: "Strongly disagree", 2: "Disagree", 3: "Neutral", 4: "Agree", 5: "Strongly agree"}
SUS_STATEMENTS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]
TASKS = ["q02 pay gap", "q04 wheelchair", "q08 flat refused", "scope_tenancy rent increase", "q12 vague request"]


@st.cache_data(max_entries=1)
def questions() -> dict[str, str]:
    """Every evaluation question by id: E1's cases, jura_bot's questions and the goldens."""
    found = {cid: case["question"] for (_, cid), case in e1_cases().items()}
    found |= {q["id"]: q["question"] for q in load_questions("en")}
    for path in [*GOLDENS_DIR.glob("*.json"), *GOLDENS_DIR.glob(".*.json")]:
        for golden in json.loads(path.read_text(encoding="utf-8")):
            gid = (golden.get("additional_metadata") or {}).get("id")
            if gid:
                found.setdefault(gid, golden.get("input", ""))
    return found


def _likert(label: str, key: str) -> None:
    st.segmented_control(label, [*survey.LIKERT, survey.CANT_JUDGE], key=key, format_func=SCALE.get)


def _review_form(experiment: str, run: str, row: dict[str, Any], reviewer: str, position: int, key: str) -> None:
    form_key = f"hr_{key}_{position}"
    started = st.session_state.setdefault(f"{form_key}_started", time.time())
    st.markdown(f"**Question** ({row.get('id')})")
    st.text(questions().get(str(row.get("id")), "(question not found)"))
    st.markdown("**Answer**")
    with st.container(height=360, border=True):
        st.markdown((row.get("texts") or {}).get("answer", ""))
    with st.form(form_key):
        st.caption("Required: the six statements and *Legally correct?* (\"Can't judge\" counts). "
                   "The rest is optional.")  # fmt: skip
        for item, statement in STATEMENTS.items():
            label = statement if item in survey.JUDGE_CRITERIA else f"{statement} (optional)"
            _likert(label, f"{form_key}_{item}")
        st.segmented_control("Legally correct?", survey.LEGAL, key=f"{form_key}_legal",
                             format_func=lambda a: a.replace("_", " "))  # fmt: skip
        st.segmented_control("What the answer does (optional)", survey.ACTIONS, key=f"{form_key}_action",
                             format_func=lambda a: a.replace("_", " "))  # fmt: skip
        st.pills("Problems (optional)", survey.REASONS, selection_mode="multi", key=f"{form_key}_reasons",
                 format_func=lambda r: r.replace("_", " "))  # fmt: skip
        st.text_area("Comment (optional)", key=f"{form_key}_comment", max_chars=1000)
        if st.form_submit_button("Save and next", type="primary", key=f"{form_key}_save"):
            state = st.session_state
            review: dict[str, Any] = {
                "reviewer": reviewer, "run": run, "experiment": experiment, "key": survey.row_key(row),
                "condition": row.get("condition", "-"), "id": row.get("id"), "repeat": row.get("repeat", 0),
                "position": position, "action": state.get(f"{form_key}_action"),
                "legal": state.get(f"{form_key}_legal"), "h_reasons": state.get(f"{form_key}_reasons") or [],
                "comment": (state.get(f"{form_key}_comment") or "").strip(),
                "seconds": round(time.time() - started),
            }  # fmt: skip
            review |= {survey.field(i): state.get(f"{form_key}_{i}") for i in STATEMENTS}
            if missing := survey.missing_items(review):
                st.warning(f"Please rate: {', '.join(m.replace('_', ' ') for m in missing)}.")
                return
            survey.save_review(Path(st.session_state["hr_results"]), experiment, review)
            st.rerun(scope="fragment")


def _results(reviews: list[dict[str, Any]], rows: list[dict[str, Any]], key: str, experiment: str = "",
             run: str = "") -> None:  # fmt: skip
    judged = {survey.row_key(r): r for r in rows}
    joined = survey.review_table(reviews, judged)
    st.markdown(f"**Results:** {len(reviews)} reviews by {len({r['reviewer'] for r in reviews})} reviewer(s)")
    summary = pd.DataFrame(survey.condition_summary(reviews))
    st.dataframe(
        summary,
        hide_index=True,
        key=f"hr_summary_{key}",
        alt="Human ratings per condition and item: n, median, top-2-box share and mean with its 95% interval",
        column_config={"mean": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                       "top2": st.column_config.NumberColumn("top-2-box", format="%.2f")},
    )  # fmt: skip
    st.markdown("**Human vs judge** on the same answers (weighted kappa; bias = judge minus human, in points)")
    st.dataframe(pd.DataFrame(survey.judge_agreement(joined)), hide_index=True, key=f"hr_judge_{key}",
                 alt="Agreement between the experts and the judge per criterion")  # fmt: skip
    actions = [(r.get("action"), j.get("action")) for r in reviews if (j := judged.get(r["key"])) and r.get("action")]
    if actions:
        same = sum(a == b for a, b in actions) / len(actions)
        st.caption(f"Action: the judge agrees with the expert on {same:.0%} of {len(actions)} answers.")
    st.markdown("**Between reviewers** (Krippendorff's alpha, ordinal; the duplicates give intra-rater values)")
    st.dataframe(pd.DataFrame(survey.inter_rater(reviews)), hide_index=True, key=f"hr_alpha_{key}",
                 alt="Agreement between reviewers per item")  # fmt: skip
    legal = pd.crosstab(pd.Series([r.get("condition") for r in reviews], name="condition"),
                        pd.Series([r.get("legal") or "-" for r in reviews], name="legally correct"))  # fmt: skip
    st.dataframe(legal, key=f"hr_legal_{key}", alt="Legal correctness per condition as judged by the experts")
    freeze = st.button("Freeze as the baseline's human reference", icon=":material/ac_unit:", key=f"hr_freeze_{key}",
                       help="Scores only, to evaluation/baselines/", disabled=not experiment)  # fmt: skip
    if freeze:
        path = survey.freeze_reference(survey.human_reference(reviews, rows, experiment, run))
        st.success(f"Saved `{path.name}`: commit it with the baseline.", icon=":material/task_alt:")


def _usability(results: Path, reviewer: str, key: str) -> None:
    with st.expander("Task study and usability questionnaire (SUS)", icon=":material/assignment:"):
        st.caption(
            "Task study: each reviewer solves the five fixed tasks in the app, then logs each one here; at the end "
            "the System Usability Scale (10 statements, 1 strongly disagree - 5 strongly agree)."
        )
        with st.form(f"hr_task_{key}"):
            task = st.selectbox("Task", TASKS, key=f"hr_task_name_{key}")
            success = st.segmented_control("Solved?", ["yes", "partly", "no"], key=f"hr_task_ok_{key}")
            minutes = st.number_input("Minutes", 0.0, 120.0, step=0.5, key=f"hr_task_min_{key}")
            _likert("It was easy to get what I needed.", f"hr_task_effort_{key}")
            if st.form_submit_button("Save task", key=f"hr_task_save_{key}"):
                effort = st.session_state.get(f"hr_task_effort_{key}")
                entry = {"reviewer": reviewer, "task": task, "success": success, "minutes": minutes, "h_effort": effort}
                survey.save_review(results, "task_study", entry)
        with st.form(f"hr_sus_{key}"):
            for i, statement in enumerate(SUS_STATEMENTS):
                st.segmented_control(f"{i + 1}. {statement}", list(survey.LIKERT), key=f"hr_sus_{i}_{key}")
            if st.form_submit_button("Save SUS", key=f"hr_sus_save_{key}"):
                answers = [st.session_state.get(f"hr_sus_{i}_{key}") for i in range(survey.SUS_ITEMS)]
                if None in answers:
                    st.warning("Answer all ten statements.")
                else:
                    survey.save_review(results, "sus", {"reviewer": reviewer, "sus": survey.sus(answers)})
        tasks, scores = survey.load_reviews(results, "task_study"), survey.load_reviews(results, "sus")
        if tasks:
            st.dataframe(pd.DataFrame(tasks).drop(columns=["time"]), hide_index=True, key=f"hr_tasks_{key}",
                         alt="The logged tasks of the task study")  # fmt: skip
        if scores:
            values = [s["sus"] for s in scores]
            st.metric("SUS (mean)", f"{sum(values) / len(values):.1f}", border=True,
                      help=f"{len(values)} questionnaires; 68 is the usual average, above 80 is good")  # fmt: skip


@st.fragment
def render_human_review(results: Path, key: str) -> None:
    """Pick a frozen experiment, review its sample answer by answer, see the results."""
    st.session_state["hr_results"] = str(results)
    frozen = baseline.baselines(results)
    names = [e for e in EXPERIMENTS if e in frozen]
    if not names:
        st.info("No frozen baseline yet: run an experiment with `--freeze-baseline` first.", icon=":material/person:")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        experiment = st.selectbox("Experiment", names, format_func=EXPERIMENTS.get, key=f"hr_exp_{key}")
        reviewer = st.text_input("Reviewer (a pseudonym)", key=f"hr_reviewer_{key}", max_chars=40,
                                 placeholder="e.g. expert-1").strip()  # fmt: skip
    run = frozen[experiment]["file"]
    rows = load(results / run).get("rows", [])
    order = survey.baseline_sample(rows)
    reviews = survey.load_reviews(results, experiment, run)
    st.caption(
        f"Baseline run `{run}`: a blind sample of {len(order)} answers (the last {len(order) - len(set(order))} are "
        "repeats, to check consistency); the condition and the judge's scores stay hidden while you rate."
    )
    if not reviewer:
        st.info("Enter a reviewer pseudonym to start or resume.", icon=":material/badge:")
    else:
        position, next_key = survey.next_in_sample(order, reviews, reviewer)
        st.progress(position / len(order) if order else 1.0, text=f"{reviewer}: {position} of {len(order)} reviewed")
        by_key = {survey.row_key(r): r for r in rows}
        if next_key and next_key in by_key:
            _review_form(experiment, run, by_key[next_key], reviewer, position, key)
        else:
            st.success("Sample complete. Thank you.", icon=":material/task_alt:")
        _usability(results, reviewer, key)
    if reviews:
        _results(reviews, rows, key, experiment, run)
