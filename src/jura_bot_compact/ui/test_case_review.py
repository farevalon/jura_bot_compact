"""Test-case review (Developer → Evaluations → Expert 1: test cases), the first step of the expert evaluation:
an expert checks the test cases the evaluation is built on, one at a time, by set: how realistic the question
is (labelled 5-point Likert), whether the expected answer is legally correct, problems, corrections per field
and a comment. Then the results per set and a CSV download with the corrections. English only.

Logic in `evaluation/dataset_review.py`; data in `evaluation/results/human/test_cases.jsonl` (gitignored);
*Freeze* writes the scores only to `evaluation/baselines/human_test_cases.json`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.evaluation import dataset_review, survey


@st.cache_data(max_entries=1)
def all_items() -> list[dict[str, Any]]:
    return dataset_review.items()


def _form(item: dict[str, Any], reviewer: str, before: dict[str, Any], results: Path, key: str) -> None:
    form = f"tc_{key}_{item['key'].replace(':', '_')}"
    started = st.session_state.setdefault(f"{form}_started", time.time())
    with st.container(border=True):
        st.markdown(f"**Question** ({item['id']}{', ' + item['kind'] if item['kind'] else ''})")
        st.text(item["question"] or "(no question text)")
        for name, value in item["expected"].items():
            st.markdown(f"**{name.capitalize()}**")
            st.markdown(value) if value.startswith("- ") else st.text(value)
    with st.form(form):
        st.segmented_control(dataset_review.REALISM_QUESTION, [5, 4, 3, 2, 1, 0], format_func=survey.REALISM.get,
                             default=before.get("realism"), key=f"{form}_realism")  # fmt: skip
        st.segmented_control(dataset_review.LEGAL_QUESTION, survey.KB_LEGAL, default=before.get("legal"),
                             key=f"{form}_legal", format_func=lambda v: v.replace("_", " "))  # fmt: skip
        st.pills("Problems (optional)", dataset_review.PROBLEMS, selection_mode="multi", key=f"{form}_problems",
                 default=before.get("problems") or None, format_func=lambda v: v.replace("_", " "))  # fmt: skip
        st.caption("Corrections (optional): write the corrected version only where something is wrong or missing.")
        fields = ["question", *item["expected"]]
        old = before.get("corrections") or {}
        for i, name in enumerate(fields):
            st.text_area(f"Correct {name}", value=old.get(name, ""), key=f"{form}_fix_{i}", max_chars=3000,
                         height="content")  # fmt: skip
        st.text_area("Comment (optional)", key=f"{form}_comment", value=before.get("comment", ""), max_chars=1000)
        if st.form_submit_button("Save and next", type="primary", key=f"{form}_save"):
            state = st.session_state
            review = {
                "reviewer": reviewer, "id": item["key"], "set": item["set"],
                "realism": state.get(f"{form}_realism"), "legal": state.get(f"{form}_legal"),
                "problems": state.get(f"{form}_problems") or [],
                "corrections": {name: text for i, name in enumerate(fields)
                                if (text := (state.get(f"{form}_fix_{i}") or "").strip())},
                "comment": (state.get(f"{form}_comment") or "").strip(),
                "seconds": round(time.time() - started),
            }  # fmt: skip
            if dataset_review.missing(review):
                st.warning('Please rate the realism and the legal correctness ("Can\'t judge" / "cant tell" count).')
                return
            survey.save_review(results, dataset_review.REVIEW, review)
            state.pop(f"tc_item_{key}", None)  # go on with the next unrated case
            st.rerun(scope="fragment")


def _results(reviews: list[dict[str, Any]], items: list[dict[str, Any]], key: str) -> None:
    result = dataset_review.summary(reviews, items)
    total = result["all"]
    with st.container(horizontal=True):
        st.metric("Cases rated", f"{total['rated']} of {total['items']}", border=True)
        st.metric("Realism (mean, 1-5)", total["realism_mean"] or "-", border=True)
        share = total["realistic_share"]
        st.metric("Rated realistic (4-5)", f"{share:.0%}" if share is not None else "-", border=True)
        st.metric("With a correction", total["corrected"], border=True)
    per_set = pd.DataFrame([{"set": dataset_review.SETS[name], **{k: v for k, v in values.items() if k != "problems"}}
                            for name, values in result["by_set"].items()])  # fmt: skip
    st.dataframe(per_set, hide_index=True, key=f"tc_sets_{key}", alt="Test-case review per set")
    latest = survey.latest_reviews(reviews)
    table = pd.DataFrame([
        {"case": k, "realism": r.get("realism"), "legal": r.get("legal"),
         "problems": ", ".join(r.get("problems") or []),
         "corrections": "; ".join(f"{f}: {t}" for f, t in (r.get("corrections") or {}).items()),
         "comment": r.get("comment", ""), "reviewer": r.get("reviewer")}
        for k, r in sorted(latest.items())
    ])  # fmt: skip
    st.dataframe(table, hide_index=True, key=f"tc_table_{key}", alt="Each reviewed test case with its ratings")
    with st.container(horizontal=True):
        st.download_button("Download the review (CSV, with corrections)", table.to_csv(index=False),
                           file_name="test_case_review.csv", mime="text/csv", icon=":material/download:",
                           key=f"tc_download_{key}")  # fmt: skip
        if st.button("Freeze as part of the baseline", icon=":material/ac_unit:", key=f"tc_freeze_{key}",
                     help="Scores only, to evaluation/baselines/"):  # fmt: skip
            path = dataset_review.freeze(result)
            st.success(f"Saved `{path.name}`: commit it with the baseline.", icon=":material/task_alt:")


@st.fragment
def render_test_case_review(results: Path, key: str) -> None:
    """Review the test cases set by set, one at a time, then see the results."""
    items = all_items()
    st.caption(
        "Step 1 of the expert evaluation: the test cases the evaluation is built on (drafts written for this "
        "project, plus jura_bot's reference questions). Check each one before rating the app's answers. "
        "Corrections are collected here and applied afterwards."
    )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        reviewer = st.text_input("Reviewer (a pseudonym)", key=f"tc_reviewer_{key}", max_chars=40,
                                 placeholder="e.g. expert-1").strip()  # fmt: skip
        chosen = st.selectbox("Set", list(dataset_review.SETS), format_func=dataset_review.SETS.get,
                              key=f"tc_set_{key}")  # fmt: skip
    st.caption(f"Source: `{dataset_review.SOURCES[chosen]}`")
    reviews = survey.load_reviews(results, dataset_review.REVIEW)
    if not reviewer:
        st.info("Enter a reviewer pseudonym to start or resume.", icon=":material/badge:")
    else:
        in_set = [item for item in items if item["set"] == chosen]
        mine = survey.latest_reviews(reviews, reviewer)
        done = sum(item["key"] in mine for item in in_set)
        st.progress(done / len(in_set) if in_set else 1.0, text=f"{reviewer}: {done} of {len(in_set)} in this set, "
                    f"{len(mine)} of {len(items)} in all")  # fmt: skip
        keys = [item["key"] for item in in_set]
        if f"tc_item_{key}" not in st.session_state or st.session_state[f"tc_item_{key}"] not in keys:
            st.session_state[f"tc_item_{key}"] = next((k for k in keys if k not in mine), keys[0])
        by_key = {item["key"]: item for item in in_set}
        chosen_key = st.selectbox(
            "Test case", keys, key=f"tc_item_{key}",
            format_func=lambda k: f"{'✓' if k in mine else '○'} {by_key[k]['id']}: {by_key[k]['question'][:90]}",
        )  # fmt: skip
        if done == len(in_set):
            st.success("All cases of this set rated. Thank you.", icon=":material/task_alt:")
        _form(by_key[chosen_key], reviewer, mine.get(chosen_key, {}), results, key)
    if reviews:
        _results(reviews, items, key)
