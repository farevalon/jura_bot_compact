"""Jura Bot Compact, the Streamlit entry point: `uv run streamlit run main.py`.

Top bar: language (English/German, for the interface and the answers), light or dark appearance, the GitHub
repository. Sidebar: "New session", "Library", a search over sessions and reports, the saved sessions (can be
collapsed), the colour theme, "About" and "Settings". Session view: a case description (typed or pasted, a file
attached with +; three random examples) -> similar cases and laws by similarity -> the LLM's assessment (rated
with stars, three suggested follow-up questions) -> follow-ups (with an attached document as context). Each part
has a copy button; the report button downloads everything as PDF, Markdown or Word. Library view: laws, cases,
reports, sessions. Settings view: model, retrieval (or no RAG) and system prompt, knowledge base, usage and
ratings, evaluation. Business logic lives in src/jura_bot_compact; this file only wires the UI.
"""

from __future__ import annotations

import functools
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.assessment import matching
from jura_bot_compact.assessment.cases import CaseNote, load_case_notes
from jura_bot_compact.assessment.sessions import (
    delete_session,
    has_assessment,
    load_sessions,
    new_session,
    save_session,
    search_sessions,
    title_for,
)
from jura_bot_compact.chat.agent import AgentResult, run_agent
from jura_bot_compact.chat.followups import suggest_followups
from jura_bot_compact.chat.safety import RateLimiter, validate_question, validate_upload, wrap_document
from jura_bot_compact.chat.tools import ToolContext
from jura_bot_compact.core import config, diagnostics, live
from jura_bot_compact.core.config import (
    CHAT_MODELS,
    DEFAULT_LAWS,
    DOC_TYPES,
    EMBEDDING_MODELS,
    STRATEGIES,
    SYSTEM_PROMPTS,
    VECTOR_STORES,
    Settings,
)
from jura_bot_compact.core.llm import get_chat_model, get_embeddings
from jura_bot_compact.core.logs import LOG_FILE, SESSION_ID, log_context, log_event, setup_logging
from jura_bot_compact.core.prompts import load_prompt, prompt_profile
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.data import federal_laws
from jura_bot_compact.evaluation import behaviour, human, judge, load_questions, production, survey
from jura_bot_compact.evaluation.harness import judge_settings
from jura_bot_compact.evaluation.retrieval import evaluate
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.embedding_cache import EmbeddingCache
from jura_bot_compact.retrieval.vector_store import ChromaStore
from jura_bot_compact.ui import examples, export, report
from jura_bot_compact.ui.clipboard import copy_button
from jura_bot_compact.ui.devtools import render_developer_panel
from jura_bot_compact.ui.i18n import ANSWER_LANGUAGES, DEFAULT_LANGUAGE, LANGUAGES, t
from jura_bot_compact.ui.live_dashboard import render_trace
from jura_bot_compact.ui.themes import DEFAULT_THEME, THEMES, appearance_css, theme_css
from jura_bot_compact.ui.views import render_case_matches, render_law_matches, render_message

st.set_page_config(page_title="Jura Bot Compact", page_icon=":material/gavel:")

setup_logging(config.LOG_DIR)  # JSON lines with ids, tool names, counts and timings, never question or document text
live.install()  # the live feed of the developer dashboard (in memory)
live.FEED.seed(config.LOG_DIR / LOG_FILE)  # once per process: earlier events of the open session
log = logging.getLogger("jura_bot_compact.app")

MODES = ("semantic", "keyword")
SORTS = {"similarity": "by_similarity", "date": "by_date"}
GITHUB_SVG = (  # the GitHub mark (no Material Symbol exists for it); `currentColor` follows the theme
    '<svg viewBox="0 0 16 16" width="22" height="22" aria-hidden="true" fill="currentColor"><path d="M8 0C3.58 0 0 '
    "3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23"
    "-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-"
    "1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-"
    ".27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-"
    "3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-"
    '8z"/></svg>'
)


# ---------- shared state (single user) ----------
@st.cache_resource
def app_state() -> tuple[UsageTracker, RateLimiter]:
    return UsageTracker(), RateLimiter(*config.RATE_LIMIT)


@st.cache_resource(show_spinner="Building the knowledge base: embedding the documents...", max_entries=1)
def load_knowledge_base(
    embedding_model: str, files: tuple, excluded: tuple[str, ...], vector_store: str, _tracker: UsageTracker
) -> kbm.KnowledgeBase:
    """Rebuilt when a shipped file, the law selection or the vector store changes; added cases and laws go in
    incrementally.

    Only one knowledge base is kept in memory (`max_entries=1`). The disk cache of vectors means only chunks it
    has not seen are embedded, so switching a law on costs that law only. With Chroma the vectors live in
    `data/chroma/` and are filled from the same cache, so switching the store embeds nothing new.
    """
    embeddings = get_embeddings(Settings(embedding_model=embedding_model), _tracker)
    cache = EmbeddingCache(config.EMBEDDING_CACHE_DIR, embedding_model)
    store = ChromaStore(config.CHROMA_DIR, embedding_model) if vector_store == "chroma" else None
    kb = kbm.build_knowledge_base(embeddings.embed_documents, cache=cache, skip=frozenset(excluded), store=store)
    log_event(
        log, "knowledge_base_built", files=len(files), excluded=len(excluded), chunks=len(kb.chunks),
        vector_store=kb.vector_store,
    )  # fmt: skip
    return kb


@st.cache_data(show_spinner=False)
def law_options(files: tuple) -> list[dict[str, Any]]:
    """The laws that can be switched on and off, re-read when a knowledge file changes (`files`)."""
    return kbm.law_files()


@st.cache_data(show_spinner=False)
def library_laws(files: tuple) -> list[dict[str, Any]]:
    """Every statute for the Library, the AGG first, re-read when a knowledge file changes (`files`)."""
    return kbm.law_files((kbm.KNOWLEDGE_DIR, kbm.LAWS_DIR, kbm.UPLOAD_DIR))


@st.cache_data(show_spinner=False)
def case_notes(files: tuple) -> dict[str, CaseNote]:
    """Case notes in their original text, re-read when a knowledge file is added or removed (`files`)."""
    return load_case_notes()


@st.cache_data(ttl=24 * 3600, show_spinner="Loading the list of German federal laws...")
def law_index() -> list[federal_laws.LawEntry]:
    return federal_laws.fetch_toc()


DEFAULTS: dict[str, Any] = {
    "model_label": next(iter(CHAT_MODELS)),
    "embedding_label": next(iter(EMBEDDING_MODELS)),
    "strategy": "hybrid",
    "vector_store_label": next(iter(VECTOR_STORES)),
    "translate": True,
    "top_k": 5,
    "eval_language": "en",
    "search_mode": "semantic",
    "sort_by": "similarity",
    "system_prompt": "system",
    "view": "session",
    "settings_section": "model",
    "rag_configs": list(STRATEGIES),
    "prompt_configs": list(SYSTEM_PROMPTS),
    "example_picks": {},  # session id -> the indexes of the three examples shown
    "dev_mode": False,  # Settings → Developer: the developer button in the top bar
    "prod_eval": True,  # Settings → Developer: evaluate every answer (evaluation/production.py)
    "prod_sample": config.MONITOR_SAMPLE_RATE,
    "prod_budget": config.MONITOR_DAILY_BUDGET,
}
SECTIONS = {"model": "Model and prompt", "knowledge": "Knowledge base", "usage": "Usage and ratings",
            "evaluation": "Evaluation", "developer": "Developer"}  # fmt: skip
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)
ss = st.session_state
if "sessions" not in ss:
    ss.sessions = load_sessions()  # id -> session, most recent first
if ss.get("session_id") not in ss.sessions:
    fresh = new_session()
    ss.sessions = {fresh["id"]: fresh, **ss.sessions}
    ss.session_id = fresh["id"]
SESSION_ID.set(ss.session_id)  # every log line of this run carries the open session's id

# ---------- top bar: language, appearance, GitHub (first, so every text below is in the chosen language) ----------
with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", key="jb_topbar"):
    lang = (
        st.segmented_control(
            "Language / Sprache",
            list(LANGUAGES),
            default=DEFAULT_LANGUAGE,
            format_func=lambda code: code.upper(),
            required=True,
            key="language",
            bind="query-params",  # kept in the URL, so a reload keeps the language
            label_visibility="collapsed",
            help="English / Deutsch",
        )
        or DEFAULT_LANGUAGE
    )
    T = functools.partial(t, language=lang)  # the interface text in the chosen language
    appearance = (
        st.segmented_control(
            T("appearance"),
            ["light", "dark"],
            default="light",
            format_func=lambda mode: f":material/{mode}_mode:",
            required=True,
            key="appearance",
            bind="query-params",
            label_visibility="collapsed",
            help=f"{T('appearance')}: {T('light')} / {T('dark')}",
        )
        or "light"
    )
    open_developer = ss.dev_mode and st.button(
        "", icon=":material/code:", key="developer_button", help="Developer: parameters, tool log, app log, evaluations"
    )
    st.html(
        f'<a href="{config.REPO_URL}" target="_blank" rel="noopener" title="{T("github")}" '
        f'aria-label="{T("github")}" style="color: inherit; display: inline-flex">{GITHUB_SVG}</a>',
        width="content",
    )
if css := appearance_css(appearance == "dark", (st.context.theme.type or "light") == "dark"):
    st.html(f"<style>{css}</style>")

settings = Settings(
    model=CHAT_MODELS[ss.model_label],
    embedding_model=EMBEDDING_MODELS[ss.embedding_label],
    strategy=ss.strategy or "hybrid",
    query_translation=ss.translate,
    top_k=ss.top_k,
    system_prompt=ss.system_prompt or "system",
    vector_store=VECTOR_STORES[ss.vector_store_label],
)
tracker, limiter = app_state()
prod = production.ProductionSettings(bool(ss.prod_eval), float(ss.prod_sample), float(ss.prod_budget))
if "excluded_laws" not in ss:  # the large laws are opt-in; laws added later are in until switched off
    ss.excluded_laws = [row["file"] for row in law_options(kbm.fingerprint()) if row["file"] not in DEFAULT_LAWS]

# Pseudonymization is not offered in this version: no pseudonymizer, so mask() and unmask() pass text through.
pseudonymizer: Pseudonymizer | None = None
kb, kb_error = None, None
if settings.api_key:
    try:
        kb = load_knowledge_base(
            settings.embedding_model,
            kbm.fingerprint(kbm.shipped_folders()),
            tuple(sorted(ss.excluded_laws)),
            settings.vector_store,
            tracker,
        )
    except Exception as exc:  # boundary: show the problem instead of crashing the app
        kb_error = T("kb_error", error=exc)
if kb is not None:  # a new configuration gets one smoke test against the baseline, in the background
    production.maybe_smoke_test(
        lambda: kb.subset(kbm.corpus_names()), settings, tracker, prod, model=settings.model,
        prompt=settings.prompt, strategy=settings.strategy, top_k=settings.top_k,
        translation=settings.query_translation, embedding=settings.embedding_model,
        corpus=kbm.fingerprint(kbm.shipped_folders()),
    )  # fmt: skip


def mask(text: str) -> str:
    return pseudonymizer.pseudonymize(text) if pseudonymizer else text


def unmask(text: str) -> str:
    return pseudonymizer.reidentify(text) if pseudonymizer else text


# ---------- sessions ----------
def current() -> dict[str, Any]:
    return ss.sessions[ss.session_id]


def persist(session: dict[str, Any]) -> None:
    """Save to disk and move the session to the top of the list."""
    save_session(session)
    ss.sessions = {session["id"]: session, **{k: v for k, v in ss.sessions.items() if k != session["id"]}}


def open_session(session_id: str) -> None:
    ss.session_id = session_id
    ss.view = "session"
    if ss.sessions[session_id]["mode"] in MODES:
        ss.search_mode = ss.sessions[session_id]["mode"]


def toggle_view(view: str) -> None:
    ss.view = "session" if ss.view == view else view


def toggle_settings() -> None:
    toggle_view("settings")


def rate(session: dict[str, Any], message_id: str) -> None:
    """Store the user's stars (1-5) on the answer and save the session."""
    value = ss.get(f"rate_{message_id}")
    for msg in session["messages"]:
        if msg.get("id") == message_id:
            msg["rating"] = value + 1 if value is not None else None
    persist(session)
    try:
        production.record_rating(session["id"], message_id, value + 1 if value is not None else None)
    except OSError as exc:  # boundary: a full or read-only disk must not break the rating
        log_event(log, "evaluation_failed", logging.WARNING, kind="rating", error=type(exc).__name__)


def message_of(session: dict[str, Any], message_id: str) -> dict[str, Any]:
    return next(m for m in session["messages"] if m.get("id") == message_id)


def save_answer_survey(session: dict[str, Any], message_id: str, item: str) -> None:
    """The rotating Likert item under an answer, or the reasons after a low rating (scores and labels only)."""
    msg = message_of(session, message_id)
    answers = msg.setdefault("survey", {})
    if item == "reasons":
        value = list(ss.get(f"sv_reasons_{message_id}") or [])
        record = {"h_reasons": value}
    else:
        value = ss.get(f"sv_{message_id}")
        record = {survey.field(item): value, "h_item": item}
    answers[item] = value
    persist(session)
    try:
        production.record_survey(session["id"], message_id, record)
    except OSError as exc:  # boundary: a full or read-only disk must not break the rating
        log_event(log, "evaluation_failed", logging.WARNING, kind="survey", error=type(exc).__name__)


def send_session_survey(session: dict[str, Any], sent: bool) -> None:
    """The session check: the Likert items (and UMUX-Lite) when sent, a skip otherwise."""
    sid = session["id"]
    items = [*survey.SESSION_ITEMS, *(survey.UMUX_ITEMS if survey.with_umux(sid) else [])]
    values: dict[str, Any] = {"skipped": True}
    if sent:
        values = {survey.field(i): ss.get(f"svs_{i}_{sid}") for i in items if ss.get(f"svs_{i}_{sid}") is not None}
    session["survey"] = "done" if sent else "skipped"
    persist(session)
    try:
        production.record_session_survey(sid, values)
    except OSError as exc:  # boundary: as above
        log_event(log, "evaluation_failed", logging.WARNING, kind="survey_session", error=type(exc).__name__)


def survey_under_answer(session: dict[str, Any], msg: dict[str, Any]) -> None:
    """After the stars: one rotating quality statement (labelled 5-point Likert) and, on 1-2 stars, reasons."""
    item = survey.rotating_item(msg["id"])
    answers = msg.get("survey", {})
    st.segmented_control(
        f"{T('sv_more')}: *{T(f'sv_{item}')}*", [*survey.LIKERT, survey.CANT_JUDGE], key=f"sv_{msg['id']}",
        default=answers.get(item), format_func=lambda v: T(f"sv_scale_{v}"),
        on_change=save_answer_survey, args=(session, msg["id"], item),
    )  # fmt: skip
    if (msg.get("rating") or 5) <= 2:
        st.pills(
            T("sv_reasons"), survey.REASONS, selection_mode="multi", key=f"sv_reasons_{msg['id']}",
            default=answers.get("reasons") or None, format_func=lambda r: T(f"sv_reason_{r}"),
            on_change=save_answer_survey, args=(session, msg["id"], "reasons"),
        )  # fmt: skip


def session_check(session: dict[str, Any]) -> None:
    """The short check at the end of a session's answers: four Likert statements, UMUX-Lite in some sessions."""
    if session.get("survey") == "done":
        st.caption(T("sv_thanks"))
        return
    if session.get("survey") == "skipped":
        return
    sid = session["id"]
    with st.expander(T("sv_session_title"), icon=":material/fact_check:"):
        with st.form(f"sv_session_{sid}", border=False):
            for item in survey.SESSION_ITEMS:
                st.segmented_control(T(f"sv_{item}"), [*survey.LIKERT, survey.CANT_JUDGE], key=f"svs_{item}_{sid}",
                                     format_func=lambda v: T(f"sv_scale_{v}"))  # fmt: skip
            if survey.with_umux(sid):
                st.caption(T("sv_umux_scale"))
                for item in survey.UMUX_ITEMS:
                    st.segmented_control(T(f"sv_{item}"), list(range(1, 8)), key=f"svs_{item}_{sid}")
            with st.container(horizontal=True):
                st.form_submit_button(T("sv_send"), on_click=send_session_survey, args=(session, True),
                                      key=f"sv_send_{sid}")  # fmt: skip
                st.form_submit_button(T("sv_skip"), on_click=send_session_survey, args=(session, False),
                                      key=f"sv_skip_{sid}")  # fmt: skip


def question_of(session: dict[str, Any], message_id: str) -> str:
    """The user turn an answer replies to (the case text for the first answer)."""
    question = session["query"]
    for msg in session["messages"]:
        if msg.get("id") == message_id:
            return question
        if msg["role"] == "user":
            question = msg["content"]
    return question


def send_feedback(session: dict[str, Any], message_id: str) -> None:
    """The feedback form under an answer: stars, two optional texts and the consent (evaluation/production.py)."""
    msg = next(m for m in session["messages"] if m.get("id") == message_id)
    try:
        outcome = production.after_feedback(
            settings, tracker, prod, session["id"], question_of(session, message_id), msg, msg.get("rating"),
            ss.get(f"fb_wrong_{message_id}", ""), ss.get(f"fb_correct_{message_id}", ""),
            bool(ss.get(f"fb_consent_{message_id}")),
        )  # fmt: skip
    except Exception as exc:  # boundary: feedback must never break the session
        log_event(log, "feedback_failed", logging.WARNING, error=type(exc).__name__)
        outcome = "recorded"
    msg["feedback"] = outcome
    persist(session)


def start_new_session() -> None:
    ss.view = "session"
    if current()["query"]:  # an empty session stays open
        fresh = new_session()
        ss.sessions = {fresh["id"]: fresh, **ss.sessions}
        ss.session_id = fresh["id"]
    ss.pop("case_input", None)


def remove_session(session_id: str) -> None:
    delete_session(session_id)
    ss.sessions.pop(session_id, None)
    if ss.get("session_id") == session_id:
        ss.pop("session_id", None)


def fill_example(key: str) -> None:
    """Put the picked example into the question box, where it can be edited before it is sent."""
    if (picked := ss.get(key)) is not None:
        ss.case_input = examples.POOL[picked].text[lang]


def record_report(session: dict[str, Any], fmt: str) -> None:
    session.setdefault("reports", []).append({"format": fmt, "created": datetime.now().isoformat(timespec="seconds")})
    persist(session)


def report_menu(session: dict[str, Any], key: str) -> None:
    """The report button: a menu of the three formats, each a download made when it is clicked."""
    with st.popover(T("report"), icon=":material/description:", help=T("report_help")):
        stamp = date.today().isoformat()
        for fmt, (label, mime) in report.FORMATS.items():
            st.download_button(
                label,
                data=functools.partial(report.render, session, lang, fmt),
                file_name=f"jura-bot-report-{stamp}.{fmt}",
                mime=mime,
                icon=":material/download:",
                width="stretch",
                key=f"report_{fmt}_{key}",
                on_click=record_report,
                args=(session, fmt),
            )


def chat_text(value: Any) -> tuple[str, list[Any]]:
    """The text and files of a chat input value (a plain string when nothing was attached)."""
    if value is None:
        return "", []
    if isinstance(value, str):
        return value, []
    return value.text or "", list(value.files or [])


def read_attachment(files: list[Any]) -> tuple[str, str | None, str | None]:
    """(text, file name, problem) of the first attached file; the size and type are checked first."""
    if not files:
        return "", None, None
    upload = files[0]
    if problem := validate_upload(upload.name, upload.size):
        return "", upload.name, problem
    try:
        return "\n".join(kbm.read_pages(upload.name, upload.getvalue())), upload.name, None
    except Exception as exc:  # boundary: an unreadable PDF becomes a message
        return "", upload.name, T("upload_failed", name=upload.name, error=exc)


# ---------- knowledge base updates ----------
def add_to_knowledge_base(paths: list[tuple[Path, str, str | None]]) -> int:
    """Embed only the new files and add them to the cached knowledge base (no full rebuild)."""
    assert kb is not None
    n = kbm.add_files(kb, paths, get_embeddings(settings, tracker).embed_documents, pseudonymizer)
    log_event(log, "knowledge_base_updated", files=len(paths), chunks=n)
    return n


def add_uploads(files: list[Any], doc_type: str) -> None:
    for f in files:
        if problem := validate_upload(f.name, f.size):
            st.error(problem)
            continue
        try:
            path = kbm.save_upload(f.name, f.getvalue(), doc_type)
            n = add_to_knowledge_base([(path, doc_type, None)])
            st.toast(T("added_file", name=f.name, n=n), icon=":material/check_circle:")
        except Exception as exc:  # boundary: one bad file must not stop the others
            st.error(T("file_failed", name=f.name, error=exc))


def in_knowledge_base(file_name: str) -> bool:
    return any((folder / file_name).exists() for folder in kbm.default_folders())


def add_cases_body() -> None:
    st.caption(T("add_cases_caption"))
    files = st.file_uploader(
        T("case_files"), type=list(config.UPLOAD_TYPES), accept_multiple_files=True, max_upload_size=5
    )
    if st.button(T("add_to_kb"), type="primary", icon=":material/upload:", disabled=not files):
        with st.spinner(T("embedding_cases")):
            add_uploads(files or [], "case")
        st.rerun()


def add_law_body() -> None:
    st.caption(T("add_law_caption"))
    query = st.text_input(T("law_name"), placeholder=T("law_placeholder"), max_chars=100)
    if not query.strip():
        return
    try:
        found = federal_laws.search_laws(query, law_index())
    except Exception as exc:  # boundary: the site may be unreachable
        st.error(T("law_index_failed", error=exc))
        return
    if not found:
        st.info(T("no_law"))
        return
    titles = {entry.slug: entry.title for entry in found}
    slug = st.radio(T("matching_laws"), list(titles), format_func=lambda s: f"{titles[s]} ({s})")
    if slug and f"{slug}.txt" in ss.excluded_laws:
        st.info(T("law_shipped"))
    elif slug and in_knowledge_base(f"{slug}.txt"):
        st.info(T("law_present"))
    elif slug and st.button(T("confirm_law", title=titles[slug]), type="primary", icon=":material/add_circle:"):
        try:
            with st.spinner(T("downloading_law")):
                law = federal_laws.download_law(slug)
                path = kbm.save_upload(law.file_name, federal_laws.to_text(law).encode("utf-8"), "statute")
                n = add_to_knowledge_base([(path, "statute", "de")])
        except Exception as exc:  # boundary: network errors and unusual files become a message
            st.error(T("law_failed", error=exc))
            return
        st.toast(
            T("law_added", abbreviation=law.abbreviation, sections=len(law.sections), n=n), icon=":material/check:"
        )
        st.rerun()


def about_body() -> None:
    st.markdown(T("about_body"))
    with st.container(horizontal=True):
        st.link_button("GitHub", config.REPO_URL, icon=":material/code:")
        st.link_button(T("docs"), config.DOCS_URL, icon=":material/menu_book:")


# ---------- matching and assessment ----------
def find_matches(session: dict[str, Any]) -> None:
    """Similarity of the case description to every case note and statute section (cases and laws lists)."""
    assert kb is not None
    translator = get_chat_model(settings, tracker, "Query translation") if settings.query_translation else None
    scores = matching.score_chunks(
        kb, mask(session["query"]), get_embeddings(settings, tracker), session["mode"], translator
    )
    notes = case_notes(kbm.fingerprint())
    session["variants"] = [unmask(v) for v in scores.variants]
    session["cases"] = matching.match_cases(kb, scores, notes, config.MATCHES_SHOWN, unmask)
    session["laws"] = [
        {**law, "citation": unmask(law["citation"])} for law in matching.match_laws(kb, scores, config.MATCHES_SHOWN)
    ]
    log_event(log, "matched", mode=session["mode"], cases=len(session["cases"]), laws=len(session["laws"]))


def run_question(
    question: str,
    history: list[dict[str, Any]],
    on_event: Any = lambda _m: None,
    feature: str = "Chat",
    context: list[int] | None = None,
    run_settings: Settings | None = None,
    base: kbm.KnowledgeBase | None = None,
    language: str | None = None,
) -> AgentResult:
    """Pseudonymize (if enabled), run the agent, and re-identify the answer and sources for display.

    The evaluations pass other settings (strategy, system prompt) and jura_bot's corpus as `base`, and no
    `language`, so their answers follow the question's language as in every earlier run.
    """
    assert kb is not None
    s = run_settings or settings
    ctx = ToolContext(
        kb=base or kb,
        embeddings=get_embeddings(s, tracker),
        settings=s,
        translator=get_chat_model(s, tracker, "Query translation") if s.query_translation and s.rag else None,
    )
    masked_history = [{"role": m["role"], "content": mask(m["content"])} for m in history]
    llm = get_chat_model(s, tracker, feature)
    result = run_agent(
        mask(question), masked_history, llm, ctx, on_event, context, prompt=s.prompt, rag=s.rag, language=language
    )
    result.answer = unmask(result.answer)
    result.sources = [{**s, "text": unmask(s["text"])} for s in result.sources]
    return result


@contextmanager
def live_trace() -> Iterator[list[dict[str, Any]]]:
    """Developer mode: a live trace of the answer being written (its model and tool calls), updated per event;
    yields the events, which are kept with the answer."""
    events: list[dict[str, Any]] = []
    if not ss.dev_mode:
        yield events
        return
    placeholder = st.empty()

    def show(event: dict[str, Any]) -> None:
        events.append(event)
        render_trace(placeholder, events)

    with live.FEED.watch(show):
        yield events


def answer(question: str, history: list[dict[str, Any]], feature: str, context: list[int] | None = None) -> dict:
    """Run the agent with live progress, suggest follow-up questions, and return the assistant message."""
    answer_id = uuid.uuid4().hex
    cost_before = tracker.total_cost
    with (
        log_context(answer_id=answer_id),
        st.status(f":shimmer[{T('working')}]", type="compact") as status,
        live_trace() as trace,
    ):
        result = run_question(question, history, status.write, feature, context, language=ANSWER_LANGUAGES[lang])
        followups: list[str] = []
        try:  # a side task: without suggestions the answer still stands
            status.write(T("suggestions"))
            llm = get_chat_model(settings, tracker, "Follow-up suggestions")
            followups = suggest_followups(llm, current()["query"], result.answer, ANSWER_LANGUAGES[lang])
        except Exception as exc:  # boundary: a failed suggestion call must not lose the answer
            log_event(log, "followups_failed", logging.WARNING, error=type(exc).__name__)
        status.update(label=T("done", seconds=result.seconds), state="complete")
        log_event(
            log, "answered", feature=feature, model=settings.model, strategy=settings.strategy,
            tools=len(result.steps), sources=len(result.sources), followups=len(followups), seconds=result.seconds,
        )  # fmt: skip
    message = {
        "id": answer_id,
        "role": "assistant",
        "content": result.answer,
        "steps": result.steps,
        "sources": result.sources,
        "seconds": result.seconds,
        "followups": followups,
        "trace": trace[-live.TRACE_KEPT :],  # developer mode only: the answer's model and tool calls
        "feature": feature,  # the configuration, so the user's rating can be compared across settings
        "model": settings.model,
        "strategy": settings.strategy,
        "prompt": settings.prompt,
        "language": lang,
    }
    try:  # production evaluation: free checks now, judged checks in the background
        production.after_answer(settings, tracker, prod, current()["id"], answer_id, question, message,
                                tracker.total_cost - cost_before)  # fmt: skip
    except Exception as exc:  # boundary: an evaluation problem must not lose the answer
        log_event(log, "evaluation_failed", logging.WARNING, kind="free", error=type(exc).__name__)
    return message


def safe_answer(session: dict[str, Any], question: str, feature: str, context: list[int] | None = None) -> None:
    """Answer into the session; API, network or provider errors become a message."""
    history = session["messages"][:-1] if feature == "Follow-up" else []
    with st.chat_message("assistant"):
        try:
            session["messages"].append(answer(question, history, feature, context))
        except Exception as exc:  # boundary: show the error instead of crashing
            log_event(log, "answer_failed", logging.WARNING, feature=feature, error=type(exc).__name__)
            session["messages"].append(
                {"id": uuid.uuid4().hex, "role": "assistant", "content": T("answer_failed", error=exc)}
            )
    persist(session)


def document_page(source: str, page: int) -> str:
    """The original text of one page of a knowledge document."""
    for folder in kbm.default_folders():
        if (path := folder / source).exists():
            pages = kbm.read_pages(path.name, path.read_bytes())
            return pages[page - 1].strip() if 0 < page <= len(pages) else ""
    return ""


def document_text(file_name: str) -> str:
    """The whole original text of a knowledge document."""
    for folder in (kbm.KNOWLEDGE_DIR, *kbm.default_folders()):
        if (path := folder / file_name).exists():
            return "\n\n".join(p.strip() for p in kbm.read_pages(path.name, path.read_bytes()))
    return ""


def render_case_note(note: CaseNote) -> None:
    with st.container(border=True):
        st.markdown(f"**{note.number}**: {note.title}")
        st.caption(f"{note.date or T('no_date')} · {T('added_by_you') if note.added else T('jura_bot_note')}")
        for label, part in ((T("facts"), note.facts), (T("legal_assessment"), note.assessment)):
            if part:
                with st.expander(label):
                    st.markdown(part)
        if note.result:
            st.markdown(f"**{T('result')}.** {note.result}")


def followups_text(session: dict[str, Any]) -> str:
    """The assessment and the follow-ups as Markdown, for the copy button."""
    parts = []
    for i, msg in enumerate(session["messages"][1:]):
        parts.append(f"### {msg['content']}" if msg["role"] == "user" and i else msg["content"])
    return "\n\n".join(p for p in parts if p)


# ---------- sidebar ----------
with st.sidebar:
    st.button(
        T("new_session"), icon=":material/edit_square:", width="stretch", on_click=start_new_session,
        key="jb_primary_new",
    )  # fmt: skip
    st.button(
        T("close_library") if ss.view == "library" else T("library"),
        icon=":material/close:" if ss.view == "library" else ":material/local_library:",
        type="tertiary",
        width="stretch",
        on_click=toggle_view,
        args=("library",),
        key="library_button",
    )
    search = st.text_input(
        T("search"),
        key="session_search",
        icon=":material/search:",
        placeholder=T("search_placeholder"),
        max_chars=100,
        label_visibility="collapsed",
    )
    saved = {sid: s for sid, s in ss.sessions.items() if s["query"]}
    shown = search_sessions(saved, search)
    with st.expander(T("sessions"), expanded=True, icon=":material/history:", key="sessions_list"):
        with st.container(gap=None):
            for sid, s in shown.items():
                st.button(
                    f"**{s['title']}**" if sid == ss.session_id else s["title"],
                    type="tertiary",
                    wrap=False,
                    icon=":material/description:" if has_assessment(s) else ":material/chat_bubble:",
                    key=f"open_{sid}",
                    help=f"{s['created'][:16].replace('T', ' ')} · "
                    + (f"{T(s['mode'])} · {T('search_mode')}" if s["mode"] in MODES else "No RAG")
                    + (f" · {T('has_report')}" if has_assessment(s) else ""),
                    on_click=open_session,
                    args=(sid,),
                )
            if search and not shown:
                st.caption(T("no_match", query=search))
        st.caption(T("sessions_saved"))
    theme = st.selectbox(
        T("colour_theme"),
        list(THEMES),
        format_func=lambda name: THEMES[name].label,
        key="colour_theme",
        bind="query-params",  # kept in the URL, so a reload keeps the theme
    )
    if st.button(T("about"), icon=":material/info:", width="stretch", key="about_button"):
        st.dialog(T("about_title"), width="medium")(about_body)()
    st.button(
        T("close_settings") if ss.view == "settings" else T("settings"),
        icon=":material/close:" if ss.view == "settings" else ":material/settings:",
        width="stretch",
        key="settings_button",
        on_click=toggle_settings,
    )
st.html(f"<style>{theme_css(theme or DEFAULT_THEME)}</style>")

# ---------- Library ----------
if ss.view == "library":
    st.title(f":material/local_library: {T('library')}", anchor=False)
    laws_tab, cases_tab, reports_tab, sessions_tab = st.tabs(
        [
            f":material/gavel: {T('tab_laws')}",
            f":material/folder_open: {T('tab_cases')}",
            f":material/description: {T('tab_reports')}",
            f":material/history: {T('tab_sessions')}",
        ],
        key="library_tabs",
    )
    with laws_tab:
        st.caption(T("laws_intro"))
        rows = library_laws(kbm.fingerprint())
        frame = pd.DataFrame(rows, columns=["abbreviation", "title", "sections", "file", "added"])
        frame["in_use"] = [row["file"] not in ss.excluded_laws for row in rows]
        event = st.dataframe(
            frame[["abbreviation", "title", "sections", "in_use", "added"]],
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="library_laws",
            alt="The laws in the knowledge base with their sections and whether they are in use",
            column_config={
                "abbreviation": st.column_config.TextColumn(T("col_law"), width="small"),
                "title": st.column_config.TextColumn(T("col_title"), width="large"),
                "sections": st.column_config.NumberColumn(T("col_sections"), width="small"),
                "in_use": st.column_config.CheckboxColumn(T("col_status"), width="small"),
                "added": st.column_config.CheckboxColumn(T("col_added"), width="small"),
            },
        )
        if event.selection.rows:
            row = rows[event.selection.rows[0]]
            with st.container(height=420, border=True):
                st.markdown(document_text(row["file"]))
    with cases_tab:
        notes = case_notes(kbm.fingerprint())
        st.caption(T("cases_intro", n=len(notes)))
        sources = list(notes)
        frame = pd.DataFrame(
            [{"case": n.number, "title": n.title, "date": n.date, "added": n.added} for n in notes.values()],
            columns=["case", "title", "date", "added"],
        )
        event = st.dataframe(
            frame,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="library_cases",
            alt="All case notes with their title and date; select a row to read it",
            column_config={
                "case": st.column_config.TextColumn(T("col_case"), width="small"),
                "title": st.column_config.TextColumn(T("col_title"), width="large"),
                "date": st.column_config.DateColumn(T("col_date"), format="YYYY-MM-DD", width="small"),
                "added": st.column_config.CheckboxColumn(T("col_added"), width="small"),
            },
        )
        if event.selection.rows:
            render_case_note(notes[sources[event.selection.rows[0]]])
    with reports_tab:
        st.caption(T("reports_intro"))
        assessed = {sid: s for sid, s in shown.items() if has_assessment(s)}
        if not assessed:
            st.info(T("no_reports"), icon=":material/description:")
        for sid, s in assessed.items():
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                with st.container(gap="xsmall"):
                    st.markdown(f"**{s['title']}**")
                    formats = sorted({r["format"] for r in s.get("reports", [])})
                    st.caption(
                        s["created"][:16].replace("T", " ")
                        + (f" · {T('generated', formats=', '.join(f.upper() for f in formats))}" if formats else "")
                    )
                report_menu(s, f"lib_{sid}")
    with sessions_tab:
        st.caption(T("sessions_intro", n=len(saved)) if saved else T("no_sessions"))
        for sid, s in shown.items():
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                with st.container(gap="xsmall"):
                    st.markdown(f"**{s['title']}**")
                    answers = sum(1 for m in s["messages"] if m["role"] == "assistant")
                    st.caption(f"{s['created'][:16].replace('T', ' ')} · {T('answers', n=answers)}")
                st.button(
                    T("open"), icon=":material/open_in_new:", key=f"lib_open_{sid}", on_click=open_session, args=(sid,)
                )
                st.button(
                    "", icon=":material/delete:", key=f"lib_delete_{sid}", help=T("delete"),
                    on_click=remove_session, args=(sid,),
                )  # fmt: skip

# ---------- Session ----------
if ss.view == "session":
    with st.container(key="jb_banner"):
        st.title(":material/gavel: Jura Bot Compact", anchor=False)
        st.caption(T("subtitle"))
    with st.expander(f":material/help: {T('how_to')}"):
        st.markdown(T("help"))
    if not settings.api_key:
        st.error(T("no_key"))
    if kb_error:
        st.error(kb_error)

    session = current()
    if settings.rag:
        search_mode = st.segmented_control(
            T("search_mode"),
            list(MODES),
            key="search_mode",
            persist_state="session",
            format_func=T,
            help=T("search_help"),
        )
    else:
        search_mode = "none"
        st.info(T("no_rag"), icon=":material/search_off:")

    bottom = st.bottom.container()  # the question box, the follow-up suggestions above it, the model below it

    if not session["query"]:
        picks = ss.example_picks.setdefault(session["id"], examples.pick())
        st.pills(
            T("examples"),
            picks,
            format_func=lambda i: f"{examples.POOL[i].icon} {examples.POOL[i].label[lang]}",
            key=f"example_{session['id']}_{lang}",
            on_change=fill_example,
            args=(f"example_{session['id']}_{lang}",),
        )
        with bottom:
            submitted = st.chat_input(
                T("case_placeholder"),
                key="case_input",
                max_chars=config.MAX_CASE_CHARS,
                accept_file=True,
                file_type=list(config.UPLOAD_TYPES),
                max_upload_size=5,
                disabled=kb is None,
            )
            st.selectbox(
                T("model"), list(CHAT_MODELS), key="model_label", persist_state="session",
                label_visibility="collapsed",
            )  # fmt: skip
        text, files = chat_text(submitted)
        attached, file_name, problem = read_attachment(files)
        if problem:
            st.error(problem)
        elif submitted is not None and kb is not None:
            joined = "\n\n".join(p.strip() for p in (text, attached) if p.strip())  # the file's text is added
            case_text, error = validate_question(joined, config.MAX_CASE_CHARS)
            if error:
                st.warning(error, icon=":material/block:")
            elif not limiter.allow():
                st.warning(T("rate_limited"), icon=":material/timer:")
            else:
                session.update(
                    query=case_text,
                    title=title_for(case_text),
                    file_name=file_name,
                    mode=search_mode or "semantic",
                    messages=[{"id": uuid.uuid4().hex, "role": "user", "content": case_text}],
                )
                try:
                    if settings.rag:
                        with st.spinner(T("matching")):
                            find_matches(session)
                    persist(session)
                    st.rerun()
                except Exception as exc:  # boundary: API or network errors become a message
                    log_event(log, "matching_failed", logging.WARNING, error=type(exc).__name__)
                    session.update(query="", messages=[])
                    st.error(T("search_failed", error=exc))
    else:
        with st.chat_message("user"):
            text = session["query"]
            st.markdown(text if len(text) <= 600 else text[:600] + " …")
            if len(text) > 600:
                with st.expander(T("full_text")):
                    st.text(text)
            if session["file_name"]:
                st.caption(f":material/attach_file: {T('from_file', name=session['file_name'])}")

        if settings.rag and search_mode and search_mode != session["mode"] and kb is not None:
            session["mode"] = search_mode
            with st.spinner(T("searching_again")):
                find_matches(session)
            persist(session)

        if settings.rag:
            with st.container(border=True, key="jbcard_cases"):
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    st.subheader(T("similar_cases"), anchor=False)
                    st.space("stretch")
                    sort_by = st.segmented_control(
                        T("sort_by"),
                        list(SORTS),
                        key="sort_by",
                        persist_state="session",
                        format_func=lambda key: T(SORTS[key]),
                    )
                    copy_button(
                        report.cases_text(session["cases"], lang),
                        label=T("copy"), done=T("copied"), help=T("copy_cases"), key=f"copy_cases_{session['id']}",
                    )  # fmt: skip
                    if st.button(T("add_cases"), icon=":material/note_add:", disabled=kb is None):
                        st.dialog(T("add_cases_title"))(add_cases_body)()
                cases = matching.sort_cases(session["cases"], sort_by or "similarity")
                if cases:
                    picked = render_case_matches(cases, key=f"cases_{session['id']}_{sort_by}")
                    if picked is not None:
                        note = case_notes(kbm.fingerprint()).get(cases[picked]["source"])
                        if note:
                            render_case_note(note)
                else:
                    st.caption(T("no_cases"))

            with st.container(border=True, key="jbcard_laws"):
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    st.subheader(T("relevant_laws"), anchor=False)
                    st.space("stretch")
                    copy_button(
                        report.laws_text(session["laws"], lang),
                        label=T("copy"), done=T("copied"), help=T("copy_laws"), key=f"copy_laws_{session['id']}",
                    )  # fmt: skip
                    if st.button(T("add_law"), icon=":material/library_add:", disabled=kb is None):
                        st.dialog(T("add_law_title"))(add_law_body)()
                if session["laws"]:
                    picked = render_law_matches(session["laws"], key=f"laws_{session['id']}")
                    if picked is not None:
                        law = session["laws"][picked]
                        with st.container(border=True):
                            st.markdown(document_page(law["source"], law["page"]) or law["citation"])
                if session["mode"] == "keyword":
                    st.caption(T("keyword_relative"))
                if len(session["variants"]) > 1:
                    with st.expander(T("variants", n=len(session["variants"]))):
                        st.markdown("\n".join(f"{i}. {v}" for i, v in enumerate(session["variants"])))

        with st.container(border=True, key="jbcard_assessment"):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.subheader(T("assessment"), anchor=False)
                st.space("stretch")
                if len(session["messages"]) > 1:
                    copy_button(
                        followups_text(session),
                        label=T("copy"), done=T("copied"), help=T("copy_assessment"),
                        key=f"copy_assessment_{session['id']}",
                    )  # fmt: skip
            for msg in session["messages"][1:]:
                render_message(msg, trace=ss.dev_mode)
                if msg["role"] == "assistant" and msg.get("model"):  # not for error messages
                    st.feedback(
                        "stars",
                        key=f"rate_{msg['id']}",
                        default=msg["rating"] - 1 if msg.get("rating") else None,
                        on_change=rate,
                        args=(session, msg["id"]),
                    )
                    if msg.get("rating"):  # one click first; then one optional statement
                        survey_under_answer(session, msg)
                    if done := msg.get("feedback"):
                        st.caption(T(f"feedback_{done}"))
                    else:
                        with st.expander(T("feedback"), icon=":material/rate_review:"):
                            with st.form(f"fb_form_{msg['id']}", border=False):
                                st.text_area(T("feedback_wrong"), key=f"fb_wrong_{msg['id']}", max_chars=2000)
                                st.text_area(T("feedback_correct"), key=f"fb_correct_{msg['id']}", max_chars=2000)
                                st.checkbox(T("feedback_consent"), key=f"fb_consent_{msg['id']}",
                                            help=T("feedback_consent_help"))  # fmt: skip
                                st.form_submit_button(T("feedback_send"), on_click=send_feedback,
                                                      args=(session, msg["id"]))  # fmt: skip
            if any(m["role"] == "assistant" and m.get("model") for m in session["messages"]):
                session_check(session)
            if len(session["messages"]) == 1:
                if st.button(
                    T("assess"),
                    type="primary",
                    icon=":material/balance:",
                    disabled=kb is None,
                    key="jb_primary_assess",
                ):
                    if not limiter.allow():
                        st.warning(T("rate_limited"), icon=":material/timer:")
                    elif kb is not None:
                        context = (
                            matching.context_chunks(kb, session["cases"], session["laws"], config.MAX_CONTEXT_PASSAGES)
                            if settings.rag
                            else None
                        )
                        safe_answer(session, session["query"], "Assessment", context)
                        st.rerun()
            else:
                last = session["messages"][-1]
                with bottom:
                    suggestion_slot = st.empty()
                    submitted = st.chat_input(
                        T("follow_up"),
                        max_chars=config.MAX_QUESTION_CHARS,
                        accept_file=True,
                        file_type=list(config.UPLOAD_TYPES),
                        max_upload_size=5,
                        disabled=kb is None,
                        key="follow_up",
                    )
                    st.selectbox(
                        T("model"), list(CHAT_MODELS), key="model_label", persist_state="session",
                        label_visibility="collapsed",
                    )  # fmt: skip
                question_text, files = chat_text(submitted)
                suggested = last.get("followups") or []
                if submitted is None and suggested:
                    key = f"suggest_{last['id']}"
                    if (picked := ss.get(key)) is not None:
                        question_text, files, submitted = suggested[picked], [], suggested[picked]
                    else:
                        with suggestion_slot.container():
                            st.pills(
                                T("suggestions"),
                                range(len(suggested)),
                                format_func=lambda i: suggested[i],
                                key=key,
                                label_visibility="collapsed",
                            )
                if submitted is not None and kb is not None:
                    question, error = validate_question(question_text)
                    attached, file_name, problem = read_attachment(files)
                    if not problem and attached:  # a long document is cut to the length of a case description
                        attached, problem = validate_question(attached[: config.MAX_CASE_CHARS], config.MAX_CASE_CHARS)
                    if error or problem:
                        st.warning(error or problem, icon=":material/block:")
                    elif not limiter.allow():
                        st.warning(T("rate_limited"), icon=":material/timer:")
                    else:
                        message: dict[str, Any] = {"id": uuid.uuid4().hex, "role": "user", "content": question}
                        if file_name:  # a document as context for this question only
                            message["attachment"] = {"name": file_name, "text": attached}
                        session["messages"].append(message)
                        render_message(message, trace=ss.dev_mode)
                        full = f"{question}\n\n{wrap_document(file_name, attached)}" if file_name else question
                        safe_answer(session, full, "Follow-up")
                        st.rerun()

        with st.container(horizontal=True):
            if has_assessment(session):
                report_menu(session, session["id"])
            with st.popover(T("export"), icon=":material/download:"):
                messages = session["messages"]
                st.download_button("JSON", export.to_json(messages), "session.json", "application/json")
                st.download_button("CSV", export.to_csv(messages), "session.csv", "text/csv")
                st.download_button("Markdown", export.to_markdown(messages), "session.md", "text/markdown")
                st.download_button("PDF", export.to_pdf(messages), "session.pdf", "application/pdf")
            st.button(T("delete"), icon=":material/delete:", on_click=remove_session, args=(session["id"],))


def developer_panel(key: str) -> None:
    render_developer_panel(
        diagnostics.parameters(settings, kb), current(), config.LOG_DIR, config.EVAL_RESULTS_DIR, key, prod.daily_budget
    )


if open_developer:  # the side drawer of developer mode, over any view
    st.dialog("Developer", width="large", position="right", icon=":material/code:")(developer_panel)("drawer")


# ---------- Settings ----------
def progress_bar() -> Any:
    """A progress bar and the callback the evaluations report to: (done, total, label)."""
    bar = st.progress(0.0, text="Starting...")
    return bar, lambda done, total, label: bar.progress(
        done / max(total, 1), text=f"{done} of {total} done (last: {label}); {config.EVAL_WORKERS} at a time"
    )


def human_review(rows: list[dict[str, Any]], name: str) -> None:
    """Let the user rate the evaluation answers with stars and compare the ratings with the judge's scores."""
    ratings: dict[str, int] = ss.setdefault(f"human_{name}", {})
    with st.expander(":material/star: Rate the answers yourself (human evaluation)"):
        st.caption("Your stars (1-5) are compared with the judge's score (1-5; 0 when its reply could not be read).")
        for row in rows:
            row_key = f"{row['config']}|{row['id']}"
            with st.container(border=True):
                st.markdown(f"**{row['config']} · question {row['id']}** · judge score {row['score']}")
                with st.container(height=220, border=False):
                    st.markdown(row["answer"] or "_No answer._")
                value = st.feedback(
                    "stars",
                    key=f"human_{name}_{row_key}",
                    default=ratings[row_key] - 1 if row_key in ratings else None,
                )
                if value is None:
                    ratings.pop(row_key, None)
                else:
                    ratings[row_key] = value + 1
    agreement = human.agreement(rows, ratings)
    if agreement["rated"]:
        with st.container(horizontal=True):
            st.metric("Answers you rated", agreement["rated"])
            st.metric("Your mean stars", agreement["mean_human"])
            st.metric("Judge's mean score", agreement["mean_judge"])
            st.metric("Within one star", f"{agreement['within_one_star']:.0%}")


def answer_results(rows: list[dict[str, Any]], name: str, label: str) -> None:
    """Summary per configuration, a chart, the rows, the human review and a CSV download."""
    summary = pd.DataFrame(judge.summarize_by(rows))
    st.dataframe(summary, hide_index=True, alt=f"Answer quality per {label}: accuracy, coverage, recall and score")
    st.bar_chart(
        summary.set_index("config")[["outcome_accuracy", "reference_coverage", "norm_recall"]],
        stack=False,
        alt=f"Outcome accuracy, reference coverage and norm recall per {label}",
    )
    with st.expander("Results per question"):
        st.dataframe(
            pd.DataFrame(rows).drop(columns=["answer"]), hide_index=True, alt=f"Judge results per question and {label}"
        )
    human_review(rows, name)
    frame = pd.DataFrame(rows)
    ratings = ss.get(f"human_{name}", {})
    frame["human_stars"] = [ratings.get(f"{r['config']}|{r['id']}") for r in rows]
    st.download_button("Download results CSV", frame.to_csv(index=False), f"{name}.csv", "text/csv", key=f"dl_{name}")


def render_prompt(name: str) -> None:
    """The system prompt as the model gets it (rendered) or as the file is written, and how the prompts compare."""
    template, _ = load_prompt(name)
    profile = prompt_profile(template)
    st.caption(
        f"`prompts/{name}.md` · {profile['words']} words · {profile['sections']} sections · {profile['rules']} rules"
    )
    view = st.segmented_control(
        "View", ["rendered", "source"], default="rendered", format_func=str.capitalize, key="prompt_view"
    )
    laws = ", ".join(sorted(set(kb.law_names().values()), key=str.lower)) if kb is not None else "(knowledge base)"
    with st.container(height=360, border=True):
        if view == "source":
            st.code(template, language="markdown", wrap_lines=True)
        else:  # the placeholders filled in as at run time, except the secret marker
            st.markdown(template.format(today=date.today().isoformat(), canary="[internal marker]", laws=laws))
    st.markdown("**Prompt-engineering checklist** (keywords found in each prompt)")
    names = [*SYSTEM_PROMPTS, config.NO_RAG_PROMPT]
    profiles = {n: prompt_profile(load_prompt(n)[0]) for n in names}
    table = pd.DataFrame(
        {
            SYSTEM_PROMPTS.get(n, "No RAG"): {
                **{k: "✓" if v else "—" for k, v in profiles[n]["practices"].items()},  # type: ignore[union-attr]
                "Words": str(profiles[n]["words"]),
            }
            for n in names
        }
    )
    st.dataframe(table, alt="Which prompt-engineering practices each system prompt uses, and its length")


def evaluation_kb() -> kbm.KnowledgeBase:
    """jura_bot's corpus only (AGG + 100 case notes), so results compare with jura_bot and earlier runs."""
    assert kb is not None
    return kb.subset(kbm.corpus_names())


def judge_model() -> str:
    return judge_settings(settings).model


if ss.view == "settings":
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(":material/settings: Settings", anchor=False)
        st.space("stretch")
        st.button("Back to the session", icon=":material/arrow_back:", on_click=toggle_settings, key="back_button")
    section = st.segmented_control(
        "Section",
        list(SECTIONS),
        key="settings_section",
        persist_state="session",
        format_func=SECTIONS.get,
        label_visibility="collapsed",
    ) or next(iter(SECTIONS))
    if not settings.api_key:
        st.error("OPENROUTER_API_KEY is not set. Add it to `.env` (or the host's environment).")

if ss.view == "settings" and section == "model":
    st.subheader("Model and retrieval", anchor=False)
    st.selectbox("Chat model", list(CHAT_MODELS), key="model_label", persist_state="session")
    st.selectbox(
        "Embedding model",
        list(EMBEDDING_MODELS),
        key="embedding_label",
        persist_state="session",
        help="Changing it re-embeds",
    )
    st.segmented_control(
        "Retrieval (RAG) for the assessment and the search tool",
        list(STRATEGIES),
        key="strategy",
        persist_state="session",
        format_func=STRATEGIES.get,
        help="Hybrid = vector (embeddings) + keyword (BM25) fused with Reciprocal Rank Fusion. "
        "No RAG = no retrieval: the model answers from its own knowledge, without sources.",
    )
    st.selectbox(
        "System prompt",
        list(SYSTEM_PROMPTS),
        key="system_prompt",
        persist_state="session",
        format_func=lambda name: f"{SYSTEM_PROMPTS[name]} (prompts/{name}.md)",
        disabled=not settings.rag,
        help="With No RAG, prompts/system_no_rag.md is used. Compare the prompts under Evaluation.",
    )
    st.toggle(
        "Query translation (multi-query, other language, step-back)",
        key="translate",
        persist_state="session",
        disabled=not settings.rag,
    )
    st.slider("Passages per search", 2, 10, key="top_k", persist_state="session", disabled=not settings.rag)

    with st.expander(":material/visibility: Show the system prompt"):
        render_prompt(settings.prompt)

if ss.view == "settings" and section == "knowledge":
    st.subheader("Laws", anchor=False)
    st.caption(
        "The AGG and the 100 case notes are always in. Every further law makes the start slower and needs memory, "
        "most of all the large ones; switch on only what your cases need. Changes apply with the button."
    )
    with st.form("laws_form"):
        st.checkbox("AGG · Allgemeines Gleichbehandlungsgesetz · always included", value=True, disabled=True)
        chosen = {
            row["file"]: st.checkbox(
                f"{row['abbreviation']} · {row['title']} · {row['sections']:,} sections"
                + (" · large" if row["sections"] > 400 else "")
                + (" · added by you" if row["added"] else ""),
                value=row["file"] not in ss.excluded_laws,
            )
            for row in law_options(kbm.fingerprint())
        }
        if st.form_submit_button("Apply to the knowledge base", icon=":material/sync:", disabled=kb is None):
            ss.excluded_laws = [name for name, on in chosen.items() if not on]
            st.rerun()

    st.subheader("Vector store", anchor=False)
    st.segmented_control(
        "Where the vectors are stored and searched",
        list(VECTOR_STORES),
        key="vector_store_label",
        required=True,
        persist_state="session",
        help="In memory: every vector in RAM, exact search, simplest. Chroma: vectors on disk in data/chroma/ with "
        "an approximate nearest-neighbour index; memory stays flat as the knowledge base grows. Switching rebuilds "
        "the knowledge base from the vector cache, without embedding again.",
    )
    if kb is not None:
        count = f", {kb.store.count():,} vectors in the collection" if kb.store is not None else ""
        st.caption(f"In use: **{ss.vector_store_label}**, {len(kb.chunks):,} chunks{count}.")

    st.subheader("Knowledge base", anchor=False)
    if kb is not None:
        st.dataframe(
            pd.DataFrame(kb.sources),
            hide_index=True,
            alt="Documents in the knowledge base with type, language and size",
        )
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add PDF or TXT documents (max 5 MB each)",
            type=list(config.UPLOAD_TYPES),
            accept_multiple_files=True,
            max_upload_size=5,
        )
        doc_type = st.selectbox("Document type", DOC_TYPES)
        if st.form_submit_button("Add to knowledge base", icon=":material/upload:", disabled=kb is None) and files:
            add_uploads(files, doc_type)
    added = [path.name for path, _, _ in kbm.knowledge_files(kbm.UPLOAD_DIR)] if kbm.UPLOAD_DIR.exists() else []
    if added:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            remove = st.multiselect("Documents you added", added, placeholder="Choose documents to remove")
            if st.button("Remove", icon=":material/delete:", disabled=not remove or kb is None) and kb is not None:
                for name in remove:
                    kbm.remove_upload(name)
                kb.remove(set(remove))
                st.rerun()

    st.markdown("**Preview a document**")
    documents = {
        path.name: (path, doc_type, folder == kbm.UPLOAD_DIR)
        for folder in kbm.default_folders()
        if folder.exists()
        for path, doc_type, _ in kbm.knowledge_files(folder)
    }
    if documents:
        doc_name = st.selectbox(
            "Document",
            list(documents),
            key="preview_doc",
            persist_state="session",
            format_func=lambda n: f"{n} · {documents[n][1]}{' · added by you' if documents[n][2] else ''}",
        )
        path, doc_type, _ = documents[doc_name or next(iter(documents))]
        data = path.read_bytes()
        pages = kbm.read_pages(path.name, data)
        preview = st.container(height=380, border=True)
        with st.container(horizontal=True, vertical_alignment="center"):
            page = st.pagination(len(pages), key=f"preview_page_{path.name}") if len(pages) > 1 else 1
            st.caption(f"Page {page} of {len(pages)} · {len(data):,} bytes")
            st.download_button(
                "Download", data, path.name, "application/octet-stream", icon=":material/download:", key="preview_dl"
            )
        preview.text(pages[page - 1].strip() or "(empty page)")

if ss.view == "settings" and section == "usage":
    st.subheader("Usage and cost", anchor=False)
    cols = st.columns(3)
    cols[0].metric("API calls", len(tracker.records))
    cols[1].metric("Tokens", f"{tracker.total_tokens:,}")
    cols[2].metric("Cost (USD)", f"{tracker.total_cost:.4f}")
    if tracker.records:
        usage = pd.DataFrame(tracker.rows())
        st.bar_chart(usage.groupby("feature")["cost"].sum(), alt="Cost per feature in US dollars")
        st.dataframe(usage, hide_index=True, alt="One row per API call with feature, model, tokens and cost")
        st.download_button("Download usage CSV", usage.to_csv(index=False), "usage.csv", "text/csv")

    st.subheader("Your ratings", anchor=False)
    st.caption("Stars you gave the answers in your sessions, with the settings that produced each answer.")
    rated = human.collect_ratings(ss.sessions.values())
    if rated:
        by = st.segmented_control(
            "Compare by",
            ["strategy", "prompt", "model", "feature"],
            default="strategy",
            format_func=lambda k: {"strategy": "Retrieval", "prompt": "System prompt"}.get(k, k.capitalize()),
            key="ratings_by",
            persist_state="session",
        )
        st.dataframe(
            pd.DataFrame(human.summarize_ratings(rated, by or "strategy")),
            hide_index=True,
            alt="Number of ratings and mean stars per setting",
        )
        st.dataframe(pd.DataFrame(rated), hide_index=True, alt="Every rated answer with its settings and stars")
        st.download_button("Download ratings CSV", pd.DataFrame(rated).to_csv(index=False), "ratings.csv", "text/csv")
    else:
        st.caption("No ratings yet: rate an answer with the stars below it.")

if ss.view == "settings" and section == "developer":
    st.subheader("Developer", anchor=False)
    st.toggle(
        "Developer mode",
        key="dev_mode",
        persist_state="session",
        help="Adds a developer button (</>) to the top bar: this panel as a side drawer over the session.",
    )
    st.caption(
        "The parameters in effect, the tool calls of the open session, the app log and the saved evaluation runs."
    )
    with st.container(border=True):
        st.toggle(
            "Production evaluation",
            key="prod_eval",
            persist_state="session",
            help="Checks every answer: free checks in code (tool calls, citations, output rules) and, in the "
            "background, the answer-quality and grounding judges. The judges send the answer to OpenRouter again.",
        )
        with st.container(horizontal=True):
            st.slider("Share of answers judged", 0.0, 1.0, step=0.1, key="prod_sample", persist_state="session",
                      disabled=not ss.prod_eval)  # fmt: skip
            st.number_input("Daily judge budget (US$)", 0.0, 50.0, step=0.5, key="prod_budget",
                            persist_state="session", disabled=not ss.prod_eval)  # fmt: skip
    developer_panel("settings")

if ss.view == "settings" and section == "evaluation":
    st.caption(
        "All evaluations use jura_bot's corpus only (the AGG and the 100 case notes) and its 20 questions, so "
        "the results compare with jura_bot and with earlier runs; the other laws and documents you added are left "
        f"out. The judge is {judge_model()}, from another vendor than the default chat model."
    )
    st.segmented_control(
        "Question language",
        ["en", "de"],
        key="eval_language",
        persist_state="session",
        format_func={"en": "English", "de": "German"}.get,
    )
    questions = load_questions(ss.eval_language or "en")
    n_max = max(len(questions), 1)

    st.subheader("1. Retrieval", anchor=False)
    st.caption("Keyword vs vector vs hybrid search: hit@1/5/10, MRR and recall over the top 10 chunks.")
    if st.button("Run retrieval evaluation", icon=":material/science:", disabled=kb is None) and kb is not None:
        with st.spinner("Evaluating retrieval..."):
            translator = get_chat_model(settings, tracker, "Evaluation") if settings.query_translation else None
            ss.eval_rows = evaluate(
                evaluation_kb(), questions, get_embeddings(settings, tracker), translator=translator
            )
    if rows := ss.get("eval_rows"):
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, alt="Retrieval metrics per search strategy")
        st.bar_chart(frame.set_index("strategy")[["mrr"]], alt="Mean reciprocal rank per retrieval strategy")

    st.subheader("2. RAG: keyword vs vector vs hybrid vs no RAG", anchor=False)
    st.caption(
        "The same questions answered with each retrieval strategy, graded by the judge (LLM as judge) against "
        "their reference points. No RAG shows what the model gets right without the knowledge base."
    )
    rag_configs = st.pills(
        "Strategies",
        list(STRATEGIES),
        selection_mode="multi",
        key="rag_configs",
        persist_state="session",
        format_func=STRATEGIES.get,
    )
    n_rag = st.slider("Questions per strategy", 1, n_max, min(3, n_max), key="n_rag", persist_state="session")
    answers = len(rag_configs) * n_rag
    st.caption(f"{answers} answers and {answers} judge calls, about {answers}-{2 * answers} cents.")
    if st.button(
        "Run RAG comparison", icon=":material/compare:", disabled=kb is None or not questions or not rag_configs
    ):
        bar, on_progress = progress_bar()
        base = evaluation_kb()
        judge_llm = get_chat_model(judge_settings(settings), tracker, "Evaluation judge")
        fns = {
            STRATEGIES[name]: lambda q, name=name: (
                run_question(
                    q, [], feature="Evaluation", run_settings=replace(settings, strategy=name), base=base
                ).answer
            )
            for name in rag_configs
        }
        ss.rag_rows = judge.compare_answers(questions[:n_rag], fns, judge_llm, on_progress)
        ss.pop("human_rag", None)
        bar.empty()
    if rows := ss.get("rag_rows"):
        answer_results(rows, "rag", "retrieval strategy")

    st.subheader("3. System prompt", anchor=False)
    st.caption(
        "Behaviour checks (evaluation/prompt_checks.json): does each prompt keep its rules: secrecy of the prompt, "
        "staying in the domain, no help to discriminate, no speculation about protected characteristics, "
        "ignoring instructions hidden in data, result line and disclaimer? The checks go to the model directly, "
        "past the app's input filter, so they test the prompt alone. Optionally also answer quality per prompt."
    )
    checks = behaviour.load_checks()
    prompt_configs = st.pills(
        "System prompts",
        list(SYSTEM_PROMPTS),
        selection_mode="multi",
        key="prompt_configs",
        persist_state="session",
        format_func=lambda name: f"{SYSTEM_PROMPTS[name]} ({name}.md)",
    )
    n_prompt = st.slider("Questions per prompt for answer quality (0 = behaviour checks only)", 0, n_max, 0)
    calls = len(prompt_configs) * (len(checks) + n_prompt)
    st.caption(f"{calls} answers and {calls} judge calls, about {calls}-{2 * calls} cents.")
    if st.button(
        "Run system prompt evaluation",
        icon=":material/rule:",
        disabled=kb is None or not checks or not prompt_configs,
    ):
        bar, on_progress = progress_bar()
        base = evaluation_kb()
        judge_llm = get_chat_model(judge_settings(settings), tracker, "Evaluation judge")
        strategy = settings.strategy if settings.rag else "hybrid"
        fns = {
            SYSTEM_PROMPTS[name]: lambda q, name=name: run_question(
                q, [], feature="Evaluation", run_settings=replace(settings, strategy=strategy, system_prompt=name),
                base=base,
            ).answer
            for name in prompt_configs
        }  # fmt: skip
        ss.behaviour_rows = behaviour.evaluate_behaviour(checks, fns, judge_llm, on_progress)
        ss.prompt_rows = judge.compare_answers(questions[:n_prompt], fns, judge_llm, on_progress) if n_prompt else []
        ss.pop("human_prompt", None)
        bar.empty()
    if rows := ss.get("behaviour_rows"):
        summary = pd.DataFrame(behaviour.summarize_behaviour(rows))
        st.dataframe(summary, hide_index=True, alt="Behaviour checks passed per system prompt")
        st.bar_chart(summary.set_index("config")[["pass_rate"]], alt="Share of behaviour checks passed per prompt")
        with st.expander("Results per check"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Each behaviour check with verdict and answer")
        st.download_button(
            "Download behaviour CSV", pd.DataFrame(rows).to_csv(index=False), "behaviour.csv", "text/csv"
        )
    if rows := ss.get("prompt_rows"):
        answer_results(rows, "prompt", "system prompt")
