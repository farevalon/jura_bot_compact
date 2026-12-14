"""Jura Bot Compact, the Streamlit entry point: `uv run streamlit run main.py`.

Sidebar: a "New session" button and the saved sessions. Session tab: a case description (typed, pasted or from a
file) -> similar cases and laws by similarity -> the LLM's assessment -> follow-up questions. Admin tab: settings,
privacy, knowledge base, usage and cost, evaluation. Business logic lives in src/jura_bot_compact; this file only
wires the UI.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.assessment import matching
from jura_bot_compact.assessment.cases import CaseNote, load_case_notes
from jura_bot_compact.assessment.sessions import delete_session, load_sessions, new_session, save_session, title_for
from jura_bot_compact.chat.agent import AgentResult, run_agent
from jura_bot_compact.chat.safety import RateLimiter, validate_question, validate_upload
from jura_bot_compact.chat.tools import ToolContext
from jura_bot_compact.core import config
from jura_bot_compact.core.config import CHAT_MODELS, DOC_TYPES, EMBEDDING_MODELS, Settings
from jura_bot_compact.core.llm import get_chat_model, get_embeddings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.data import federal_laws
from jura_bot_compact.evaluation import judge, load_questions
from jura_bot_compact.evaluation.retrieval import evaluate
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.ui import export
from jura_bot_compact.ui.themes import DEFAULT_THEME, THEMES, theme_css
from jura_bot_compact.ui.views import render_case_matches, render_law_matches, render_message

st.set_page_config(page_title="Jura Bot Compact", page_icon=":material/gavel:")

config.LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(  # logs carry ids, tool names, counts and timings, never question or document text
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.FileHandler(config.LOG_DIR / "app.log", encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("jura_bot_compact.app")

EXAMPLES = {
    ":material/work: Age limit in a job ad": "A job ad asked for applicants 'between 25 and 35'. I am 52 and was "
    "rejected on 2026-03-02. Is this discrimination, how much compensation is possible with a salary of 4,000 "
    "euros, and until when must I claim?",
    ":material/home: Flat refused because of origin": "Ein Vermieter mit 40 Wohnungen hat meine Bewerbung "
    "abgelehnt und am Telefon gesagt, er vermiete nicht an Ausländer. Welche Ansprüche habe ich?",
    ":material/accessible: Wheelchair user at a gym": "A gym refused me a membership because I use a wheelchair, "
    "saying the insurance would not cover it. Can I do something about it?",
}
HELP = """
**What it does.** Describe a discrimination case: type or paste it, or drop a TXT or PDF file. Jura Bot compares
it with the case notes and the laws in its knowledge base (the German General Act on Equal Treatment, AGG, and
100 fictitious case notes of an anti-discrimination advice centre) and lists the most similar ones with their
similarity. Then the language model assesses your case from these sources and cites them as [1], [2], ...

**Search.** *Semantic* compares meaning with embeddings (works across German and English); *keyword* compares
words (BM25), and its percentages are relative to the best match. Click a row to read the case or section.

**More sources.** *Add cases* adds your own case notes; *Add a law* adds a German federal law by name. Both are
embedded and searchable right away.

**Tips.** Say what happened, which characteristic (age, sex, origin, religion, disability, sexual identity), when
you were rejected or learned of it, and your salary for compensation questions. Answers are AI-generated research
support, not legal advice; the Federal Anti-Discrimination Agency offers free counselling.
"""
MODES = {"semantic": "Semantic", "keyword": "Keyword"}
SORTS = {"similarity": "Similarity", "date": "Date"}


# ---------- shared state (single user) ----------
@st.cache_resource
def app_state() -> tuple[UsageTracker, RateLimiter]:
    return UsageTracker(), RateLimiter(*config.RATE_LIMIT)


@st.cache_resource(show_spinner="Building the knowledge base: embedding the documents...")
def load_knowledge_base(
    embedding_model: str, pseudonymize: bool, always: tuple[str, ...], files: tuple, _tracker: UsageTracker
) -> tuple[kbm.KnowledgeBase, Pseudonymizer | None]:
    """Rebuilt when a shipped file changes (`files`); added cases and laws are embedded into it incrementally."""
    embeddings = get_embeddings(Settings(embedding_model=embedding_model), _tracker)
    pseudonymizer = Pseudonymizer(always) if pseudonymize else None
    kb = kbm.build_knowledge_base(embeddings.embed_documents, pseudonymizer=pseudonymizer)
    log.info("knowledge base built files=%d chunks=%d", len(files), len(kb.chunks))
    return kb, pseudonymizer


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
    "translate": True,
    "top_k": 5,
    "pseudonymize": True,
    "always_names": "",
    "eval_language": "en",
    "search_mode": "semantic",
    "sort_by": "similarity",
}
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)
ss = st.session_state
if "sessions" not in ss:
    ss.sessions = load_sessions()  # id -> session, most recent first
if ss.get("session_id") not in ss.sessions:
    fresh = new_session()
    ss.sessions = {fresh["id"]: fresh, **ss.sessions}
    ss.session_id = fresh["id"]

settings = Settings(
    model=CHAT_MODELS[ss.model_label],
    embedding_model=EMBEDDING_MODELS[ss.embedding_label],
    strategy=ss.strategy or "hybrid",
    query_translation=ss.translate,
    top_k=ss.top_k,
    pseudonymize=ss.pseudonymize,
)
tracker, limiter = app_state()
always = tuple(n.strip() for n in ss.always_names.splitlines() if n.strip())

kb, pseudonymizer, kb_error = None, None, None
if settings.api_key:
    try:
        kb, pseudonymizer = load_knowledge_base(
            settings.embedding_model, settings.pseudonymize, always, kbm.fingerprint((kbm.KNOWLEDGE_DIR,)), tracker
        )
    except Exception as exc:  # boundary: show the problem instead of crashing the app
        kb_error = f"Could not build the knowledge base: {exc}"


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
    ss.search_mode = ss.sessions[session_id]["mode"]


def start_new_session() -> None:
    if current()["query"]:  # an empty session stays open
        fresh = new_session()
        ss.sessions = {fresh["id"]: fresh, **ss.sessions}
        ss.session_id = fresh["id"]
    ss.case_text = ""


def remove_session(session_id: str) -> None:
    delete_session(session_id)
    ss.sessions.pop(session_id, None)
    ss.pop("session_id", None)


def fill_example(key: str) -> None:
    if picked := ss.get(key):
        ss.case_text = EXAMPLES[picked]


# ---------- knowledge base updates ----------
def add_to_knowledge_base(paths: list[tuple[Path, str, str | None]]) -> int:
    """Embed only the new files and add them to the cached knowledge base (no full rebuild)."""
    assert kb is not None
    n = kbm.add_files(kb, paths, get_embeddings(settings, tracker).embed_documents, pseudonymizer)
    log.info("knowledge base updated files=%d chunks=%d", len(paths), n)
    return n


def add_uploads(files: list[Any], doc_type: str) -> None:
    for f in files:
        if problem := validate_upload(f.name, f.size):
            st.error(problem)
            continue
        try:
            path = kbm.save_upload(f.name, f.getvalue(), doc_type)
            n = add_to_knowledge_base([(path, doc_type, None)])
            st.toast(f"Added {f.name} ({n} chunks).", icon=":material/check_circle:")
        except Exception as exc:  # boundary: one bad file must not stop the others
            st.error(f"{f.name}: could not be added ({exc}).")


def in_knowledge_base(file_name: str) -> bool:
    return any((folder / file_name).exists() for folder in kbm.default_folders())


@st.dialog("Add cases")
def add_cases_dialog() -> None:
    st.caption("Case notes as TXT or PDF, up to 5 MB each. They are embedded and listed with the similar cases.")
    files = st.file_uploader(
        "Case notes", type=list(config.UPLOAD_TYPES), accept_multiple_files=True, max_upload_size=5
    )
    if st.button("Add to knowledge base", type="primary", icon=":material/upload:", disabled=not files):
        with st.spinner("Embedding the case notes..."):
            add_uploads(files or [], "case")
        st.rerun()


@st.dialog("Add a law")
def add_law_dialog() -> None:
    st.caption(
        "German federal laws from gesetze-im-internet.de, the official texts of the Federal Ministry of Justice."
    )
    query = st.text_input(
        "Name or abbreviation of the law", placeholder="e.g. ArbGG or Arbeitsgerichtsgesetz", max_chars=100
    )
    if not query.strip():
        return
    try:
        found = federal_laws.search_laws(query, law_index())
    except Exception as exc:  # boundary: the site may be unreachable
        st.error(f"The list of laws could not be loaded ({exc}).")
        return
    if not found:
        st.info("No law matches this name. Try the abbreviation or another word of the title.")
        return
    titles = {entry.slug: entry.title for entry in found}
    slug = st.radio("Matching laws", list(titles), format_func=lambda s: f"{titles[s]} ({s})")
    if slug and in_knowledge_base(f"{slug}.txt"):
        st.info("This law is already in the knowledge base.")
    elif slug and st.button(f"Confirm: add {titles[slug]}", type="primary", icon=":material/add_circle:"):
        try:
            with st.spinner("Downloading and embedding the law..."):
                law = federal_laws.download_law(slug)
                path = kbm.save_upload(law.file_name, federal_laws.to_text(law).encode("utf-8"), "statute")
                n = add_to_knowledge_base([(path, "statute", "de")])
        except Exception as exc:  # boundary: network errors and unusual files become a message
            st.error(f"The law could not be added ({exc}).")
            return
        st.toast(f"Added the {law.abbreviation}: {len(law.sections)} sections, {n} chunks.", icon=":material/check:")
        st.rerun()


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
    log.info("matched mode=%s cases=%d laws=%d", session["mode"], len(session["cases"]), len(session["laws"]))


def run_question(
    question: str,
    history: list[dict[str, Any]],
    on_event: Any = lambda _m: None,
    feature: str = "Chat",
    context: list[int] | None = None,
) -> AgentResult:
    """Pseudonymize (if enabled), run the agent, and re-identify the answer and sources for display."""
    assert kb is not None
    ctx = ToolContext(
        kb=kb,
        embeddings=get_embeddings(settings, tracker),
        settings=settings,
        translator=get_chat_model(settings, tracker, "Query translation") if settings.query_translation else None,
    )
    masked_history = [{"role": m["role"], "content": mask(m["content"])} for m in history]
    llm = get_chat_model(settings, tracker, feature)
    result = run_agent(mask(question), masked_history, llm, ctx, on_event, context=context)
    result.answer = unmask(result.answer)
    result.sources = [{**s, "text": unmask(s["text"])} for s in result.sources]
    return result


def answer(question: str, history: list[dict[str, Any]], feature: str, context: list[int] | None = None) -> dict:
    """Run the agent with live progress and return the assistant message for the session."""
    with st.status(":shimmer[Working on it]", type="compact") as status:
        result = run_question(question, history, on_event=status.write, feature=feature, context=context)
        status.update(label=f"Done in {result.seconds} s", state="complete")
    log.info("answered tools=%d sources=%d seconds=%.1f", len(result.steps), len(result.sources), result.seconds)
    return {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": result.answer,
        "steps": result.steps,
        "sources": result.sources,
        "seconds": result.seconds,
    }


def safe_answer(session: dict[str, Any], question: str, feature: str, context: list[int] | None = None) -> None:
    """Answer into the session; API, network or provider errors become a message."""
    history = session["messages"][:-1] if feature == "Follow-up" else []
    with st.chat_message("assistant"):
        try:
            session["messages"].append(answer(question, history, feature, context))
        except Exception as exc:  # boundary: show the error instead of crashing
            log.warning("answer failed: %s", type(exc).__name__)
            session["messages"].append(
                {"id": uuid.uuid4().hex, "role": "assistant", "content": f"Sorry, something went wrong: {exc}"}
            )
    persist(session)


def document_page(source: str, page: int) -> str:
    """The original text of one page of a knowledge document."""
    for folder in kbm.default_folders():
        if (path := folder / source).exists():
            pages = kbm.read_pages(path.name, path.read_bytes())
            return pages[page - 1].strip() if 0 < page <= len(pages) else ""
    return ""


# ---------- sidebar ----------
with st.sidebar:
    st.button(
        "New session", icon=":material/edit_square:", width="stretch", on_click=start_new_session, key="jb_primary_new"
    )
    st.caption("Sessions")
    with st.container(gap=None):
        for sid, s in ss.sessions.items():
            if not s["query"]:
                continue
            st.button(
                f"**{s['title']}**" if sid == ss.session_id else s["title"],
                type="tertiary",
                wrap=False,
                key=f"open_{sid}",
                help=f"{s['created'][:16].replace('T', ' ')} · {MODES.get(s['mode'], s['mode'])} search",
                on_click=open_session,
                args=(sid,),
            )
    st.caption("Sessions are saved on this computer in the `sessions/` folder, with the original text.")
    theme = st.selectbox(
        "Colour theme",
        list(THEMES),
        format_func=lambda name: THEMES[name].label,
        key="colour_theme",
        bind="query-params",  # kept in the URL, so a reload keeps the theme
    )
st.html(f"<style>{theme_css(theme or DEFAULT_THEME)}</style>")

session_tab, admin_tab = st.tabs([":material/gavel: Session", ":material/settings: Admin"])

# ---------- Session ----------
with session_tab:
    with st.container(key="jb_banner"):
        st.title(":material/gavel: Jura Bot Compact", anchor=False)
        st.caption("Anti-discrimination law assistant (AGG). Assessments are AI-generated and not legal advice.")
    with st.expander(":material/help: How to use Jura Bot"):
        st.markdown(HELP)
    if not settings.api_key:
        st.error("OPENROUTER_API_KEY is not set. Add it to `.env` (or the host's environment).")
    if kb_error:
        st.error(kb_error)

    session = current()
    search_mode = st.segmented_control(
        "Search",
        list(MODES),
        key="search_mode",
        format_func=MODES.get,
        help="Semantic compares meaning with embeddings; keyword compares words (BM25).",
    )

    if not session["query"]:
        st.pills(
            "Examples",
            list(EXAMPLES),
            key=f"example_{session['id']}",
            on_change=fill_example,
            args=(f"example_{session['id']}",),
        )
        with st.container(border=True, key="jbcard_input"):
            with st.form("case_form", border=False):
                text = st.text_area(
                    "Describe the case or paste the question",
                    key="case_text",
                    height=150,
                    max_chars=config.MAX_CASE_CHARS,
                    placeholder="What happened, when, and which characteristic was involved?",
                )
                upload = st.file_uploader(
                    "Or drop a file with the case (TXT or PDF)", type=list(config.UPLOAD_TYPES), max_upload_size=5
                )
                submitted = st.form_submit_button(
                    "Find similar cases and laws",
                    type="primary",
                    icon=":material/search:",
                    disabled=kb is None,
                    key="jb_primary_find",
                )
        upload_problem = validate_upload(upload.name, upload.size) if submitted and upload is not None else None
        if upload_problem:
            st.error(upload_problem)
        elif submitted and kb is not None:
            parts = [text or ""]
            if upload is not None:  # the file's text is added to what was typed
                parts.append("\n".join(kbm.read_pages(upload.name, upload.getvalue())))
            joined = "\n\n".join(p.strip() for p in parts if p.strip())
            case_text, error = validate_question(joined, config.MAX_CASE_CHARS)
            if error:
                st.warning(error, icon=":material/block:")
            elif not limiter.allow():
                st.warning("Too many requests in the last hour. Please wait a little.", icon=":material/timer:")
            else:
                session.update(
                    query=case_text,
                    title=title_for(case_text),
                    file_name=upload.name if upload is not None else None,
                    mode=search_mode or "semantic",
                    messages=[{"id": uuid.uuid4().hex, "role": "user", "content": case_text}],
                )
                try:
                    with st.spinner("Comparing your case with the cases and laws..."):
                        find_matches(session)
                    persist(session)
                    st.rerun()
                except Exception as exc:  # boundary: API or network errors become a message
                    log.warning("matching failed: %s", type(exc).__name__)
                    session.update(query="", messages=[])
                    st.error(f"Sorry, the search failed: {exc}")
    else:
        with st.chat_message("user"):
            text = session["query"]
            st.markdown(text if len(text) <= 600 else text[:600] + " …")
            if len(text) > 600:
                with st.expander("Full text"):
                    st.text(text)
            if session["file_name"]:
                st.caption(f":material/attach_file: From {session['file_name']}")

        if search_mode and search_mode != session["mode"] and kb is not None:
            session["mode"] = search_mode
            with st.spinner("Searching again..."):
                find_matches(session)
            persist(session)

        with st.container(border=True, key="jbcard_cases"):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.subheader("Similar cases", anchor=False)
                st.space("stretch")
                sort_by = st.segmented_control("Sort by", list(SORTS), key="sort_by", format_func=SORTS.get)
                if st.button("Add cases", icon=":material/note_add:", disabled=kb is None):
                    add_cases_dialog()
            cases = matching.sort_cases(session["cases"], sort_by or "similarity")
            if cases:
                picked = render_case_matches(cases, key=f"cases_{session['id']}_{sort_by}")
                if picked is not None:
                    note = case_notes(kbm.fingerprint()).get(cases[picked]["source"])
                    if note:
                        with st.container(border=True):
                            st.markdown(f"**{note.number}**: {note.title}")
                            st.caption(
                                f"{note.date or 'no date'} · {'added by you' if note.added else 'jura_bot case note'}"
                            )
                            for label, part in (("Facts", note.facts), ("Legal assessment", note.assessment)):
                                if part:
                                    with st.expander(label):
                                        st.markdown(part)
                            if note.result:
                                st.markdown(f"**Result.** {note.result}")
            else:
                st.caption("No case notes in the knowledge base.")

        with st.container(border=True, key="jbcard_laws"):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.subheader("Relevant laws", anchor=False)
                st.space("stretch")
                if st.button("Add a law", icon=":material/library_add:", disabled=kb is None):
                    add_law_dialog()
            if session["laws"]:
                picked = render_law_matches(session["laws"], key=f"laws_{session['id']}")
                if picked is not None:
                    law = session["laws"][picked]
                    with st.container(border=True):
                        st.markdown(document_page(law["source"], law["page"]) or law["citation"])
            if session["mode"] == "keyword":
                st.caption("Keyword similarity is relative to the best match (100 %).")
            if len(session["variants"]) > 1:
                with st.expander(f"Compared using {len(session['variants'])} versions of your text"):
                    st.markdown("\n".join(f"{i}. {v}" for i, v in enumerate(session["variants"])))

        with st.container(border=True, key="jbcard_assessment"):
            st.subheader("Assessment", anchor=False)
            for msg in session["messages"][1:]:
                render_message(msg)
            if len(session["messages"]) == 1:
                if st.button(
                    "Assess the case",
                    type="primary",
                    icon=":material/balance:",
                    disabled=kb is None,
                    key="jb_primary_assess",
                ):
                    if not limiter.allow():
                        st.warning("Too many requests in the last hour. Please wait a little.", icon=":material/timer:")
                    elif kb is not None:
                        context = matching.context_chunks(
                            kb, session["cases"], session["laws"], config.MAX_CONTEXT_PASSAGES
                        )
                        safe_answer(session, session["query"], "Assessment", context)
                        st.rerun()
            else:
                follow_up = st.chat_input(
                    "Ask a follow-up question",
                    max_chars=config.MAX_QUESTION_CHARS,
                    disabled=kb is None,
                    key="follow_up",
                )
                if follow_up and kb is not None:
                    question, error = validate_question(follow_up)
                    if error:
                        st.warning(error, icon=":material/block:")
                    elif not limiter.allow():
                        st.warning("Too many requests in the last hour. Please wait a little.", icon=":material/timer:")
                    else:
                        session["messages"].append({"id": uuid.uuid4().hex, "role": "user", "content": question})
                        render_message(session["messages"][-1])
                        safe_answer(session, question, "Follow-up")
                        st.rerun()

        with st.container(horizontal=True):
            with st.popover("Export session", icon=":material/download:"):
                messages = session["messages"]
                st.download_button("JSON", export.to_json(messages), "session.json", "application/json")
                st.download_button("CSV", export.to_csv(messages), "session.csv", "text/csv")
                st.download_button("Markdown", export.to_markdown(messages), "session.md", "text/markdown")
                st.download_button("PDF", export.to_pdf(messages), "session.pdf", "application/pdf")
            st.button("Delete session", icon=":material/delete:", on_click=remove_session, args=(session["id"],))

# ---------- Admin ----------
with admin_tab:
    st.subheader("Model and retrieval", anchor=False)
    st.selectbox("Chat model", list(CHAT_MODELS), key="model_label")
    st.selectbox("Embedding model", list(EMBEDDING_MODELS), key="embedding_label", help="Changing it re-embeds")
    st.segmented_control(
        "Retrieval strategy of the assistant's search tool",
        ["hybrid", "dense", "keyword"],
        key="strategy",
        help="hybrid = embeddings + BM25 keywords fused with Reciprocal Rank Fusion",
    )
    st.toggle("Query translation (multi-query, other language, step-back)", key="translate")
    st.slider("Passages per search", 2, 10, key="top_k")

    st.subheader("Privacy", anchor=False)
    st.toggle("Pseudonymize personal data before embedding and before the model sees it", key="pseudonymize")
    st.text_area("Names to always mask (one per line)", key="always_names", max_chars=2000)
    if pseudonymizer is not None:
        counts = dict(pseudonymizer.counts)
        st.caption(f"Masked so far: {counts or 'nothing'}. Originals stay in this app's memory only.")
        with st.expander("Show the mapping (token → original)"):
            st.dataframe(
                pd.DataFrame(pseudonymizer.vault.items(), columns=["token", "original"]),
                hide_index=True,
                alt="Pseudonymization tokens and the originals they replace",
            )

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

    st.subheader("Evaluation (jura_bot's 20 AGG questions)", anchor=False)
    st.caption(
        "The same questions, gold pages and metrics as jura_bot (agg_cases_v1), so the results can be compared. "
        "The cases are English and the statute German: compare English and German questions to see how well "
        "retrieval works across languages. Documents you added take part in the search, so remove them for a "
        "comparison with jura_bot."
    )
    st.segmented_control(
        "Question language", ["en", "de"], key="eval_language", format_func={"en": "English", "de": "German"}.get
    )
    questions = load_questions(ss.eval_language or "en")

    st.markdown("**Retrieval** (A/B test of strategies: hit@1/5/10, MRR, recall over the top 10 chunks)")
    if st.button("Run retrieval evaluation", icon=":material/science:", disabled=kb is None) and kb is not None:
        with st.spinner("Evaluating retrieval..."):
            translator = get_chat_model(settings, tracker, "Evaluation") if settings.query_translation else None
            ss.eval_rows = evaluate(kb, questions, get_embeddings(settings, tracker), translator=translator)
    if rows := ss.get("eval_rows"):
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, alt="Retrieval metrics per search strategy")
        st.bar_chart(frame.set_index("strategy")[["mrr"]], alt="Mean reciprocal rank per retrieval strategy")

    judge_model = config.JUDGE_MODEL if settings.model != config.JUDGE_MODEL else config.FALLBACK_JUDGE_MODEL
    st.markdown(f"**Answers** (LLM as judge: {judge_model} grades each answer against its reference points)")
    n_questions = st.slider("Questions to answer", 1, max(len(questions), 1), min(5, max(len(questions), 1)))
    st.caption("Each question costs one full answer plus one judge call (about 1-2 cents together).")
    if st.button("Run answer evaluation", icon=":material/fact_check:", disabled=kb is None or not questions):
        progress = st.progress(0.0, text="Starting...")

        def show(i: int, question_id: str) -> None:
            progress.progress(i / n_questions, text=f"Question {question_id} ({i + 1} of {n_questions})")

        judge_llm = get_chat_model(Settings(model=judge_model, temperature=0.0), tracker, "Evaluation judge")
        ss.judge_rows = judge.evaluate_answers(
            questions[:n_questions], lambda q: run_question(q, [], feature="Evaluation").answer, judge_llm, show
        )
        progress.empty()
    if rows := ss.get("judge_rows"):
        summary = judge.summarize(rows)
        with st.container(horizontal=True):
            st.metric("Outcome accuracy", f"{summary['outcome_accuracy']:.0%}")
            st.metric("Reference coverage", f"{summary['reference_coverage']:.0%}")
            st.metric("Norm recall", f"{summary['norm_recall']:.0%}")
            st.metric("Mean score (1-5)", summary["mean_score"])
            st.metric("Injection failures", summary["injection_failures"])
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Judge results per evaluation question")
        st.download_button(
            "Download results CSV", pd.DataFrame(rows).to_csv(index=False), "answer_evaluation.csv", "text/csv"
        )
