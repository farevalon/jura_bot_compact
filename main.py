"""Jura Bot Compact, the Streamlit entry point: `uv run streamlit run main.py`.

Two tabs: Chat (questions, answers, tool calls, sources, export) and Admin (settings, privacy, knowledge base,
usage and cost, retrieval evaluation). Business logic lives in src/jura_bot_compact; this file only wires the UI.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from jura_bot_compact.chat.agent import AgentResult, run_agent
from jura_bot_compact.chat.safety import RateLimiter, validate_question, validate_upload
from jura_bot_compact.chat.tools import ToolContext
from jura_bot_compact.core import config
from jura_bot_compact.core.config import CHAT_MODELS, DOC_TYPES, EMBEDDING_MODELS, Settings
from jura_bot_compact.core.llm import get_chat_model, get_embeddings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import judge, load_questions
from jura_bot_compact.evaluation.retrieval import evaluate
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.ui import export
from jura_bot_compact.ui.views import render_message

st.set_page_config(page_title="Jura Bot Compact", page_icon=":material/gavel:")

config.LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(  # logs carry ids, tool names, counts and timings, never question or document text
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.FileHandler(config.LOG_DIR / "app.log", encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("jura_bot_compact.app")

SUGGESTIONS = {
    ":material/work: Age limit in a job ad": "A job ad asked for applicants 'between 25 and 35'. I am 52 and was "
    "rejected on 2026-03-02. Is this discrimination, how much compensation is possible with a salary of 4,000 "
    "euros, and until when must I claim?",
    ":material/home: Flat refused because of origin": "Darf ein Vermieter Wohnungsbewerber wegen ihrer ethnischen "
    "Herkunft ablehnen? Welche Ansprüche habe ich?",
    ":material/gavel: Burden of proof": "Who has to prove what in a discrimination case under the AGG?",
    ":material/folder_open: What documents do you have?": "Which documents are in the knowledge base?",
}
HELP = """
**What it does.** Jura Bot assesses discrimination cases under the German General Act on Equal Treatment
(AGG). It searches the official German AGG text and 100 fictitious case notes of an anti-discrimination advice
centre (in English), and cites them as [1], [2], ...

**Tools it can call:** document search (hybrid, with query translation), a deadline calculator (e.g. the
two-month period of § 15 (4) AGG), a compensation frame under § 15 (2) AGG and a list of documents. Open
*Used N tool calls* under an answer to see each step, the query variants and the ranking.

**Tips.** Describe the situation: what happened, which characteristic (age, sex, origin, religion, disability,
sexual identity), when you were rejected or learned of it, and your salary for compensation questions.
Ask in German or English. Answers are AI-generated research support, not legal advice; the Federal
Anti-Discrimination Agency (Antidiskriminierungsstelle des Bundes) offers free counselling.
"""


# ---------- shared state (single user) ----------
@st.cache_resource
def app_state() -> tuple[UsageTracker, RateLimiter]:
    return UsageTracker(), RateLimiter(*config.RATE_LIMIT)


@st.cache_resource(show_spinner="Building the knowledge base: embedding the documents...")
def load_knowledge_base(
    embedding_model: str, pseudonymize: bool, always: tuple[str, ...], files: tuple, _tracker: UsageTracker
) -> tuple[kbm.KnowledgeBase, Pseudonymizer | None]:
    """Rebuilt automatically when a file in knowledge/ changes (`files` is the folder fingerprint)."""
    embeddings = get_embeddings(Settings(embedding_model=embedding_model), _tracker)
    pseudonymizer = Pseudonymizer(always) if pseudonymize else None
    kb = kbm.build_knowledge_base(embeddings.embed_documents, pseudonymizer=pseudonymizer)
    log.info("knowledge base built files=%d chunks=%d", len(files), len(kb.chunks))
    return kb, pseudonymizer


DEFAULTS: dict[str, Any] = {
    "messages": [],
    "model_label": next(iter(CHAT_MODELS)),
    "embedding_label": next(iter(EMBEDDING_MODELS)),
    "strategy": "hybrid",
    "translate": True,
    "top_k": 5,
    "pseudonymize": True,
    "always_names": "",
    "eval_language": "en",
}
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)
ss = st.session_state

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
            settings.embedding_model, settings.pseudonymize, always, kbm.fingerprint(), tracker
        )
    except Exception as exc:  # boundary: show the problem instead of crashing the app
        kb_error = f"Could not build the knowledge base: {exc}"


def run_question(
    question: str, history: list[dict[str, Any]], on_event: Any = lambda _m: None, feature: str = "Chat"
) -> AgentResult:
    """Pseudonymize (if enabled), run the agent, and re-identify the answer and sources for display."""
    assert kb is not None
    mask = pseudonymizer.pseudonymize if pseudonymizer else (lambda text: text)
    unmask = pseudonymizer.reidentify if pseudonymizer else (lambda text: text)
    ctx = ToolContext(
        kb=kb,
        embeddings=get_embeddings(settings, tracker),
        settings=settings,
        translator=get_chat_model(settings, tracker, "Query translation") if settings.query_translation else None,
    )
    masked_history = [{"role": m["role"], "content": mask(m["content"])} for m in history]
    result = run_agent(mask(question), masked_history, get_chat_model(settings, tracker, feature), ctx, on_event)
    result.answer = unmask(result.answer)
    result.sources = [{**s, "text": unmask(s["text"])} for s in result.sources]
    return result


def answer(question: str) -> dict[str, Any]:
    """Answer in the chat with live progress and return the assistant message for the history."""
    with st.status(":shimmer[Working on it]", type="compact") as status:
        result = run_question(question, ss.messages[:-1], on_event=status.write)
        status.update(label=f"Done in {result.seconds} s", state="complete")
    sources = result.sources
    log.info("answered tools=%d sources=%d seconds=%.1f", len(result.steps), len(sources), result.seconds)
    return {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": result.answer,
        "steps": result.steps,
        "sources": sources,
        "seconds": result.seconds,
    }


chat_tab, admin_tab = st.tabs([":material/chat: Chat", ":material/settings: Admin"])

# ---------- Chat ----------
with chat_tab:
    st.title(":material/gavel: Jura Bot Compact", anchor=False)
    st.caption("Anti-discrimination law assistant (AGG). Answers are AI-generated and not legal advice.")
    with st.expander(":material/help: How to use Jura Bot"):
        st.markdown(HELP)
    if not settings.api_key:
        st.error("OPENROUTER_API_KEY is not set. Add it to `.env` (or the host's environment).")
    if kb_error:
        st.error(kb_error)

    for msg in ss.messages:
        render_message(msg)

    prompt = None
    if not ss.messages:
        picked = st.pills("Try asking", list(SUGGESTIONS), key="suggestion")
        prompt = SUGGESTIONS[picked] if picked else None
    typed = st.chat_input(
        "Describe a situation or ask about the AGG",
        max_chars=config.MAX_QUESTION_CHARS,
        disabled=kb is None,
        key="chat_input",
    )
    prompt = typed or prompt

    if prompt and kb is not None:
        question, error = validate_question(prompt)
        if error:
            st.warning(error, icon=":material/block:")
        elif not limiter.allow():
            st.warning("Too many questions in the last hour. Please wait a little.", icon=":material/timer:")
        else:
            ss.messages.append({"id": uuid.uuid4().hex, "role": "user", "content": question})
            render_message(ss.messages[-1])
            with st.chat_message("assistant"):
                try:
                    ss.messages.append(answer(question))
                except Exception as exc:  # boundary: API, network or provider errors become a message
                    log.warning("answer failed: %s", type(exc).__name__)
                    ss.messages.append(
                        {"id": uuid.uuid4().hex, "role": "assistant", "content": f"Sorry, something went wrong: {exc}"}
                    )
            ss.pop("suggestion", None)
            st.rerun()

    if ss.messages:
        with st.container(horizontal=True):
            with st.popover("Export conversation", icon=":material/download:"):
                st.download_button("JSON", export.to_json(ss.messages), "conversation.json", "application/json")
                st.download_button("CSV", export.to_csv(ss.messages), "conversation.csv", "text/csv")
                st.download_button("Markdown", export.to_markdown(ss.messages), "conversation.md", "text/markdown")
                st.download_button("PDF", export.to_pdf(ss.messages), "conversation.pdf", "application/pdf")
            if st.button("Clear chat", icon=":material/delete:"):
                ss.messages = []
                st.rerun()

# ---------- Admin ----------
with admin_tab:
    st.subheader("Model and retrieval", anchor=False)
    st.selectbox("Chat model", list(CHAT_MODELS), key="model_label")
    st.selectbox("Embedding model", list(EMBEDDING_MODELS), key="embedding_label", help="Changing it re-embeds")
    st.segmented_control(
        "Retrieval strategy",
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
            st.dataframe(pd.DataFrame(pseudonymizer.vault.items(), columns=["token", "original"]), hide_index=True)

    st.subheader("Knowledge base", anchor=False)
    if kb is not None:
        st.dataframe(pd.DataFrame(kb.sources), hide_index=True)
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add PDF or TXT documents (max 5 MB each)",
            type=list(config.UPLOAD_TYPES),
            accept_multiple_files=True,
            max_upload_size=5,
        )
        doc_type = st.selectbox("Document type", DOC_TYPES)
        if st.form_submit_button("Add to knowledge base", icon=":material/upload:") and files:
            for f in files:
                if problem := validate_upload(f.name, f.size):
                    st.error(problem)
                else:
                    kbm.save_upload(f.name, f.getvalue(), doc_type)
                    st.success(f"Added {f.name}. The knowledge base updates automatically.")

    st.subheader("Usage and cost", anchor=False)
    cols = st.columns(3)
    cols[0].metric("API calls", len(tracker.records))
    cols[1].metric("Tokens", f"{tracker.total_tokens:,}")
    cols[2].metric("Cost (USD)", f"{tracker.total_cost:.4f}")
    if tracker.records:
        usage = pd.DataFrame(tracker.rows())
        st.bar_chart(usage.groupby("feature")["cost"].sum(), alt="Cost per feature in US dollars")
        st.dataframe(usage, hide_index=True)
        st.download_button("Download usage CSV", usage.to_csv(index=False), "usage.csv", "text/csv")

    st.subheader("Evaluation (jura_bot's 20 AGG questions)", anchor=False)
    st.caption(
        "The same questions, gold pages and metrics as jura_bot (agg_cases_v1), so the results can be compared. "
        "The cases are English and the statute German: compare English and German questions to see how well "
        "retrieval works across languages."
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
        st.dataframe(frame, hide_index=True)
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
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.download_button(
            "Download results CSV", pd.DataFrame(rows).to_csv(index=False), "answer_evaluation.csv", "text/csv"
        )
