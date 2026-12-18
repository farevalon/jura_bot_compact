"""The evaluation harness: run the real pipeline (agent, tools, retrieval) without Streamlit.

The DeepEval and RAGAS tests in `tests/evals/` build on this module. It has no dependency on either library, so
it is unit-tested with fake models in the normal test suite. One `Sample` is one answered question with the
passages the agent retrieved for it, which the RAG metrics (faithfulness, context precision and recall) need.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from jura_bot_compact.chat.agent import run_agent
from jura_bot_compact.chat.tools import ToolContext
from jura_bot_compact.core import config, llm
from jura_bot_compact.core.config import JUDGE_MODEL, Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import dataset_version
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.embedding_cache import EmbeddingCache

OUTCOME_TEXT = {
    "claim_succeeds": "the claim succeeds",
    "claim_fails": "the claim fails",
    "partly": "the claim partly succeeds",
    "undecidable": "the outcome cannot be decided from the facts given",
}


@dataclass
class Sample:
    """One answered question: what the metrics need, and which configuration produced it."""

    id: str
    question: str
    answer: str
    contexts: list[str]  # texts of the passages the agent retrieved (and cited from)
    reference: str = ""  # the expected answer, written from jura_bot's reference points
    outcome: str = ""
    config: dict[str, str] = field(default_factory=dict)  # strategy, prompt, model
    seconds: float = 0.0
    tools: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {"tool", "args", "error"?} per call, in order


JUDGE_MAX_TOKENS = 4000  # RAGAS and DeepEval judges list every claim of an answer; 1,500 cut them off


def judge_settings(settings: Settings) -> Settings:
    """Settings for every judge (in the app and in tests/evals): another vendor than the chat model, temperature
    0, no reasoning, and room for the long statement lists the RAGAS and DeepEval judges write."""
    model = JUDGE_MODEL if settings.model != JUDGE_MODEL else config.FALLBACK_JUDGE_MODEL
    reasoning = False if model in config.REASONING_SWITCH_MODELS else None  # None: the parameter is not sent
    return replace(settings, model=model, temperature=0.0, max_tokens=JUDGE_MAX_TOKENS, reasoning=reasoning)


def reference_text(question: dict[str, Any]) -> str:
    """The expected answer as prose: the outcome and jura_bot's reference points, with their norms."""
    points = " ".join(question.get("reference", []))
    outcome = OUTCOME_TEXT.get(question.get("outcome", ""), "")
    return f"Expected result: {outcome}. {points}".strip() if outcome else points


def corpus_knowledge_base(settings: Settings, tracker: UsageTracker, chunking: str | None = None) -> kbm.KnowledgeBase:
    """jura_bot's corpus only (as every evaluation in the app), with the disk cache: usually no API call. A
    `chunking` variant (E5) splits the same documents differently; its new chunk texts are embedded once."""
    cache = EmbeddingCache(config.EMBEDDING_CACHE_DIR, settings.embedding_model)
    embed = llm.get_embeddings(settings, tracker).embed_documents
    return kbm.build_knowledge_base(embed, folders=(kbm.KNOWLEDGE_DIR,), cache=cache, chunking=chunking)


def answer_question(
    question: dict[str, Any],
    kb: kbm.KnowledgeBase,
    settings: Settings,
    tracker: UsageTracker,
    history: list[dict[str, Any]] | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> Sample:
    """Run the agent on one evaluation question, as the app does (Evaluation → RAG comparison).

    `history` holds earlier turns ({"role", "content"}) for multi-turn evaluations; `callbacks` are LangChain
    callback handlers, such as DeepEval's tracer, passed to every model and tool call.
    """
    started = time.monotonic()
    ctx = ToolContext(
        kb=kb,
        embeddings=llm.get_embeddings(settings, tracker),
        settings=settings,
        translator=llm.get_chat_model(settings, tracker, "Eval: query translation")
        if settings.query_translation and settings.rag
        else None,
    )
    chat = llm.get_chat_model(settings, tracker, "Eval: answer")
    today = date.fromisoformat(question["today"]) if question.get("today") else None  # the item's own date
    result = run_agent(
        question["question"], history or [], chat, ctx, prompt=settings.prompt, rag=settings.rag, callbacks=callbacks,
        today=today,
    )  # fmt: skip
    return Sample(
        id=question["id"],
        question=question["question"],
        answer=result.answer,
        contexts=[source["text"] for source in result.sources],
        reference=reference_text(question),
        outcome=question.get("outcome", ""),
        config={"strategy": settings.strategy, "prompt": settings.prompt, "model": settings.model},
        seconds=round(time.monotonic() - started, 1),
        tools=[step["tool"] for step in result.steps if "tool" in step],
        tool_calls=[
            {"tool": step["tool"], "args": step.get("args", {})} | ({"error": step["error"]} if "error" in step else {})
            for step in result.steps
            if "tool" in step
        ],
    )


def write_report(
    folder: Path,
    name: str,
    rows: list[dict[str, Any]],
    tracker: UsageTracker,
    thresholds: dict[str, float] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save a run's scores, pass thresholds and API usage as JSON (folder is gitignored); returns the file.

    Rows may carry the judges' `reasons` and the answer `texts` (`EVAL_SAVE_REASONS=0` drops both): they quote the
    evaluation answers, which come from the evaluation questions, never from users, and stay on this machine.
    `meta` adds run-level facts such as the judge model and the experiment's factor, so runs are only compared on
    equal terms.
    """
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"{name}_{stamp}.json"
    usage = {
        "calls": len(tracker.records),
        "input_tokens": sum(r.input_tokens for r in tracker.records),
        "output_tokens": sum(r.output_tokens for r in tracker.records),
        "cost": round(tracker.total_cost, 4),
    }
    if os.getenv("EVAL_SAVE_REASONS", "1") == "0":
        rows = [{k: v for k, v in row.items() if k not in ("reasons", "texts")} for row in rows]
    report = {
        "name": name,
        "dataset": dataset_version(),
        **(meta or {}),
        "usage": usage,
        "thresholds": thresholds or {},
        "rows": rows,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return path


def sample_texts(sample: Sample, limit: int = 20_000) -> dict[str, Any]:
    """The answer and its tool calls for a report's detail view and for re-judging a run without answering again
    (evaluation questions only, never user text). The limit is above the longest answers (about 6,000
    characters), so the conclusion and the Result line are kept."""
    return {"answer": sample.answer[:limit], "tool_calls": sample.tool_calls}


def sample_row(sample: Sample, scores: dict[str, float | None]) -> dict[str, Any]:
    """A report row: the configuration, the scores and the timing, without the long texts."""
    texts = ("question", "answer", "contexts", "reference", "tool_calls")  # tool_calls hold the search queries
    keep = {k: v for k, v in asdict(sample).items() if k not in texts}
    return {**keep, "contexts": len(sample.contexts), **scores}
