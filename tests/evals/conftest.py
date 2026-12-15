"""Fixtures of the LLM evaluation harness (DeepEval, RAGAS). Collected only with `--evals`; real API calls.

Run:  uv sync --group eval
      uv run --group eval python -m pytest tests/evals --evals [--eval-n 5] [--eval-prompts system,system_structured]

Every model call goes through the app's factories (`core.llm`), so the answers, the judges and their cost are
recorded by one UsageTracker; the cost is printed at the end and saved with the scores in evaluation/results/.
"""

from __future__ import annotations

import os

# Before DeepEval and RAGAS are imported: no telemetry, no upload of results (privacy).
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_IN", "NO")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")  # the app's config reads .env itself

from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("deepeval", reason="needs the eval dependency group: uv sync --group eval")
pytest.importorskip("ragas", reason="needs the eval dependency group: uv sync --group eval")

from deepeval.models import DeepEvalBaseLLM
from langchain_core.language_models import BaseChatModel

from jura_bot_compact.core import llm
from jura_bot_compact.core.config import ROOT, Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import load_questions
from jura_bot_compact.evaluation.harness import (
    Sample,
    answer_question,
    corpus_knowledge_base,
    judge_settings,
    write_report,
)
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.retrieval import knowledge_base as kbm

RESULTS_DIR = ROOT / "evaluation" / "results"
TRACKER = UsageTracker()  # one for the whole run, so the summary covers answers and judges


class OpenRouterJudge(DeepEvalBaseLLM):
    """DeepEval's judge interface around the app's LangChain chat model (OpenRouter, usage recorded).

    DeepEval asks for JSON in its prompts; returning the text lets it parse the JSON itself, which works with
    every model, also those without structured output.
    """

    def __init__(self, chat: BaseChatModel, name: str):
        self.chat, self.name = chat, name
        super().__init__(model=name)

    def load_model(self, *args: Any, **kwargs: Any) -> BaseChatModel:
        return self.chat

    def generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        return str(self.chat.invoke(prompt).content)

    async def a_generate(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        return str((await self.chat.ainvoke(prompt)).content)

    def get_model_name(self) -> str:
        return f"{self.name} via OpenRouter"


def option_list(config: pytest.Config, name: str) -> list[str]:
    return [item.strip() for item in config.getoption(name).split(",") if item.strip()]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize by question index, system prompt and retrieval strategy from the command line options."""
    config = metafunc.config
    if "question_index" in metafunc.fixturenames:
        metafunc.parametrize("question_index", range(max(1, min(20, config.getoption("--eval-n")))))
    if "prompt" in metafunc.fixturenames:
        metafunc.parametrize("prompt", option_list(config, "--eval-prompts"))
    if "strategy" in metafunc.fixturenames:
        metafunc.parametrize("strategy", option_list(config, "--eval-strategies"))


@pytest.fixture(scope="session")
def settings() -> Settings:
    base = Settings()
    if not base.api_key:
        pytest.skip("OPENROUTER_API_KEY is not set")
    return base


@pytest.fixture(scope="session")
def tracker() -> UsageTracker:
    return TRACKER


@pytest.fixture(scope="session")
def kb(settings: Settings, tracker: UsageTracker) -> kbm.KnowledgeBase:
    return corpus_knowledge_base(settings, tracker)


@pytest.fixture(scope="session")
def questions(request: pytest.FixtureRequest) -> list[dict[str, Any]]:
    return load_questions("en")[: max(1, min(20, request.config.getoption("--eval-n")))]


@pytest.fixture(scope="session")
def judge(settings: Settings, tracker: UsageTracker) -> OpenRouterJudge:
    """DeepEval's judge, with its own client: RAGAS runs its calls in an event loop that it closes afterwards,
    and a client shared with it would fail in DeepEval with "Event loop is closed"."""
    chat = llm.get_chat_model(judge_settings(settings), tracker, "Eval: DeepEval judge")
    return OpenRouterJudge(chat, judge_settings(settings).model)


@pytest.fixture(scope="session")
def answers(settings, kb, questions, tracker):
    """answers(strategy, prompt) -> one Sample per question, computed once per configuration, 4 at a time."""
    cache: dict[tuple[str, str], list[Sample]] = {}

    def get(strategy: str = "hybrid", prompt: str = "system") -> list[Sample]:
        key = (strategy, prompt)
        if key not in cache:
            run = replace(settings, strategy=strategy, system_prompt=prompt)
            tasks = [(q["id"], lambda q=q: answer_question(q, kb, run, tracker)) for q in questions]
            cache[key] = run_parallel(tasks)
        return cache[key]

    return get


@pytest.fixture(scope="session")
def report(tracker):
    """report(name) -> a list to append result rows to; each list is saved once, at the end of the run."""
    reports: dict[str, list[dict[str, Any]]] = {}
    yield lambda name: reports.setdefault(name, [])
    for name, rows in reports.items():
        if rows:
            write_report(RESULTS_DIR, name, rows, tracker)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if TRACKER.records:
        terminalreporter.write_sep("-", "LLM evaluation usage")
        terminalreporter.write_line(
            f"{len(TRACKER.records)} API calls, ${TRACKER.total_cost:.4f} (answers, judges and embeddings; "
            f"reports in {RESULTS_DIR.relative_to(ROOT)})"
        )
