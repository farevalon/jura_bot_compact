"""Shared fakes: no network and no API key needed."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from jura_bot_compact.core.config import KNOWLEDGE_DIR, Settings
from jura_bot_compact.retrieval.knowledge_base import build_knowledge_base, tokenize


def pytest_addoption(parser: pytest.Parser) -> None:
    """Options of the LLM evaluation harness in tests/evals/ (real API calls; see docs/development.md)."""
    group = parser.getgroup("evals", "LLM evaluation (DeepEval, RAGAS); calls the API and costs money")
    group.addoption(
        "--evals", action="store_true", help="run tests/evals (needs OPENROUTER_API_KEY, `uv sync --group eval`)"
    )
    group.addoption("--eval-n", type=int, default=5, help="questions per configuration (1-20, default 5)")
    group.addoption("--eval-prompts", default="system,system_structured", help="system prompts to compare")
    group.addoption("--eval-strategies", default="hybrid,dense,keyword", help="retrieval strategies for RAGAS")
    group.addoption(
        "--eval-dataset",
        default="curated",
        choices=("curated", "synthetic", "statutes", "all"),
        help="goldens for the RAG suites: curated (.dataset.json), synthetic (synthetic_dataset.json, from case "
        "notes), statutes (synthetic_statutes.json) or all",
    )
    group.addoption(
        "--eval-questions",
        default="en",
        choices=("en", "de", "de_native"),
        help="questions for the regression and agent suites: jura_bot's (en, de) or the native German drafts",
    )
    group.addoption(
        "--eval-judge", default="", help="judge model for DeepEval (OpenRouter id); default: the app's judge"
    )
    group.addoption("--repeats", type=int, default=2, help="answers per case and condition in the experiments")
    group.addoption(
        "--eval-models",
        default="anthropic/claude-haiku-5.5,google/gemini-3.1-flash-lite,mistralai/mistral-large-4-0,"
        "deepseek/deepseek-v4.1-flash",
        help="chat models for the model comparison (the first is the reference)",
    )
    group.addoption(
        "--embedding-models",
        default="openai/text-embedding-3-small,qwen/qwen3-embedding-8b",
        help="embedding models for E4 (OpenRouter ids; the first is the reference, add a third to compare more)",
    )
    group.addoption("--chunkings", default="current,small,large,section,page", help="E5 variants of config.CHUNKINGS")
    group.addoption(
        "--with-answers",
        action="store_true",
        help="E4/E5 stage 2: answer and judge with the variants that passed the retrieval stage (costs more)",
    )
    group.addoption(
        "--compare-baseline",
        action="store_true",
        help="compare the experiment with its frozen baseline run (evaluation/results/baseline.json)",
    )
    group.addoption("--freeze-baseline", action="store_true", help="record this run as the experiment's baseline")
    group.addoption(
        "--max-cost", type=float, default=0.0, help="stop starting evaluation tasks once the run has spent this (USD)"
    )
    group.addoption(
        "--eval-scorers",
        default="ragas,deepeval,verdicts,judge",
        help="E3 scorers: ragas, deepeval (incl. GEval), verdicts (RAGAS DiscreteMetric), judge (answer quality)",
    )


def pytest_ignore_collect(collection_path, config: pytest.Config) -> bool | None:
    """tests/evals/ is collected only with --evals, so the normal suite never imports DeepEval or RAGAS."""
    if "evals" in collection_path.parts and not config.getoption("--evals"):
        return True
    return None


DIM = 256


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing vectors: texts sharing words are similar."""

    def __init__(self) -> None:
        self.calls = 0

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in tokenize(text):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeToolModel(FakeMessagesListChatModel):
    """Fake chat model that accepts bind_tools and replays the given messages in order."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeToolModel:  # type: ignore[override]
        return self


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class NoPool:
    """Stands in for the production evaluation's thread pool: records the tasks instead of running them, so a test
    never calls a model in the background (which would also take the fake models' scripted replies)."""

    def __init__(self) -> None:
        self.tasks: list[tuple[Any, ...]] = []

    def submit(self, *args: Any, **kwargs: Any) -> None:
        self.tasks.append(args)


@pytest.fixture(autouse=True)
def production_sandbox(request, monkeypatch, tmp_path_factory) -> NoPool | None:
    """Production evaluation writes to temporary folders and starts no background task (not for --evals)."""
    if request.config.getoption("--evals"):
        return None
    from jura_bot_compact.core import config
    from jura_bot_compact.evaluation import production

    folder = tmp_path_factory.mktemp("production")
    monkeypatch.setattr(config, "MONITOR_DIR", folder / "monitor")
    monkeypatch.setattr(config, "PRODUCTION_DIR", folder / "production")
    monkeypatch.setattr(config, "EVAL_RESULTS_DIR", folder / "results")
    monkeypatch.setattr(config, "BASELINE_DIR", folder / "baselines")  # never the committed baselines
    pool = NoPool()
    monkeypatch.setattr(production, "POOL", pool)
    return pool


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture(scope="session")
def kb():
    """The shipped corpus (101 documents), built once per test run; tests must not modify it."""
    return build_knowledge_base(FakeEmbeddings().embed_documents, folders=(KNOWLEDGE_DIR,))


@pytest.fixture
def settings() -> Settings:
    return Settings(query_translation=False)
