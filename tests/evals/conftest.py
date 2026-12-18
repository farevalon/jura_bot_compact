"""Fixtures of the LLM evaluation harness (DeepEval, RAGAS). Collected only with `--evals`; real API calls.

Run:  uv sync --group eval
      deepeval test run tests/evals --evals [--eval-n 5] [--eval-prompts system,system_structured]
      (with DEEPEVAL_TELEMETRY_OPT_OUT=YES in the environment or .env: `deepeval` imports itself before this file)

The DeepEval tests are traced: DeepEval's LangChain integration (CallbackHandler) records every model and tool
call of the agent as a span, grouped into one trace per answer by `run_traced`; `assert_test(golden=...)`
scores that trace. RAGAS (test_rag_ragas.py) runs on untraced answers.

Every model call goes through the app's factories (`core.llm`), so the answers, the judges and their cost are
recorded by one UsageTracker; the cost is printed at the end and saved with the scores in evaluation/results/.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

# Before DeepEval and RAGAS are imported: no telemetry, no upload of results (privacy).
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_IN", "NO")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")  # the app's config reads .env itself
os.environ.pop("CONFIDENT_API_KEY", None)  # no Confident AI: without a key DeepEval exports no traces or runs

from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("deepeval", reason="needs the eval dependency group: uv sync --group eval")
pytest.importorskip("ragas", reason="needs the eval dependency group: uv sync --group eval")

import hashlib
import re
import sys

from deepeval.integrations.langchain import CallbackHandler
from deepeval.models import DeepEvalBaseLLM
from deepeval.tracing import observe, update_current_trace
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel
from ragas.llms import InstructorBaseRagasLLM

from jura_bot_compact.core import diagnostics, live, llm
from jura_bot_compact.core.config import ROOT, Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import baseline, dataset_version, load_questions, thresholds
from jura_bot_compact.evaluation import judge as judge_module
from jura_bot_compact.evaluation.experiments import compare_with_baseline
from jura_bot_compact.evaluation.harness import (
    Sample,
    answer_question,
    corpus_knowledge_base,
    judge_settings,
    write_report,
)
from jura_bot_compact.evaluation.judge import Checkpoints, run_parallel, set_checkpoints, set_cost_cap, structured_reply
from jura_bot_compact.retrieval import knowledge_base as kbm

RESULTS_DIR = ROOT / "evaluation" / "results"
TRACKER = UsageTracker()  # one for the whole run, so the summary covers answers and judges
SUMMARIES: dict[str, list[dict[str, Any]]] = {}  # report name -> means per system prompt, printed at the end
EXPERIMENTS: dict[str, list[dict[str, Any]] | str] = {}  # experiment -> ablation table (and baseline comparison)


class OpenRouterJudge(DeepEvalBaseLLM):
    """DeepEval's judge interface around the app's LangChain chat model (OpenRouter, usage recorded).

    DeepEval asks for JSON in its prompts and passes the expected schema. The reply is validated against it,
    with one retry when it is not valid JSON (the cheaper judges sometimes add text or stop early; without the
    retry 12 of 130 tests of the 2026-12-17 run failed on the judge). Without a schema the text is returned.
    """

    def __init__(self, chat: BaseChatModel, name: str):
        self.chat, self.name = chat, name
        super().__init__(model=name)

    def load_model(self, *args: Any, **kwargs: Any) -> BaseChatModel:
        return self.chat

    def _ask(self, prompt: str) -> str:
        return str(self.chat.invoke(prompt).content)

    def generate(self, prompt: str, *args: Any, schema: type[BaseModel] | None = None, **kwargs: Any) -> Any:
        if schema is None:
            return self._ask(prompt)
        return structured_reply(self._ask, prompt, schema) or self._ask(prompt)  # last resort: DeepEval parses

    async def a_generate(self, prompt: str, *args: Any, schema: type[BaseModel] | None = None, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema=schema)

    def get_model_name(self) -> str:
        return f"{self.name} via OpenRouter"


class RagasJudge(InstructorBaseRagasLLM):
    """RAGAS's LLM interface for the new-style metrics (DiscreteMetric) around the app's LangChain chat model.

    RAGAS would otherwise build its own OpenAI client (`llm_factory`), outside core.llm, so its calls would not
    be costed. The response model's JSON schema goes with the prompt; the reply is parsed and validated, with
    one retry when it is not valid JSON.
    """

    def __init__(self, chat: BaseChatModel):
        self.chat = chat

    def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        schema = json.dumps(response_model.model_json_schema())
        request = f"{prompt}\n\nReply with one JSON object only, matching this JSON schema:\n{schema}"
        result = structured_reply(lambda text: str(self.chat.invoke(text).content), request, response_model)
        if result is None:
            raise ValueError(f"the judge returned no valid {response_model.__name__} in two attempts")
        return result

    async def agenerate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        return await asyncio.to_thread(self.generate, prompt, response_model)


def option_list(config: pytest.Config, name: str) -> list[str]:
    return [item.strip() for item in config.getoption(name).split(",") if item.strip()]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize by question index, system prompt and retrieval strategy from the command line options."""
    config = metafunc.config
    if "question_index" in metafunc.fixturenames:
        metafunc.parametrize("question_index", range(question_count(config)))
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


@pytest.fixture(scope="session", autouse=True)
def live_progress(request: pytest.FixtureRequest):
    """Record each finished task to `evaluation/results/live/`, so the app's live dashboard can follow the run."""
    files = sorted({Path(str(item.fspath)).stem.removeprefix("test_") for item in request.session.items})
    live.start_run(RESULTS_DIR, "+".join(files)[:80] or "evals", lambda: (len(TRACKER.records), TRACKER.total_cost))
    set_cost_cap(lambda: TRACKER.total_cost, request.config.getoption("--max-cost"))
    # The same command (files and options, without --max-cost) resumes a run that stopped early.
    command = " ".join(sys.argv[1:])
    command = re.sub(r"--max-cost[= ]\S+", "", command).split()
    key = hashlib.sha256(json.dumps([files, command, dataset_version()]).encode()).hexdigest()[:12]
    store = Checkpoints(RESULTS_DIR / "checkpoints" / key)
    set_checkpoints(store)
    yield
    set_checkpoints(None)
    set_cost_cap(None)
    if store.resumed:
        print(f"\nResumed {store.resumed} finished tasks from {store.folder}")
    store.finish()
    live.finish_run()


@pytest.fixture(scope="session")
def kb(settings: Settings, tracker: UsageTracker) -> kbm.KnowledgeBase:
    return corpus_knowledge_base(settings, tracker)


@pytest.fixture(scope="session")
def questions(request: pytest.FixtureRequest) -> list[dict[str, Any]]:
    return load_questions(request.config.getoption("--eval-questions"))[: question_count(request.config)]


def question_count(config: pytest.Config) -> int:
    """--eval-n, at least 1 and at most the size of the chosen question set (--eval-questions)."""
    available = len(load_questions(config.getoption("--eval-questions"))) or 1
    return max(1, min(available, config.getoption("--eval-n")))


@pytest.fixture(scope="session")
def judge(settings: Settings, tracker: UsageTracker, request: pytest.FixtureRequest) -> OpenRouterJudge:
    """DeepEval's judge, with its own client: RAGAS runs its calls in an event loop that it closes afterwards,
    and a client shared with it would fail in DeepEval with "Event loop is closed". `--eval-judge` picks the
    model; the default is the app's judge (another vendor than the chat model)."""
    judged = judge_settings(settings)
    if model := request.config.getoption("--eval-judge"):
        judged = replace(judged, model=model)
    chat = llm.get_chat_model(judged, tracker, "Eval: DeepEval judge")
    return OpenRouterJudge(chat, judged.model)


@pytest.fixture(scope="session")
def ragas_judge(settings: Settings, tracker: UsageTracker, request: pytest.FixtureRequest) -> RagasJudge:
    """The judge of the RAGAS DiscreteMetrics: same model choice as `judge` (`--eval-judge` or the app's)."""
    judged = judge_settings(settings)
    if model := request.config.getoption("--eval-judge"):
        judged = replace(judged, model=model)
    return RagasJudge(llm.get_chat_model(judged, tracker, "Eval: RAGAS DiscreteMetric judge"))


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
def run_traced(kb, tracker):
    """run_traced(question, settings, base=None, history=None) -> Sample, as one DeepEval trace.

    The `@observe` root span groups the agent's several model and tool calls (spans from DeepEval's LangChain
    CallbackHandler) into one trace; the trace gets the question, the answer and the retrieved passages, which
    the trace-level metrics (faithfulness, task completion, ...) read.
    """

    @observe(type="agent", name="jura_bot")
    def run(question: dict[str, Any], settings: Settings, base=None, history=None) -> Sample:
        sample = answer_question(
            question, base or kb, settings, tracker, history=history, callbacks=[CallbackHandler()]
        )
        update_current_trace(
            input=question["question"], output=sample.answer, retrieval_context=sample.contexts or None
        )
        return sample

    return run


@pytest.fixture(scope="session")
def report(tracker):
    """report(name) -> a list to append result rows to; each list is saved once, at the end of the run."""
    reports: dict[str, list[dict[str, Any]]] = {}
    yield lambda name: reports.setdefault(name, [])
    for name, rows in reports.items():
        if rows:
            write_report(RESULTS_DIR, name, rows, tracker, thresholds.for_columns(rows))
            SUMMARIES[name] = summarize_by_prompt(rows)


@pytest.fixture(scope="session")
def experiment(tracker, judge, request):
    """experiment(name, factor, metrics) -> the list to append the experiment's rows to.

    At the end of the run the rows are saved with the judge, the factor and the number of repeats (so runs are
    compared on equal terms only), the ablation table is printed, and with `--compare-baseline` the run is
    paired with the experiment's frozen baseline; `--freeze-baseline` then makes this run the new baseline.
    """
    runs: dict[str, dict[str, Any]] = {}

    def get(name: str, factor: str, metrics: list[str]) -> list[dict[str, Any]]:
        return runs.setdefault(name, {"factor": factor, "metrics": metrics, "rows": []})["rows"]

    yield get
    config = request.config
    for name, run in runs.items():
        rows = run["rows"]
        if not rows:
            continue
        meta = {
            "experiment": name,
            "factor": run["factor"],
            "judge": judge.name,
            "repeats": config.getoption("--repeats"),
            "scorers": option_list(config, "--eval-scorers"),
            "max_cost": config.getoption("--max-cost") or None,
            # tasks loaded from a stopped run: their cost is in that run's usage, not in this file's
            "resumed_tasks": judge_module._STORE.resumed if judge_module._STORE else 0,
        }
        path = write_report(RESULTS_DIR, name, rows, tracker, thresholds.for_columns(rows), meta)
        EXPERIMENTS[name] = diagnostics.ablation_table(rows, run["metrics"])
        if config.getoption("--compare-baseline"):
            base_rows, why = baseline.baseline_rows(RESULTS_DIR, name, dataset_version(), judge.name)
            EXPERIMENTS[f"{name} vs baseline"] = why or compare_with_baseline(rows, base_rows, run["metrics"])
        if config.getoption("--freeze-baseline"):
            baseline.freeze(RESULTS_DIR, name, path)
            baseline.publish(RESULTS_DIR, name)  # scores only, to commit (evaluation/baselines/)


def summarize_by_prompt(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per system prompt: the number of answers and the mean of every numeric or yes/no column (pass rates)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row.get("config", {}).get("prompt", "-"), []).append(row)
    summary = []
    for prompt, group in groups.items():
        columns = {k for row in group for k, v in row.items() if isinstance(v, int | float) and k != "seconds"}
        means = {}
        for column in sorted(columns):
            values = [float(row[column]) for row in group if isinstance(row.get(column), int | float)]
            means[column] = round(sum(values) / len(values), 3) if values else None
        summary.append({"prompt": prompt, "answers": len(group), **means})
    return summary


def pytest_terminal_summary(terminalreporter: Any) -> None:
    for name, table in EXPERIMENTS.items():
        terminalreporter.write_sep("-", f"{name}: mean ± SD per condition, paired delta [95% interval]")
        if isinstance(table, str):
            terminalreporter.write_line(table)
            continue
        for row in table:
            delta = "" if row.get("delta") is None else f"  delta {row['delta']:+.3f} [{row['low']}, {row['high']}]"
            verdict = f"  {row['verdict']}" if "verdict" in row else ("  *" if row.get("significant") else "")
            mean = f"{row['mean']:.3f} ± {row['sd']:.3f}" if "mean" in row else ""
            terminalreporter.write_line(f"{row['condition']:<40} {row['metric']:<32} {mean}{delta}{verdict}")
    for name, summary in SUMMARIES.items():
        terminalreporter.write_sep("-", f"{name}: means per system prompt")
        for row in summary:
            terminalreporter.write_line(json.dumps(row, ensure_ascii=False))
    if TRACKER.records:
        terminalreporter.write_sep("-", "LLM evaluation usage")
        terminalreporter.write_line(
            f"{len(TRACKER.records)} API calls, ${TRACKER.total_cost:.4f} (answers, judges and embeddings; "
            f"reports in {RESULTS_DIR.relative_to(ROOT)})"
        )
