"""E4 embedding model and E5 chunking: the same 20 curated questions on jura_bot's corpus, one factor changed.

Two stages, cheap first:
1. Retrieval (always): hit@1/5/10, MRR, recall@10 against the gold pages, and the context metrics of RAGAS
   (context precision with reference, context recall) and DeepEval (contextual precision, recall) on the
   retrieved passages against the golden's expected answer. No answers are generated: embedding calls cost
   little, the context judges a few cents. Query translation is on, as in the app, but each question is
   translated once and the same variants are used for every condition, so only the factor differs.
2. Answers (`--with-answers`): the reference and at most two variants (`selected_variants`: not significantly
   worse in context recall, better in hit@5 or context precision, largest context recall gain first) answer
   every question (`--repeats` times) with the chat model fixed; scored by the answer-quality judge and
   faithfulness (RAGAS and DeepEval). A variant that does not improve the passages is unlikely to improve the
   answers, so it is not paid for.

E4 changes `embedding_model` (`--embedding-models`, the first is the reference); E5 changes the splitting of the
same documents (`--chunkings`, variants in `config.CHUNKINGS`, reference "current"). Every new chunk text is
embedded once (the cache key is the text). The documents never change: only jura_bot's corpus is searched.

    uv run --group eval python -m pytest tests/evals/test_retrieval_variants.py --evals [--with-answers]
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

from jura_bot_compact.core import diagnostics, llm
from jura_bot_compact.core.config import Settings
from jura_bot_compact.evaluation import load_questions, rubric
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS
from jura_bot_compact.evaluation.harness import (
    answer_question,
    corpus_knowledge_base,
    judge_settings,
    sample_row,
    sample_texts,
)
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.evaluation.retrieval import question_rows
from jura_bot_compact.retrieval.search import translate_query
from tests.evals.conftest import option_list

HERE = Path(__file__).parent
TOP_K = 10
RETRIEVAL_METRICS = [
    "hit@1",
    "hit@5",
    "hit@10",
    "mrr",
    f"recall@{TOP_K}",
    "ragas:llm_context_precision_with_reference",
    "ragas:context_recall",
    "deepeval:Contextual Precision",
    "deepeval:Contextual Recall",
]
ANSWER_METRICS = [*QUALITY_METRICS, "ragas:faithfulness", "deepeval:Faithfulness"]
FILTER_METRIC = "ragas:context_recall"  # stage 2 skips variants significantly worse than the reference here
GAIN_METRICS = ["hit@5", "ragas:llm_context_precision_with_reference"]  # and those better on neither
MAX_ANSWERED = 2  # at most this many variants besides the reference get the answer stage (cost)
VARIANTS = {"embedding_model": "--embedding-models", "chunking": "--chunkings"}


def cases() -> list[dict[str, Any]]:
    """The 20 English questions with their gold pages and the curated golden's expected answer."""
    goldens = json.loads((HERE / ".dataset.json").read_text(encoding="utf-8"))
    expected = {g["additional_metadata"]["id"]: g["expected_output"] for g in goldens}
    return [q | {"expected": expected[q["id"]]} for q in load_questions("en") if q["id"] in expected and q["gold"]]


def variant(experiment: str, value: str, settings: Settings) -> tuple[Settings, str | None]:
    """The settings and the chunking of one condition."""
    if experiment == "embedding_model":
        return replace(settings, embedding_model=value), None
    return settings, value


def ragas_columns(items: list[dict[str, Any]], metrics: list[Any], settings: Settings, tracker) -> list[dict]:
    """RAGAS scores per item ({question, contexts, expected, answer?}); None where an item has no passages."""
    names = [m.name for m in metrics]
    result: list[dict[str, Any]] = [dict.fromkeys(f"ragas:{n}" for n in names) for _ in items]
    scored = [i for i, item in enumerate(items) if item["contexts"]]
    if not scored:
        return result
    chat = llm.get_chat_model(judge_settings(settings), tracker, "Eval: RAGAS judge")
    samples = [
        SingleTurnSample(
            user_input=items[i]["question"],
            retrieved_contexts=items[i]["contexts"],
            reference=items[i]["expected"],
            **({"response": items[i]["answer"]} if "answer" in items[i] else {}),
        )
        for i in scored
    ]
    frame = evaluate(
        EvaluationDataset(samples=samples),
        metrics=metrics,
        llm=LangchainLLMWrapper(chat),
        run_config=RunConfig(max_workers=4, timeout=180),
        show_progress=False,
    ).to_pandas()
    for i, (_, row) in zip(scored, frame.iterrows(), strict=True):
        result[i] = {f"ragas:{n}": None if math.isnan(row[n]) else round(float(row[n]), 3) for n in names}
    return result


def deepeval_columns(case: LLMTestCase, metrics: list[Any]) -> tuple[dict[str, Any], dict[str, str]]:
    scores: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    for metric in metrics:
        name = f"deepeval:{metric.__name__}"
        try:
            metric.measure(case)
            scores[name] = None if metric.score is None else round(metric.score, 3)
            reasons[name] = (metric.reason or "")[:300]
        except Exception as exc:  # boundary: a failed judge call is a missing score, not 0
            scores[name], reasons[name] = None, f"judge error: {exc}"[:300]
    return scores, reasons


def translations(questions: list[dict[str, Any]], settings: Settings, tracker) -> dict[str, str]:
    """Each question's query variants, written once, as the reply text the search's translator returns."""
    if not settings.query_translation:
        return {}
    model = llm.get_chat_model(settings, tracker, "Eval: query translation")
    variants = run_parallel([(q["id"], lambda q=q: translate_query(q["question"], model)) for q in questions])
    return {q["id"]: "\n".join(v[1:]) for q, v in zip(questions, variants, strict=True)}


def retrieval_stage(experiment: str, values: list[str], settings, tracker, judge) -> tuple[list[dict], dict]:
    questions = cases()
    replies = translations(questions, settings, tracker)
    rows, kbs = [], {}
    for value in values:
        run, chunking = variant(experiment, value, settings)
        kb = corpus_knowledge_base(run, tracker, chunking)
        kbs[value] = kb
        embeddings = llm.get_embeddings(run, tracker)
        for q in questions:
            translator = FakeListChatModel(responses=[replies[q["id"]]]) if q["id"] in replies else None
            [found] = question_rows(kb, [q], embeddings, run.strategy, translator, TOP_K)
            rows.append({"question": q["question"], "expected": q["expected"], "condition": value} | found)
    contexts = [r | {"contexts": r["contexts"][: settings.top_k]} for r in rows]
    ragas = ragas_columns(contexts, [LLMContextPrecisionWithReference(), LLMContextRecall()], settings, tracker)

    def score(i: int) -> dict[str, Any]:
        row = contexts[i]
        case = LLMTestCase(input=row["question"], actual_output="", expected_output=row["expected"],
                           retrieval_context=row["contexts"] or None)  # fmt: skip
        metrics = [ContextualPrecisionMetric(model=judge, async_mode=False),
                   ContextualRecallMetric(model=judge, async_mode=False)]  # fmt: skip
        deep, reasons = deepeval_columns(case, metrics)
        return {
            "id": row["id"],
            "condition": row["condition"],
            "repeat": 0,
            "stage": "retrieval",
            "chunks": len(kbs[row["condition"]].chunks),
            **{m: row[m] for m in RETRIEVAL_METRICS[:5]},
            **ragas[i],
            **deep,
            "reasons": reasons,
        }

    return run_parallel([(f"retrieval {i}", lambda i=i: score(i)) for i in range(len(rows))]), kbs


def passed_filter(rows: list[dict[str, Any]], reference: str, value: str) -> bool:
    """Not significantly worse than the reference in context recall (recall@10 when RAGAS gave no scores)."""
    base = [r for r in rows if r["condition"] == reference]
    other = [r for r in rows if r["condition"] == value]
    metric = FILTER_METRIC if any(r.get(FILTER_METRIC) is not None for r in other) else f"recall@{TOP_K}"
    delta = diagnostics.paired_delta(base, other, metric)
    return delta is None or delta["high"] is None or delta["high"] >= 0


def selected_variants(rows: list[dict[str, Any]], values: list[str], limit: int = MAX_ANSWERED) -> list[str]:
    """The variants for stage 2, by a rule fixed before the run (report section 11.3): not significantly worse
    in context recall, better (point estimate) in hit@5 or context precision, then the `limit` with the largest
    context recall gain. The reference always answers."""
    reference, gains = values[0], {}
    for value in values[1:]:
        if not passed_filter(rows, reference, value):
            continue
        base = [r for r in rows if r["condition"] == reference]
        other = [r for r in rows if r["condition"] == value]
        better = [d for m in GAIN_METRICS if (d := diagnostics.paired_delta(base, other, m)) and d["delta"] > 0]
        if better:
            recall = diagnostics.paired_delta(base, other, FILTER_METRIC) or {"delta": 0.0}
            gains[value] = recall["delta"] or 0.0
    return [reference, *sorted(gains, key=gains.__getitem__, reverse=True)[:limit]]


def answer_stage(experiment, values, kbs, settings, tracker, judge, repeats) -> list[dict[str, Any]]:
    questions = cases()
    jobs = [(v, q, r) for v in values for q in questions for r in range(repeats)]

    def answer(value: str, q: dict[str, Any]):
        run, _ = variant(experiment, value, settings)
        return answer_question(q, kbs[value], replace(run, system_prompt="system"), tracker)

    samples = run_parallel([(f"{v}: {q['id']}#{r}", lambda v=v, q=q: answer(v, q)) for v, q, r in jobs])
    items = [{"question": s.question, "contexts": s.contexts, "expected": q["expected"], "answer": s.answer}
             for s, (_, q, _) in zip(samples, jobs, strict=True)]  # fmt: skip
    ragas = ragas_columns(items, [Faithfulness()], settings, tracker)

    def score(i: int) -> dict[str, Any]:
        sample, (value, q, r) = samples[i], jobs[i]
        case = LLMTestCase(
            input=sample.question, actual_output=sample.answer, retrieval_context=sample.contexts or None
        )
        deep, reasons = (
            deepeval_columns(case, [FaithfulnessMetric(model=judge, async_mode=False)]) if sample.contexts else ({}, {})
        )
        quality = rubric.judge_quality(sample.question, sample.answer, judge.chat, [q["expected"]])
        return sample_row(sample, {}) | {
            "condition": value,
            "repeat": r,
            "stage": "answers",
            **ragas[i],
            **deep,
            **{k: v for k, v in quality.items() if k not in ("reasons", "aspect_recall")},
            "reasons": reasons | quality["reasons"],
            "texts": sample_texts(sample),
        }

    return run_parallel([(f"score {i}", lambda i=i: score(i)) for i in range(len(samples))])


def run_experiment(name: str, request, settings, tracker, judge, experiment) -> list[dict[str, Any]]:
    config = request.config
    values = option_list(config, VARIANTS[name])
    rows, kbs = retrieval_stage(name, values, settings, tracker, judge)
    if config.getoption("--with-answers"):
        kept = selected_variants(rows, values)
        rows += answer_stage(name, kept, kbs, settings, tracker, judge, max(1, config.getoption("--repeats")))
    experiment(name, name, [*RETRIEVAL_METRICS, *ANSWER_METRICS]).extend(rows)
    return rows


@pytest.fixture(scope="module")
def e4_rows(request, settings, tracker, judge, experiment) -> list[dict[str, Any]]:
    return run_experiment("embedding_model", request, settings, tracker, judge, experiment)


@pytest.fixture(scope="module")
def e5_rows(request, settings, tracker, judge, experiment) -> list[dict[str, Any]]:
    return run_experiment("chunking", request, settings, tracker, judge, experiment)


def _check(rows: list[dict[str, Any]], values: list[str]) -> None:
    """Every condition was searched for every question; the reference retrieves a gold page for most of them."""
    retrieval = [r for r in rows if r["stage"] == "retrieval"]
    assert {r["condition"] for r in retrieval} == set(values)
    reference = [r["hit@10"] for r in retrieval if r["condition"] == values[0]]
    assert sum(reference) / len(reference) >= 0.8, "the reference configuration lost its retrieval quality"


def test_embedding_models(request, e4_rows):
    _check(e4_rows, option_list(request.config, "--embedding-models"))


def test_chunking(request, e5_rows):
    _check(e5_rows, option_list(request.config, "--chunkings"))
