"""RAG metrics per retrieval strategy (RAGAS): is the retrieval good, and is the answer grounded in it?

For each strategy (`--eval-strategies`, default hybrid, dense = vector, keyword = BM25) the agent answers the
questions with the full system prompt; RAGAS then scores the answers and the passages they were based on:

- faithfulness: the answer's claims are supported by the retrieved passages;
- answer relevancy (`ResponseRelevancy`): the answer addresses the question;
- context precision (with reference): the relevant passages are ranked high;
- context recall: the passages contain what the reference answer needs.

The test fails when a strategy's mean is below its threshold. The means of all strategies are saved together
(evaluation/results/ragas_*.json), so the strategies can be compared, as the app's RAG comparison does with
its own judge.
"""

from __future__ import annotations

import math

import pytest
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from jura_bot_compact.core import llm
from jura_bot_compact.evaluation.harness import judge_settings, sample_row

THRESHOLDS = {
    "faithfulness": 0.6,
    "answer_relevancy": 0.6,
    "llm_context_precision_with_reference": 0.4,
    "context_recall": 0.4,
}


@pytest.fixture(scope="module")
def ragas_models(settings, tracker):
    """RAGAS's judge (its own client, see the `judge` fixture) and embeddings, from the app's factories."""
    chat = llm.get_chat_model(judge_settings(settings), tracker, "Eval: RAGAS judge")
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(llm.get_embeddings(settings, tracker))


def test_rag_metrics(strategy, answers, ragas_models, report):
    samples = [s for s in answers(strategy, "system") if s.contexts]
    if not samples:
        pytest.fail(f"{strategy}: the agent retrieved no passages for any question")
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=s.question, response=s.answer, retrieved_contexts=s.contexts, reference=s.reference
            )
            for s in samples
        ]
    )
    judge, embeddings = ragas_models
    result = evaluate(
        dataset,
        # strictness=1: one generated question per answer; OpenRouter returns one completion per call, not three
        metrics=[
            Faithfulness(),
            ResponseRelevancy(strictness=1),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=4, timeout=180),
        show_progress=False,
    )
    frame = result.to_pandas()
    for sample, (_, row) in zip(samples, frame.iterrows(), strict=True):
        scores = {name: None if math.isnan(row[name]) else round(float(row[name]), 3) for name in THRESHOLDS}
        report("ragas").append(sample_row(sample, scores))
    means = {name: float(frame[name].mean()) for name in THRESHOLDS}  # NaN (a failed judge call) is skipped
    failed = [
        f"{name} {value:.2f} < {THRESHOLDS[name]}" if not math.isnan(value) else f"{name}: no score (judge errors)"
        for name, value in means.items()
        if math.isnan(value) or value < THRESHOLDS[name]
    ]
    print(f"\nRAGAS {strategy}: " + ", ".join(f"{k} {v:.2f}" for k, v in means.items()))
    assert not failed, f"{strategy}: " + "; ".join(failed)
