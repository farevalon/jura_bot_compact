"""Experiment E2: retrieval ablation, scored by RAGAS and DeepEval on the same answers.

Factor: the retrieval strategy (`--eval-strategies`, for the baseline `none,keyword,dense,hybrid`). Fixed: the
default system prompt, the app's chat model, the judge. Every condition answers the 20 curated goldens
(.dataset.json: question + expected answer from jura_bot's reference points) `--repeats` times; the hybrid
condition also answers the synthetic goldens chosen with `--eval-dataset` (synthetic, statutes, all), which
describe the baseline on more topics but are not part of the paired comparison.

Each answer (question, retrieved passages, response, expected answer) is scored once by both libraries, so their
scores can be compared directly:
- RAGAS: faithfulness, answer relevancy, context precision (with reference), context recall;
- DeepEval: Faithfulness, Answer Relevancy, Contextual Precision, Contextual Recall, and three GEval criteria
  with fixed evaluation steps (Grounded legal reasoning, Citation accuracy, Legal correctness);
- the answer-quality judge (six criteria).
Without retrieval (`none`) the metrics that need passages stay empty; answer quality shows what retrieval adds.

Run (baseline):
    deepeval test run tests/evals/test_rag_session.py --evals --eval-strategies none,keyword,dense,hybrid \\
        --eval-dataset all --repeats 2 --freeze-baseline
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepeval.test_case import LLMTestCase
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from jura_bot_compact.core import llm
from jura_bot_compact.evaluation import rubric
from jura_bot_compact.evaluation.experiments import QUALITY_METRICS
from jura_bot_compact.evaluation.harness import Sample, answer_question, judge_settings, sample_row, sample_texts
from jura_bot_compact.evaluation.judge import run_parallel
from jura_bot_compact.evaluation.thresholds import REPORT
from tests.evals.conftest import option_list
from tests.evals.metrics import rag_session_metrics

EXPERIMENT = "rag_session"
HERE = Path(__file__).parent
SETS = {"curated": ".dataset.json", "synthetic": "synthetic_dataset.json", "statutes": "synthetic_statutes.json"}
RAGAS_NAMES = ["faithfulness", "answer_relevancy", "llm_context_precision_with_reference", "context_recall"]
DEEPEVAL_NAMES = [
    "deepeval:Faithfulness",
    "deepeval:Answer Relevancy",
    "deepeval:Contextual Precision",
    "deepeval:Contextual Recall",
    "geval:Grounded legal reasoning",
    "geval:Citation accuracy",
    "geval:Legal correctness",
]
METRICS = [*(f"ragas:{n}" for n in RAGAS_NAMES), *DEEPEVAL_NAMES, *QUALITY_METRICS]


def load_goldens(name: str) -> list[dict[str, Any]]:
    """One golden set as questions for the harness ([] when the file does not exist yet)."""
    path = HERE / SETS[name]
    if not path.exists():
        return []
    return [
        {"id": g["additional_metadata"]["id"], "question": g["input"], "expected": g["expected_output"], "set": name}
        for g in json.loads(path.read_text(encoding="utf-8"))
    ]


def goldens_for(strategy: str, choice: str) -> list[dict[str, Any]]:
    curated = load_goldens("curated")
    if strategy != "hybrid" or choice == "curated":
        return curated
    extra = [n for n in ("synthetic", "statutes") if choice in (n, "all")]
    return curated + [g for n in extra for g in load_goldens(n)]


def deepeval_scores(sample: Sample, golden: dict[str, Any], judge) -> tuple[dict[str, Any], dict[str, str]]:
    """DeepEval's metrics on one answer; None for metrics that need passages when there are none."""
    case = LLMTestCase(
        input=sample.question,
        actual_output=sample.answer,
        expected_output=golden["expected"],
        retrieval_context=sample.contexts or None,
    )
    scores: dict[str, Any] = dict.fromkeys(DEEPEVAL_NAMES)
    reasons: dict[str, str] = {}
    for metric in rag_session_metrics(judge):
        name = f"geval:{metric.name}" if hasattr(metric, "evaluation_steps") else f"deepeval:{metric.__name__}"
        name = name.replace(" [GEval]", "")
        if not sample.contexts and name != "geval:Legal correctness" and name != "deepeval:Answer Relevancy":
            continue
        try:
            metric.measure(case)
            scores[name] = None if metric.score is None else round(metric.score, 3)
            reasons[name] = (metric.reason or "")[:300]
        except Exception as exc:  # boundary: a failed judge call is a missing score, not 0
            reasons[name] = f"judge error: {exc}"[:300]
    return scores, reasons


def ragas_scores(samples: list[Sample], goldens: list[dict[str, Any]], settings, tracker) -> list[dict[str, Any]]:
    """RAGAS's four metrics for the samples that have passages (others get None)."""
    result: list[dict[str, Any]] = [dict.fromkeys(f"ragas:{n}" for n in RAGAS_NAMES) for _ in samples]
    with_context = [i for i, s in enumerate(samples) if s.contexts]
    if not with_context:
        return result
    chat = llm.get_chat_model(judge_settings(settings), tracker, "Eval: RAGAS judge")
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=samples[i].question,
                response=samples[i].answer,
                retrieved_contexts=samples[i].contexts,
                reference=goldens[i]["expected"],
            )
            for i in with_context
        ]
    )
    frame = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(strictness=1),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=LangchainLLMWrapper(chat),
        embeddings=LangchainEmbeddingsWrapper(llm.get_embeddings(settings, tracker)),
        run_config=RunConfig(max_workers=4, timeout=180),
        show_progress=False,
    ).to_pandas()
    for i, (_, row) in zip(with_context, frame.iterrows(), strict=True):
        result[i] = {f"ragas:{n}": None if math.isnan(row[n]) else round(float(row[n]), 3) for n in RAGAS_NAMES}
    return result


@pytest.fixture(scope="module")
def e2_rows(request, settings, kb, tracker, judge, experiment) -> list[dict[str, Any]]:
    config = request.config
    repeats = max(1, config.getoption("--repeats"))
    jobs = [
        (strategy, golden, r)
        for strategy in option_list(config, "--eval-strategies")
        for golden in goldens_for(strategy, config.getoption("--eval-dataset"))
        for r in range(repeats if golden["set"] == "curated" else 1)
    ]

    def answer(strategy: str, golden: dict[str, Any]) -> Sample:
        run = replace(settings, strategy=strategy, system_prompt="system")  # "none" = no retrieval (no-RAG prompt)
        return answer_question(golden, kb, run, tracker)

    samples = run_parallel([(f"{s}: {g['id']}#{r}", lambda s=s, g=g: answer(s, g)) for s, g, r in jobs])
    goldens = [g for _, g, _ in jobs]
    ragas = ragas_scores(samples, goldens, settings, tracker)

    def score(i: int) -> dict[str, Any]:
        sample, (strategy, golden, r) = samples[i], jobs[i]
        deep, reasons = deepeval_scores(sample, golden, judge)
        quality = rubric.judge_quality(sample.question, sample.answer, judge.chat, [golden["expected"]])
        return sample_row(sample, {}) | {
            "condition": strategy,
            "repeat": r,
            "set": golden["set"],
            **ragas[i],
            **deep,
            **{k: v for k, v in quality.items() if k not in ("reasons", "aspect_recall")},
            "reasons": reasons | quality["reasons"],
            "texts": sample_texts(sample),
        }

    rows = run_parallel([(f"score {i}", lambda i=i: score(i)) for i in range(len(samples))])
    experiment(EXPERIMENT, "retrieval_strategy", METRICS).extend(rows)
    return rows


def test_rag_session(strategy, e2_rows):
    """Each strategy's mean per metric against the thresholds (metrics without a score are skipped)."""
    rows = [r for r in e2_rows if r["condition"] == strategy and r["set"] == "curated"]
    assert rows, f"{strategy}: no answers"
    failed = []
    for metric in METRICS:
        values = [r[metric] for r in rows if isinstance(r.get(metric), int | float)]
        limit = REPORT.get(metric)
        if values and limit is not None and sum(values) / len(values) < limit:
            failed.append(f"{metric} {sum(values) / len(values):.2f} < {limit}")
    if strategy != "none":
        assert not failed, f"{strategy}: " + "; ".join(failed)
