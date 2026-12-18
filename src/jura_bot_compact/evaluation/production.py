"""Production evaluation wired for the app, without Streamlit: what runs after an answer, after feedback, and at
start-up (the smoke test). The app calls these three functions; everything slow runs in a small background pool,
so the user never waits for an evaluation, and every failure is logged by id and type only.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from jura_bot_compact.core import config, llm
from jura_bot_compact.core.config import Settings
from jura_bot_compact.core.logs import log_context, log_event
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.evaluation import baseline, feedback, monitor, smoke
from jura_bot_compact.evaluation.harness import judge_settings

log = logging.getLogger(__name__)
POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="jb-evaluation")  # one per process, like the app


@dataclass(frozen=True)
class ProductionSettings:
    enabled: bool = True
    sample_rate: float = config.MONITOR_SAMPLE_RATE
    daily_budget: float = config.MONITOR_DAILY_BUDGET


def _judged(
    task: Callable[[Any], dict[str, Any]],
    settings: Settings,
    tracker: UsageTracker,
    session_id: str,
    answer_id: str,
    kind: str,
) -> None:
    """Run one judged check with its own tracker, record the scores with the judge's cost, add the usage to the
    app's tracker; a failure is logged, never raised (a background side task)."""
    own, started = UsageTracker(), time.monotonic()
    with log_context(session_id=session_id, answer_id=answer_id):  # a pool thread: tag its log lines
        try:
            judge = llm.get_chat_model(judge_settings(settings), own, "Production evaluation")
            values = task(judge)
            monitor.record(
                config.MONITOR_DIR, session_id, answer_id, kind, values | {"judge_cost": round(own.total_cost, 5)}
            )
            log_event(log, "evaluation_done", kind=kind, metrics=len(values), cost=round(own.total_cost, 5),
                      seconds=round(time.monotonic() - started, 1))  # fmt: skip
        except Exception as exc:  # boundary: the evaluation must never disturb the app
            log_event(log, "evaluation_failed", logging.WARNING, kind=kind, error=type(exc).__name__)
        finally:
            tracker.records.extend(own.records)


def after_answer(
    settings: Settings,
    tracker: UsageTracker,
    prod: ProductionSettings,
    session_id: str,
    answer_id: str,
    question: str,
    message: dict[str, Any],
    cost: float,
) -> None:
    """Free checks now (fast, in code); the judged checks in the background when sampled and within budget."""
    sources = message.get("sources", [])
    free = monitor.free_checks(
        question, message["content"], message.get("steps", []), sources, message.get("seconds", 0.0), cost
    )
    meta = {"model": settings.model, "prompt": settings.prompt, "strategy": settings.strategy}
    monitor.record(config.MONITOR_DIR, session_id, answer_id, "free", free | meta)
    log_event(log, "evaluation_done", kind="free", answer=answer_id, metrics=len(free), cost=0.0, seconds=0.0)
    if (
        prod.enabled
        and settings.api_key
        and monitor.should_judge(config.MONITOR_DIR, prod.sample_rate, prod.daily_budget)
    ):
        passages = [s.get("text", "") for s in sources]
        task = lambda judge: monitor.judged_checks(question, message["content"], passages, judge)  # noqa: E731
        POOL.submit(_judged, task, settings, tracker, session_id, answer_id, "judged")
        log_event(log, "evaluation_queued", kind="judged", answer=answer_id)


def record_survey(session_id: str, answer_id: str, values: dict[str, Any]) -> None:
    """A human rating under an answer (the rotating Likert item `h_<item>`, the reasons `h_reasons`): scores and
    fixed labels only, never text."""
    monitor.record(config.MONITOR_DIR, session_id, answer_id, "survey", values)
    log_event(log, "survey_answered", answer=answer_id, items=len(values))


def record_session_survey(session_id: str, values: dict[str, Any]) -> None:
    """The session check (Likert items, UMUX-Lite every few sessions), or `{"skipped": True}`."""
    monitor.record(config.MONITOR_DIR, session_id, "", monitor.SESSION_SURVEY, values)
    log_event(log, "survey_session", items=len(values))


def record_rating(session_id: str, answer_id: str, stars: int | None) -> None:
    """The user's stars on an answer, for the production trend (agreement with the judge, share of good answers)."""
    monitor.record(config.MONITOR_DIR, session_id, answer_id, "rating", {"stars": stars})


def after_feedback(
    settings: Settings,
    tracker: UsageTracker,
    prod: ProductionSettings,
    session_id: str,
    question: str,
    message: dict[str, Any],
    stars: int | None,
    wrong: str,
    correct: str,
    consent: bool,
) -> str:
    """Record the feedback (numbers only); with consent, queue a candidate golden and score the answer against it.
    Returns "candidate", "failure" or "recorded" for the message the app shows."""
    answer_id = message["id"]
    monitor.record(
        config.MONITOR_DIR,
        session_id,
        answer_id,
        "feedback",
        {"stars": stars, "has_correction": bool(correct.strip()), "consent": consent},
    )
    passages = [s.get("text", "") for s in message.get("sources", [])]
    item = feedback.candidate(
        question, message["content"], passages, stars, wrong, correct, consent, session_id, answer_id
    )
    if item is None:
        return "failure" if feedback.is_failure(stars, correct) else "recorded"
    feedback.add(config.PRODUCTION_DIR, item)
    if prod.enabled and settings.api_key and monitor.spent_today(config.MONITOR_DIR) < prod.daily_budget:
        reference = item["expected_output"]

        def task(judge: Any) -> dict[str, Any]:
            return monitor.referenced_checks(question, message["content"], passages, reference, judge)

        POOL.submit(_judged, task, settings, tracker, session_id, answer_id, "referenced")
        log_event(log, "evaluation_queued", kind="referenced", answer=answer_id)
    return "candidate"


def maybe_smoke_test(
    kb_factory: Callable[[], Any],
    settings: Settings,
    tracker: UsageTracker,
    prod: ProductionSettings,
    **configuration: Any,
) -> bool:
    """Start the smoke test in the background when the configuration is new and there is a baseline to compare
    with (E1 or E3 frozen); True when it was started."""
    if not (prod.enabled and settings.api_key):
        return False
    if not set(baseline.baselines(config.EVAL_RESULTS_DIR)) & {"answer_quality", "model_comparison"}:
        return False  # nothing to compare with yet: the smoke test would only cost money
    stamp = monitor.fingerprint(**configuration)
    if not smoke.needs_run(config.EVAL_RESULTS_DIR, stamp):
        return False
    smoke.mark_run(config.EVAL_RESULTS_DIR, stamp)  # at once, so reruns of the script do not start it twice

    def task() -> None:
        own = UsageTracker()
        try:
            judge = llm.get_chat_model(judge_settings(settings), own, "Smoke test judge")
            smoke.run(kb_factory(), settings, judge, own, config.EVAL_RESULTS_DIR, stamp)
        except Exception as exc:  # boundary: a background side task
            log_event(log, "smoke_test_failed", logging.WARNING, error=type(exc).__name__)
        finally:
            tracker.records.extend(own.records)

    POOL.submit(task)
    return True
