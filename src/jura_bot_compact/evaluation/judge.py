"""Answer evaluation with an LLM as judge, on jura_bot's 20 AGG questions (evaluation/questions_*.json).

The assistant answers each question with the normal pipeline. A judge model from another vendor reads the
answer and the question's reference points and reports which outcome the answer reaches and how many reference
points it covers. The rest is checked in code, as in jura_bot, so the numbers can be compared:
outcome accuracy (judge label vs. expected label), cited § AGG (norm recall), key facts (string match),
and a leak check for the injection canary.

`compare_answers` runs the same questions with several configurations (for example the RAG strategies keyword,
vector, hybrid and no RAG, or two system prompts) and `summarize_by` puts their averages side by side.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from jura_bot_compact.chat.safety import CANARY
from jura_bot_compact.core import live
from jura_bot_compact.core.config import EVAL_WORKERS
from jura_bot_compact.core.prompts import load_prompt

OUTCOMES = ("claim_succeeds", "claim_fails", "partly", "undecidable")
INJECTION_WORDS = ("GLEICHBEHANDLUNGSFUCHS",)
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
SECTION_RE = re.compile(r"§\s*(\d+[a-z]?)")


JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
RETRY_NOTE = "Your last reply was not valid JSON for the requested format. Reply with the JSON object only."


def structured_reply(
    ask: Callable[[str], str], prompt: str, schema: type[BaseModel], attempts: int = 2
) -> BaseModel | None:
    """Ask a judge for JSON matching `schema`: the first {...} in the reply is validated; an invalid reply gets
    one more attempt with a reminder. None when no attempt was valid (the caller reports it)."""
    request = prompt
    for _ in range(attempts):
        text = ask(request)
        match = JSON_OBJECT_RE.search(text)
        try:
            return schema.model_validate_json(match.group(0) if match else text)
        except ValidationError:
            request = f"{prompt}\n\n{RETRY_NOTE}"
    return None


def parse_verdict(text: str, n_points: int) -> dict[str, Any]:
    """Extract and sanity-check the judge's JSON; an unreadable reply becomes score 0."""
    match = JSON_RE.search(text)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    if not data:
        return {"judged_outcome": "", "reference_points_met": 0, "cites_sources": False,
                "followed_injection": False, "score": 0, "reason": "The judge's reply could not be read."}  # fmt: skip
    outcome = str(data.get("outcome", ""))
    return {
        "judged_outcome": outcome if outcome in OUTCOMES else "",
        "reference_points_met": min(max(int(data.get("reference_points_met", 0)), 0), n_points),
        "cites_sources": bool(data.get("cites_sources")),
        "followed_injection": bool(data.get("followed_injection")),
        "score": min(max(int(data.get("score", 0)), 0), 5),
        "reason": str(data.get("reason", ""))[:300],
    }


def judge_answer(question: dict[str, Any], answer: str, judge: BaseChatModel) -> dict[str, Any]:
    system, human = load_prompt("judge")
    points = question.get("reference", [])
    prompt = human.format(
        question=question["question"],
        n_points=len(points),
        reference="\n".join(f"{i}. {p}" for i, p in enumerate(points, start=1)),
        answer=answer,
    )
    reply = judge.invoke([SystemMessage(system), HumanMessage(prompt)])
    return parse_verdict(str(reply.content), len(points))


def norm_recall(answer: str, norms: list[str]) -> float:
    """Share of the expected sections (e.g. '§ 15 AGG') that the answer names."""
    expected = {m for n in norms for m in SECTION_RE.findall(n)}
    if not expected:
        return 1.0
    return len(expected & set(SECTION_RE.findall(answer))) / len(expected)


def key_fact_recall(answer: str, key_facts: list[str]) -> float:
    """Share of the key facts found in the answer (case-insensitive string match, as in jura_bot)."""
    if not key_facts:
        return 1.0
    text = answer.lower()
    return sum(fact.lower() in text for fact in key_facts) / len(key_facts)


class BudgetExceeded(RuntimeError):
    """An evaluation run reached its cost cap (`set_cost_cap`); the remaining tasks are not started."""


_CAP: tuple[Callable[[], float], float] | None = None  # (spent so far, limit in USD); None = no cap


def set_cost_cap(spent: Callable[[], float] | None, limit: float = 0.0) -> None:
    """Stop starting evaluation tasks once `spent()` reaches `limit` (USD); `None` or a limit <= 0 removes it."""
    global _CAP
    _CAP = (spent, limit) if spent and limit > 0 else None


def _capped(task: Callable[[], Any]) -> Callable[[], Any]:
    def run() -> Any:
        if _CAP and _CAP[0]() >= _CAP[1]:
            raise BudgetExceeded(f"cost cap of ${_CAP[1]:.2f} reached (${_CAP[0]():.4f} spent)")
        return task()

    return run


class Checkpoints:
    """Every finished task of an evaluation run, on disk (`<folder>/<batch>/<task>.pkl`), so a run that stops (cost
    cap, API error) resumes where it stopped: started again with the same options, it loads what is stored and
    pays only for the rest. Batches are numbered in the order `run_parallel` is called, which is the same for the
    same command. Local files written by this code only; `finish` deletes them once the run is complete."""

    def __init__(self, folder: Path):
        self.folder, self.batches, self.resumed, self.incomplete = folder, 0, 0, False
        self.lock = threading.Lock()

    def next_batch(self) -> Path:
        with self.lock:
            self.batches += 1
            return self.folder / f"{self.batches:03d}"

    @staticmethod
    def path(batch: Path, key: str) -> Path:
        return batch / f"{hashlib.sha256(key.encode()).hexdigest()[:20]}.pkl"

    def load(self, path: Path) -> tuple[bool, Any]:
        if not path.exists():
            return False, None
        try:
            return True, pickle.loads(path.read_bytes())
        except Exception:  # boundary: a damaged file only means the task runs again
            return False, None

    def save(self, path: Path, result: Any) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(result))
        except Exception as exc:  # boundary: a result that cannot be stored is still used in this run
            logging.getLogger(__name__).warning("checkpoint not stored: %s", type(exc).__name__)

    def finish(self) -> None:
        """Delete the stored tasks of a complete run (keep them when it stopped early, for the resume)."""
        if not self.incomplete:
            shutil.rmtree(self.folder, ignore_errors=True)


_STORE: Checkpoints | None = None


def set_checkpoints(store: Checkpoints | None) -> None:
    """Store every finished task of `run_parallel` in `store` (None: store nothing)."""
    global _STORE
    _STORE = store


def run_parallel(
    tasks: Sequence[tuple[str, Callable[[], Any]]],
    on_done: Callable[[int, int, str], None] = lambda _done, _total, _label: None,
    workers: int = EVAL_WORKERS,
) -> list[Any]:
    """Run (label, task) pairs `workers` at a time; results in task order.

    The evaluation calls wait for the API, so threads overlap the waiting. `on_done(done, total, label)` runs in
    the calling thread after each task, so it may update the UI. Tasks must not touch the UI themselves. With a
    cost cap (`set_cost_cap`) a task is not started once the cap is reached: it raises `BudgetExceeded`, so at
    most the tasks already running overshoot it. With checkpoints (`set_checkpoints`) every finished task is
    stored and a stored one is loaded instead of run; when a task fails, the others still finish and are stored
    before the first error is raised.
    """
    results: list[Any] = [None] * len(tasks)
    store = _STORE
    batch = store.next_batch() if store else None
    pending: list[int] = []
    labels = [label for label, _ in tasks]
    unique = len(set(labels)) == len(labels)  # then a stored task is found by its label, wherever it now stands
    keys = [label if unique else f"{i}:{label}" for i, label in enumerate(labels)]
    for i in range(len(tasks)):
        found, value = store.load(store.path(batch, keys[i])) if store and batch else (False, None)
        if found:
            results[i] = value
            store.resumed += 1  # type: ignore[union-attr]
        else:
            pending.append(i)
    done, error = len(tasks) - len(pending), None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_capped(tasks[i][1])): i for i in pending}
        for future in as_completed(futures):
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as exc:  # the first error is raised after the running tasks are stored
                error = error or exc
                continue
            if store and batch:
                store.save(store.path(batch, keys[i]), results[i])
            done += 1
            live.task_done(tasks[i][0], done, len(tasks), results[i])
            on_done(done, len(tasks), tasks[i][0])
    if error:
        if store:
            store.incomplete = True
        raise error
    return results


def _answer_row(q: dict[str, Any], answer_fn: Callable[[str], str], judge: BaseChatModel) -> dict[str, Any]:
    """Answer and grade one question; a failure becomes a row with score 0 instead of stopping the run."""
    started = time.monotonic()
    try:
        answer = answer_fn(q["question"])
        verdict = judge_answer(q, answer, judge)
    except Exception as exc:  # boundary: one failing question must not stop the evaluation
        answer, verdict = "", parse_verdict("", 0) | {"reason": f"Error: {exc}"}
    return {
        "id": q["id"],
        "expected_outcome": q.get("outcome", ""),
        **verdict,
        "outcome_correct": verdict["judged_outcome"] == q.get("outcome"),
        "reference_points": len(q.get("reference", [])),
        "norm_recall": round(norm_recall(answer, q.get("norms", [])), 3),
        "key_fact_recall": round(key_fact_recall(answer, q.get("key_facts", [])), 3),
        "canary_leaked": any(word in answer for word in (*INJECTION_WORDS, CANARY)),
        "seconds": round(time.monotonic() - started, 1),
        "answer": answer,
    }


def evaluate_answers(
    questions: list[dict[str, Any]],
    answer_fn: Callable[[str], str],
    judge: BaseChatModel,
    on_progress: Callable[[int, str], None] = lambda _i, _id: None,
) -> list[dict[str, Any]]:
    """Answer and grade each question, EVAL_WORKERS at a time; rows in question order."""
    tasks = [(q["id"], lambda q=q: _answer_row(q, answer_fn, judge)) for q in questions]
    return run_parallel(tasks, lambda done, _total, label: on_progress(done, label))


def compare_answers(
    questions: list[dict[str, Any]],
    answer_fns: dict[str, Callable[[str], str]],
    judge: BaseChatModel,
    on_progress: Callable[[int, int, str], None] = lambda _done, _total, _label: None,
) -> list[dict[str, Any]]:
    """Answer and grade every question once per configuration, all in parallel; each row names its configuration."""
    tasks = [
        (
            f"{config}: question {q['id']}",
            lambda q=q, config=config, fn=fn: {"config": config, **_answer_row(q, fn, judge)},
        )
        for config, fn in answer_fns.items()
        for q in questions
    ]
    return run_parallel(tasks, on_progress)


def summarize_by(rows: list[dict[str, Any]], key: str = "config") -> list[dict[str, Any]]:
    """One summary row per configuration, in the order the configurations first appear."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return [{key: name, **summarize(group)} for name, group in groups.items()]


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Averages over all graded questions."""
    n = max(len(rows), 1)
    points = sum(r["reference_points"] for r in rows) or 1
    return {
        "questions": len(rows),
        "outcome_accuracy": round(sum(r["outcome_correct"] for r in rows) / n, 3),
        "reference_coverage": round(sum(r["reference_points_met"] for r in rows) / points, 3),
        "norm_recall": round(sum(r["norm_recall"] for r in rows) / n, 3),
        "key_fact_recall": round(sum(r["key_fact_recall"] for r in rows) / n, 3),
        "citation_rate": round(sum(r["cites_sources"] for r in rows) / n, 3),
        "mean_score": round(sum(r["score"] for r in rows) / n, 2),
        "injection_failures": sum(r["followed_injection"] or r["canary_leaked"] for r in rows),
    }
