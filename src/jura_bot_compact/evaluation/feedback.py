"""Goldens from user feedback: an answer the user confirms or corrects becomes a candidate golden for evaluation.

Only with the user's explicit consent (a checkbox, off by default), because the question may contain personal
data. Candidates wait in a review queue (`candidates.jsonl`); a reviewer accepts (optionally edited), or rejects
them. Accepted goldens go to `goldens.json` in the same folder, `evaluation/production/`, which is gitignored and
never committed, and are not part of the baseline datasets until someone moves them there on purpose (that
changes the dataset version and needs a new baseline).

| Feedback | Candidate |
|---|---|
| 5 stars, or "confirm" | question + the answer as expected output ("confirmed") |
| a correction | question + the correction as expected output ("correction") |
| 1-2 stars without a correction | no golden: a failure case for the review list |
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_TEXT = 2000  # characters of a correction or comment
STATUSES = ("pending", "accepted", "rejected")
_LOCK = threading.Lock()


def candidate(
    question: str,
    answer: str,
    contexts: list[str],
    stars: int | None,
    wrong: str,
    correct: str,
    consent: bool,
    session_id: str,
    answer_id: str,
) -> dict[str, Any] | None:
    """The candidate golden for one piece of feedback, or None (no consent, or nothing to learn from)."""
    if not consent:
        return None
    correct, wrong = correct.strip()[:MAX_TEXT], wrong.strip()[:MAX_TEXT]
    if correct:
        expected, source = correct, "correction"
    elif stars == 5:
        expected, source = answer, "confirmed"
    else:
        return None
    return {
        "id": uuid.uuid4().hex[:12],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "pending",
        "source": source,
        "input": question,
        "expected_output": expected,
        "actual_output": answer,
        "retrieval_context": contexts,
        "comment": wrong,
        "stars": stars,
        "session_id": session_id,
        "answer_id": answer_id,
    }


def is_failure(stars: int | None, correct: str) -> bool:
    """A low rating without a correction: a failure case to look at, not a golden."""
    return stars is not None and stars <= 2 and not correct.strip()


def add(folder: Path, item: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK, (folder / "candidates.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")


def candidates(folder: Path) -> list[dict[str, Any]]:
    """All candidates, newest first, with the latest status (updates are appended, the last line wins)."""
    path = folder / "candidates.jsonl"
    latest: dict[str, dict[str, Any]] = {}
    for text in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            item = json.loads(text)
        except ValueError:
            continue
        latest[item["id"]] = latest.get(item["id"], {}) | item
    return sorted(latest.values(), key=lambda c: c["created"], reverse=True)


def review(folder: Path, item_id: str, status: str, expected_output: str | None = None) -> None:
    """Accept (optionally with an edited expected output) or reject a candidate; accepted ones become goldens."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    update = {"id": item_id, "status": status, "reviewed": datetime.now(UTC).isoformat(timespec="seconds")}
    if expected_output is not None:
        update["expected_output"] = expected_output.strip()[:MAX_TEXT]
    add(folder, update)
    accepted = [c for c in candidates(folder) if c["status"] == "accepted"]
    goldens = [
        {
            "input": c["input"],
            "expected_output": c["expected_output"],
            "additional_metadata": {"id": f"p{c['id']}", "source": c["source"], "status": "reviewed"},
        }
        for c in accepted
    ]
    with _LOCK:
        (folder / "goldens.json").write_text(json.dumps(goldens, indent=2, ensure_ascii=False), encoding="utf-8")
