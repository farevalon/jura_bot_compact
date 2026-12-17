"""Structured logging: one JSON object per line in `logs/app.jsonl`, a readable line on the console.

Every line has `time`, `level`, `logger` and `event`; app events add their fields (ids, counts, timings), and
the ids of the open session and the answer being written come from context variables, so the agent's and the
tools' lines carry them without passing them around. Never log question, answer or document text.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SESSION_ID: ContextVar[str | None] = ContextVar("session_id", default=None)
ANSWER_ID: ContextVar[str | None] = ContextVar("answer_id", default=None)
LOG_FILE = "app.jsonl"


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log an app event with its fields: `log_event(log, "answered", tools=3, seconds=4.2)`."""
    text = " ".join(f"{k}={v}" for k, v in fields.items())
    logger.log(level, "%s %s", event, text, extra={"event": event, "fields": fields})


@contextmanager
def log_context(session_id: str | None = None, answer_id: str | None = None) -> Iterator[None]:
    """Attach the session and answer ids to every line logged inside the block (same thread)."""
    tokens = []
    if session_id is not None:
        tokens.append((SESSION_ID, SESSION_ID.set(session_id)))
    if answer_id is not None:
        tokens.append((ANSWER_ID, ANSWER_ID.set(answer_id)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class JsonFormatter(logging.Formatter):
    """A log record as one JSON line; third-party records keep their message as `message`."""

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None) or "message",
        }
        for key, var in (("session", SESSION_ID), ("answer", ANSWER_ID)):
            if value := var.get():
                line[key] = value
        fields = getattr(record, "fields", None)
        if fields is not None:
            line.update(fields)
        else:
            line["message"] = record.getMessage()
        if record.exc_info:
            line["error"] = record.exc_info[0].__name__ if record.exc_info[0] else "exception"
        return json.dumps(line, ensure_ascii=False, default=str)


def setup_logging(folder: Path, level: int = logging.INFO) -> None:
    """JSON lines to `folder/app.jsonl` and readable lines to the console; safe to call on every rerun."""
    root = logging.getLogger()
    if any(getattr(h, "_jura_bot", False) for h in root.handlers):
        return
    folder.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(folder / LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    for handler in (file_handler, console):
        handler._jura_bot = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
