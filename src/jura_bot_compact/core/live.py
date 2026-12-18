"""Live events for the developer dashboard: what the agent, the models, the tools and the evaluations do, as it
happens.

Two sources:
- **The live feed** (`FEED`, in memory, this process): every app log event (`log_event`, via `FeedHandler`), plus
  short-lived events that are not worth a log line (`emit`: a model call starting, a tool call starting). Like
  the log, events hold ids, counts, timings and model or tool names; only `tool_start` carries the tool's
  arguments (shortened), the same the tool log already shows, and the feed is never written to disk. A
  listener (`watch`) gets each event of its own thread as it arrives, so the answer being written can show its
  trace live; the dashboard reads the feed on a timer.
- **Evaluation progress** (`RECORDER`): a pytest evaluation run is another process, so it writes one JSON line
  per finished task to `evaluation/results/live/<run>.jsonl` (gitignored): the label (question id and
  condition), done / total, the API calls and cost so far, and the task's numeric scores (no texts). The
  dashboard reads these files to show a running run's metrics filling up.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jura_bot_compact.core.logs import ANSWER_ID, SESSION_ID, JsonFormatter

FEED_SIZE = 5000
ARGS_CHARS = 160  # tool arguments in the feed are shortened to this
PROGRESS_FOLDER = "live"
TRACE_KEPT = 200  # events of an answer kept with it (developer mode), the latest
Listener = Callable[[dict[str, Any]], None]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class LiveFeed:
    """A thread-safe ring buffer of event dicts, newest last, with one optional listener per thread."""

    def __init__(self, size: int = FEED_SIZE) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=size)
        self._lock = threading.Lock()
        self._listeners: dict[int, Listener] = {}
        self.seeded = False

    def add(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
            listener = self._listeners.get(threading.get_ident())
        if listener is not None:
            try:
                listener(event)
            except Exception:  # boundary: a display problem must never break the call that emitted the event
                logging.getLogger(__name__).debug("live listener failed", exc_info=True)

    def events(self, session: str | None = None, since: str | None = None) -> list[dict[str, Any]]:
        """The events (of one app session, after an ISO time), oldest first."""
        with self._lock:
            items = list(self._events)
        return [
            e
            for e in items
            if (session is None or e.get("session") == session) and (since is None or e["time"] > since)
        ]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self.seeded = False

    @contextmanager
    def watch(self, listener: Listener) -> Iterator[None]:
        """Call `listener` with every event added from this thread inside the block (the answer being written)."""
        ident = threading.get_ident()
        with self._lock:
            self._listeners[ident] = listener
        try:
            yield
        finally:
            with self._lock:
                self._listeners.pop(ident, None)

    def seed(self, path: Path, lines: int = 2000) -> None:
        """Fill an empty feed from the log's last lines once, so a session's earlier events show after a restart."""
        if self.seeded:
            return
        self.seeded = True
        if not path.exists():
            return
        tail: deque[str] = deque(maxlen=lines)
        with path.open(encoding="utf-8", errors="replace") as handle:
            tail.extend(handle)
        old = []
        for text in tail:
            try:
                record = json.loads(text)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("event") not in (None, "message") and "time" in record:
                old.append(record)
        with self._lock:
            known = list(self._events)
            self._events.clear()
            self._events.extend(old)
            self._events.extend(known)


FEED = LiveFeed()


def emit(event: str, **fields: Any) -> None:
    """Add an event to the live feed only (not to the log), with the open session's and answer's ids."""
    record: dict[str, Any] = {"time": now(), "level": "INFO", "event": event}
    for key, var in (("session", SESSION_ID), ("answer", ANSWER_ID)):
        if value := var.get():
            record[key] = value
    FEED.add(record | fields)


class FeedHandler(logging.Handler):
    """Copies every app event (`log_event`) into the live feed, in the log's own JSON shape."""

    def __init__(self, feed: LiveFeed = FEED) -> None:
        super().__init__(logging.INFO)
        self.feed = feed
        self.formatter = JsonFormatter()

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "event", None) is None:  # third-party messages stay in the log only
            return
        try:
            self.feed.add(json.loads(self.format(record)))
        except Exception:  # boundary: logging must never raise
            self.handleError(record)


def install(feed: LiveFeed = FEED) -> None:
    """Attach the feed handler to the root logger once (safe on every rerun)."""
    root = logging.getLogger()
    if not any(isinstance(h, FeedHandler) for h in root.handlers):
        root.addHandler(FeedHandler(feed))


def short(value: Any, limit: int = ARGS_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------- evaluation progress (pytest runs, another process) ----------
@dataclass
class ProgressRecorder:
    """Writes one line per finished evaluation task; `cost` returns the run's (calls, cost) so far."""

    path: Path
    cost: Callable[[], tuple[int, float]] = lambda: (0, 0.0)
    batch: int = 0
    started: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def write(self, line: dict[str, Any]) -> None:
        calls, cost = self.cost()
        line = {"time": now(), "elapsed": round(time.monotonic() - self.started, 1), "calls": calls,
                "cost": round(cost, 5)} | line  # fmt: skip
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")


RECORDER: ProgressRecorder | None = None


def start_run(folder: Path, name: str, cost: Callable[[], tuple[int, float]] = lambda: (0, 0.0)) -> Path:
    """Start recording this process's evaluation tasks to `folder/live/<time>_<name>.jsonl`."""
    global RECORDER
    target = folder / PROGRESS_FOLDER
    target.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RECORDER = ProgressRecorder(target / f"{stamp}_{name}.jsonl", cost)
    RECORDER.write({"status": "started", "name": name})
    return RECORDER.path


def finish_run(report: str | None = None) -> None:
    global RECORDER
    if RECORDER is not None:
        RECORDER.write({"status": "finished", "report": report})
        RECORDER = None


def scores(result: Any) -> dict[str, Any]:
    """A task result's numeric scores and its grouping keys, never its texts."""
    if not isinstance(result, dict):
        return {}
    keep = {k: v for k, v in result.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    keep |= {k: float(v) for k, v in result.items() if isinstance(v, bool)}
    for key in ("id", "condition", "config", "set", "repeat"):
        value = result.get(key)
        if isinstance(value, str | int):
            keep[key] = value
    return keep


def task_done(label: str, done: int, total: int, result: Any) -> None:
    """Called by `run_parallel` after each task: to the progress file (in a pytest run) and the live feed."""
    if done == 1 and RECORDER is not None:
        RECORDER.batch += 1
    line = {"label": label, "done": done, "total": total}
    if RECORDER is not None:
        RECORDER.write(line | {"batch": RECORDER.batch, "scores": scores(result)})
    emit("evaluation_task", label=label, done=done, total=total)


def runs(folder: Path) -> list[Path]:
    """The evaluation progress files, newest first."""
    target = folder / PROGRESS_FOLDER
    return sorted(target.glob("*.jsonl"), reverse=True) if target.exists() else []


def read_run(path: Path) -> list[dict[str, Any]]:
    lines = []
    for text in path.read_text(encoding="utf-8").splitlines():
        try:
            lines.append(json.loads(text))
        except ValueError:
            continue
    return lines


def run_state(lines: list[dict[str, Any]], mtime: float, stale_after: float = 300.0) -> str:
    """running, finished, or stopped (no line for `stale_after` seconds and no finish line: interrupted)."""
    if any(line.get("status") == "finished" for line in lines):
        return "finished"
    return "running" if time.time() - mtime < stale_after else "stopped"
