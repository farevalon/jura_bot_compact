"""Sessions: one case per session (description, matches, assessment, follow-ups), stored as JSON files.

Sessions live in SESSION_DIR (gitignored) with the original, unmasked text, on this machine only. On a host
with an ephemeral disk (Render's free plan) they are lost when the service restarts.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from jura_bot_compact.core.config import SESSION_DIR
from jura_bot_compact.core.logs import log_event

log = logging.getLogger(__name__)
ID_RE = re.compile(r"^[0-9a-f]{32}$")


def new_session() -> dict[str, Any]:
    now = datetime.now().isoformat(timespec="seconds")
    return {
        "id": uuid.uuid4().hex,
        "created": now,
        "updated": now,
        "title": "",
        "query": "",
        "file_name": None,
        "mode": "semantic",
        "variants": [],
        "cases": [],
        "laws": [],
        "messages": [],  # the case description, the assessment and follow-ups, as chat messages
        "reports": [],  # the report formats downloaded, with the time
    }


def has_assessment(session: dict[str, Any]) -> bool:
    """Whether the session has an answer of the model, so a report can be made from it."""
    return any(m["role"] == "assistant" and m.get("model") for m in session.get("messages", []))


def search_sessions(sessions: dict[str, dict[str, Any]], query: str) -> dict[str, dict[str, Any]]:
    """The sessions whose title, case or messages contain every word of `query` (case-insensitive)."""
    words = query.casefold().split()
    if not words:
        return sessions
    found = {}
    for sid, session in sessions.items():
        text = " ".join(
            [session.get("title", ""), session.get("query", "")]
            + [m.get("content", "") for m in session.get("messages", [])]
            + [c.get("case", "") for c in session.get("cases", [])]
        ).casefold()
        if all(word in text for word in words):
            found[sid] = session
    return found


def title_for(text: str, limit: int = 60) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _path(session_id: str, folder: Path | None) -> Path:
    if not ID_RE.match(session_id):  # ids come from uuid4().hex; never build paths from other text
        raise ValueError("invalid session id")
    return (folder or SESSION_DIR) / f"{session_id}.json"


def save_session(session: dict[str, Any], folder: Path | None = None) -> Path:
    session["updated"] = datetime.now().isoformat(timespec="microseconds")  # orders the history
    path = _path(session["id"], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_sessions(folder: Path | None = None) -> dict[str, dict[str, Any]]:
    """All saved sessions by id, most recently updated first; unreadable files are skipped."""
    folder = folder or SESSION_DIR
    sessions = []
    for path in folder.glob("*.json") if folder.exists() else []:
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
            if ID_RE.match(session.get("id", "")):
                sessions.append(session)
        except (OSError, ValueError):
            log_event(log, "session_unreadable", logging.WARNING, file=path.name)
    sessions.sort(key=lambda s: s.get("updated", ""), reverse=True)
    return {s["id"]: s for s in sessions}


def delete_session(session_id: str, folder: Path | None = None) -> None:
    _path(session_id, folder).unlink(missing_ok=True)
