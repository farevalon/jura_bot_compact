"""Developer diagnostics: the parameters in use, the tool log of a session, the app log and the evaluation runs.

Plain functions without Streamlit, so they are unit-tested; `ui/devtools.py` renders them in developer mode.
The app log holds ids, counts and timings only (never question, answer or document text), so showing it is
safe; the tool log comes from the open session, which is the user's own text.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

from jura_bot_compact.core import config
from jura_bot_compact.core.config import Settings

RUN_FILE = re.compile(r"^(?P<suite>.+)_(?P<stamp>\d{8}T\d{6}Z)\.json$")
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def parameters(settings: Settings, kb: Any = None) -> dict[str, dict[str, Any]]:
    """The settings in effect, grouped: model, embeddings and knowledge base, retrieval and agent."""
    chunks = list(getattr(kb, "chunks", []) or [])
    sources = {c.metadata["source"] for c in chunks}
    laws = sorted(set(kb.law_names().values()), key=str.lower) if kb is not None else []
    return {
        "Model": {
            "chat model": settings.model,
            "temperature": settings.temperature,
            "max tokens": settings.max_tokens,
            "reasoning": "provider default" if settings.reasoning is None else settings.reasoning,
            "system prompt": f"prompts/{settings.prompt}.md",
            "judge model (evaluations)": _judge_model(settings),
        },
        "Embeddings and knowledge base": {
            "embedding model": settings.embedding_model,
            "chunk size (characters)": config.CHUNK_SIZE,
            "chunk overlap (characters)": config.CHUNK_OVERLAP,
            "chunks": len(chunks) if kb is not None else "not loaded",
            "documents": len(sources) if kb is not None else "not loaded",
            "laws in use": ", ".join(laws) if laws else "-",
        },
        "Retrieval and agent": {
            "strategy": settings.strategy,
            "top k (passages per search)": settings.top_k,
            "query translation": settings.query_translation,
            "matches shown (cases, laws)": config.MATCHES_SHOWN,
            "context passages for the assessment": config.MAX_CONTEXT_PASSAGES,
            "max tool steps per question": config.MAX_TOOL_STEPS,
            "rate limit (requests per hour)": config.RATE_LIMIT[0],
        },
    }


def _judge_model(settings: Settings) -> str:
    return config.JUDGE_MODEL if settings.model != config.JUDGE_MODEL else config.FALLBACK_JUDGE_MODEL


def parameters_text(params: dict[str, dict[str, Any]]) -> str:
    """The parameters as aligned plain text, for the text window and copying."""
    width = max(len(k) for group in params.values() for k in group)
    lines = []
    for group, values in params.items():
        lines += [f"[{group}]", *(f"{k:<{width}}  {v}" for k, v in values.items()), ""]
    return "\n".join(lines).rstrip()


def _result(step: dict[str, Any]) -> str:
    if "error" in step:
        return f"error: {step['error']}"
    tool = step["tool"]
    if tool == "search_legal_documents":
        return f"{len(step.get('hits', []))} hits of {step.get('candidates', '?')} ({step.get('strategy', '?')})"
    if tool == "calculate_deadline":
        return f"deadline {step.get('deadline')} ({step.get('weekday')})"
    if tool == "calculate_compensation_frame":
        return f"salary {step.get('monthly_salary')}, cap {step.get('statutory_cap')}"
    if tool == "list_documents":
        return f"{len(step.get('documents', []))} documents"
    return ""


def tool_log(session: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per tool call of the session's answers: answer number, feature, model, tool, arguments, result."""
    rows = []
    answers = [m for m in session.get("messages", []) if m["role"] == "assistant"]
    for n, message in enumerate(answers, 1):
        steps = message.get("steps") or [{}]
        for i, step in enumerate(steps, 1):
            rows.append(
                {
                    "answer": n,
                    "feature": message.get("feature", "-"),
                    "model": message.get("model", "-"),
                    "step": i if step else 0,
                    "tool": step.get("tool", "(no tool call)"),
                    "arguments": json.dumps(step.get("args", {}), ensure_ascii=False) if step else "",
                    "result": _result(step) if step else "",
                    "answer seconds": message.get("seconds"),
                    "sources": len(message.get("sources") or []),
                }
            )
    return rows


def log_tail(path: Path, lines: int = 200, level: str | None = None, contains: str = "") -> list[str]:
    """The last `lines` lines of a log file at or above `level` that contain `contains` (case-insensitive)."""
    if not path.exists():
        return []
    minimum = LEVELS.index(level) if level in LEVELS else 0
    needle = contains.casefold()
    kept: deque[str] = deque(maxlen=lines)
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split(" ", 3)
            line_level = parts[2] if len(parts) > 2 and parts[2] in LEVELS else "INFO"
            if LEVELS.index(line_level) >= minimum and needle in line.casefold():
                kept.append(line.rstrip("\n"))
    return list(kept)


def eval_runs(folder: Path) -> list[dict[str, Any]]:
    """The saved evaluation runs (`evaluation/results/<suite>_<time>.json`), newest first, with usage."""
    runs = []
    for path in folder.glob("*.json") if folder.exists() else []:
        match = RUN_FILE.match(path.name)
        if not match:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        usage = data.get("usage") or {}
        runs.append(
            {
                "file": path.name,
                "suite": data.get("name", match["suite"]),
                "time": datetime.strptime(match["stamp"], "%Y%m%dT%H%M%SZ"),
                "rows": len(data.get("rows", [])),
                "calls": usage.get("calls"),
                "cost": usage.get("cost"),
            }
        )
    return sorted(runs, key=lambda r: r["time"], reverse=True)


def run_summary(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """The metric columns of a run and their means per configuration (numbers and pass/fail booleans)."""
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    metrics = sorted(
        {k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in ("id", "seconds")}
    )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[config_label(row.get("config", "all"))].append(row)
    summary = []
    for name, members in groups.items():
        means = {}
        for metric in metrics:
            values = [float(r[metric]) for r in members if isinstance(r.get(metric), (int, float))]
            means[metric] = round(sum(values) / len(values), 3) if values else None
        summary.append({"config": name, "n": len(members), **means})
    return metrics, summary


def config_label(value: Any) -> str:
    """A run's configuration as a short label (the harness saves it as a dict, the app as a string)."""
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items() if v not in (None, ""))
    return str(value)


def run_rows(path: Path) -> list[dict[str, Any]]:
    """The per-question rows of a run (no texts are saved in the result files)."""
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])
