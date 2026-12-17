"""Developer diagnostics: the parameters in use, the tool log of a session, the app log and the evaluation runs.

Plain functions without Streamlit, so they are unit-tested; `ui/devtools.py` renders them in developer mode.
The app log (`logs/app.jsonl`, see `core/logs.py`) holds ids, counts and timings only (never question, answer
or document text), so showing it is safe; the tool log comes from the open session, which is the user's own text.
Evaluation runs may hold the judges' reasons, which quote answers to the evaluation questions, not user text.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from jura_bot_compact.core import config
from jura_bot_compact.core.config import Settings
from jura_bot_compact.evaluation import thresholds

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
            "vector store": getattr(kb, "vector_store", settings.vector_store),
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
                    "ms": step.get("ms") if step else None,
                    "answer seconds": message.get("seconds"),
                    "sources": len(message.get("sources") or []),
                }
            )
    return rows


def read_log(
    path: Path,
    lines: int = 500,
    level: str | None = None,
    events: list[str] | None = None,
    contains: str = "",
) -> list[dict[str, Any]]:
    """The last `lines` records of a JSON-lines log at or above `level`, of the given `events` (all if none),
    whose text contains `contains` (case-insensitive; matches ids, models, tools...). Unparsable lines are kept
    as `message` records, so an old plain-text log still shows."""
    if not path.exists():
        return []
    minimum = LEVELS.index(level) if level in LEVELS else 0
    needle = contains.casefold().strip()
    kept: deque[dict[str, Any]] = deque(maxlen=lines)
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record = {"level": "INFO", "event": "message", "message": line}
            if not isinstance(record, dict):
                continue
            record_level = record.get("level") if record.get("level") in LEVELS else "INFO"
            if LEVELS.index(record_level) < minimum:
                continue
            if events and record.get("event") not in events:
                continue
            if needle and needle not in line.casefold():
                continue
            kept.append(record)
    return list(kept)


def log_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Log records as table rows: the common columns, then the event's own fields as `key=value` text."""
    common = ("time", "level", "event", "session", "answer", "logger")
    rows = []
    for record in records:
        fields = {k: v for k, v in record.items() if k not in common}
        rows.append(
            {
                "time": str(record.get("time", ""))[:23].replace("T", " "),
                "level": record.get("level", ""),
                "event": record.get("event", ""),
                "session": str(record.get("session", ""))[:8],
                "answer": str(record.get("answer", ""))[:8],
                "details": " ".join(f"{k}={v}" for k, v in fields.items()),
            }
        )
    return rows


def event_names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({str(r.get("event")) for r in records if r.get("event")})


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


def load_run(path: Path) -> dict[str, Any]:
    """A run file with its `thresholds` filled from `evaluation/thresholds.py` when it predates them."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    data["thresholds"] = {**thresholds.for_columns(rows), **(data.get("thresholds") or {})}
    return data


def metric_columns(rows: list[dict[str, Any]]) -> list[str]:
    """The numeric and yes/no columns of a run's rows (scores, pass flags, counts), sorted."""
    skip = {"id", "seconds"}
    return sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in skip})


def _mean(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(r[metric]) for r in rows if isinstance(r.get(metric), (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def run_summary(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """The metric columns of a run and their means per configuration (numbers and pass/fail booleans)."""
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    metrics = metric_columns(rows)
    labels = config_labels([row.get("config", "all") for row in rows])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row, label in zip(rows, labels, strict=True):
        groups[label].append(row)
    summary = [
        {"config": name, "n": len(members), **{m: _mean(members, m) for m in metrics}}
        for name, members in groups.items()
    ]
    return metrics, summary


def is_rate(values: list[Any]) -> bool:
    """True when every value is a score or pass flag between 0 and 1 (counts such as `calls` are not)."""
    numbers = [float(v) for v in values if isinstance(v, (int, float))]
    return bool(numbers) and all(0 <= v <= 1 for v in numbers)


def confidence(values: list[Any], seed: int = 0) -> dict[str, Any] | None:
    """Mean and 95% confidence interval: Wilson for pass/fail values, a percentile bootstrap for scores.

    With the small sets used here (5-20 questions) the interval is wide, and that is the point: a difference
    between two configurations whose intervals overlap is not a real difference.
    """
    numbers = [float(v) for v in values if isinstance(v, (int, float))]
    if not numbers:
        return None
    n, mean = len(numbers), sum(numbers) / len(numbers)
    if all(v in (0.0, 1.0) for v in numbers):
        z = 1.96
        centre = (mean + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        low, high = centre - half, centre + half
    elif n == 1:
        low = high = mean
    else:
        data = np.asarray(numbers)
        means = np.random.default_rng(seed).choice(data, size=(2000, n), replace=True).mean(axis=1)
        low, high = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {"n": n, "mean": round(mean, 3), "low": round(max(0.0, low), 3), "high": round(min(1.0, high), 3)}


def verdict(stats: dict[str, Any] | None, limit: float | None) -> str:
    """ "pass" when the whole interval is at or above the threshold, "fail" when it is below, else "uncertain"."""
    if stats is None or limit is None:
        return "-"
    if stats["low"] >= limit:
        return "pass"
    if stats["high"] < limit:
        return "fail"
    return "uncertain"


def confidence_table(rows: list[dict[str, Any]], metrics: list[str], limits: dict[str, float]) -> list[dict[str, Any]]:
    """Per configuration and 0-1 metric: n, mean, 95% interval, threshold and verdict."""
    labels = config_labels([row.get("config", "all") for row in rows])
    table = []
    for label in dict.fromkeys(labels):
        members = [r for r, lab in zip(rows, labels, strict=True) if lab == label]
        for metric in metrics:
            stats = confidence([r.get(metric) for r in members])
            if stats is not None:
                limit = limits.get(metric)
                table.append(
                    {"config": label, "metric": metric, **stats, "threshold": limit, "verdict": verdict(stats, limit)}
                )
    return table


def tag_breakdown(
    rows: list[dict[str, Any]], tags: dict[str, dict[str, str]], dimension: str, metric: str
) -> list[dict[str, Any]]:
    """A metric per value of one tag (e.g. protected ground), with n and the 95% interval; untagged rows apart."""
    groups: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        value = tags.get(str(row.get("id")), {}).get(dimension, "(untagged)")
        groups[str(value)].append(row.get(metric))
    result = []
    for value, values in groups.items():
        if stats := confidence(values):
            result.append({dimension: value, **stats})
    return sorted(result, key=lambda r: (-r["n"], r[dimension]))


def tag_dimensions(rows: list[dict[str, Any]], tags: dict[str, dict[str, str]]) -> list[str]:
    """The tag names that occur among a run's rows, most common first (`set` last: usually one value)."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in tags.get(str(row.get("id")), {}):
            counts[name] += 1
    return sorted(counts, key=lambda name: (name == "set", -counts[name], name))


def suite_history(folder: Path, suite: str) -> list[dict[str, Any]]:
    """Per run of `suite`, oldest first: its time, file and, per 0-1 metric, the mean with its 95% interval."""
    history = []
    for run in reversed(eval_runs(folder)):
        if run["suite"] != suite:
            continue
        try:
            rows = json.loads((folder / run["file"]).read_text(encoding="utf-8")).get("rows", [])
        except (OSError, ValueError):
            continue
        rates = [m for m in metric_columns(rows) if is_rate([r.get(m) for r in rows])]
        stats = {m: confidence([r.get(m) for r in rows]) for m in rates}
        history.append({"time": run["time"], "file": run["file"], "metrics": {m: v for m, v in stats.items() if v}})
    return history


def row_details(row: dict[str, Any], run_thresholds: dict[str, float]) -> list[dict[str, Any]]:
    """One question of a run, metric by metric: score, threshold, pass, and the judge's reason when saved."""
    reasons = row.get("reasons") or {}
    details = []
    for metric in metric_columns([row]):
        value = row[metric]
        limit = run_thresholds.get(metric)
        passed = bool(value) if isinstance(value, bool) else (None if limit is None else float(value) >= limit)
        details.append(
            {"metric": metric, "score": value, "threshold": limit, "passed": passed, "reason": reasons.get(metric, "")}
        )
    return details


def config_label(value: Any) -> str:
    """A run's configuration as a short label (the harness saves it as a dict, the app as a string)."""
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items() if v not in (None, ""))
    return str(value)


def config_labels(configs: list[Any]) -> list[str]:
    """Short labels for a run's configurations: only the settings that differ between them ("all" if none)."""
    dicts = [c for c in configs if isinstance(c, dict)]
    varying = [k for k in dict.fromkeys(k for c in dicts for k in c) if len({str(c.get(k)) for c in dicts}) > 1]
    labels = []
    for value in configs:
        if isinstance(value, dict):
            labels.append(", ".join(f"{k}={value.get(k)}" for k in varying) or "all")
        else:
            labels.append(str(value))
    return labels


def run_rows(path: Path) -> list[dict[str, Any]]:
    """The per-question rows of a run (scores, configuration, timings; judge reasons when saved)."""
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])
