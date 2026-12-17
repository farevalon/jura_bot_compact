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
BOOTSTRAP_RESAMPLES = 10_000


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
        means = np.random.default_rng(seed).choice(data, size=(BOOTSTRAP_RESAMPLES, n), replace=True).mean(axis=1)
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


# --- Baseline experiments: per-case tables, paired differences, history ----------------------------------------
# A run of the new suites (answer_quality, rag_session, model_comparison, session_monitor) has rows with an `id`
# (the case), a `condition` (the factor level: prompt, retrieval strategy or model) and a `repeat`. Repeats are
# averaged per case first, so the bootstrap resamples cases, never repeats of the same case.


def _numbers(values: list[Any]) -> list[float]:
    return [float(v) for v in values if isinstance(v, int | float) and not (isinstance(v, float) and math.isnan(v))]


def condition_of(row: dict[str, Any]) -> str:
    """The factor level of a row: `condition` when saved, otherwise the configuration label."""
    return str(row.get("condition") or config_label(row.get("config", "all")))


def case_means(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """Case id -> mean of the metric over the case's repeats (cases without a value are left out)."""
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("id"))].extend(_numbers([row.get(metric)]))
    return {case: sum(v) / len(v) for case, v in groups.items() if v}


def describe(values: list[Any]) -> dict[str, Any] | None:
    """n, mean, SD (n - 1), median and the 25th / 75th percentiles; None without numbers."""
    numbers = _numbers(values)
    if not numbers:
        return None
    data = np.asarray(numbers)
    q1, median, q3 = (float(x) for x in np.percentile(data, [25, 50, 75]))
    sd = float(data.std(ddof=1)) if len(data) > 1 else 0.0
    return {
        "n": len(data),
        "mean": round(float(data.mean()), 3),
        "sd": round(sd, 3),
        "median": round(median, 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
    }


def bootstrap_interval(values: list[Any], seed: int = 0) -> tuple[float, float] | None:
    """95% percentile-bootstrap interval of the mean (2.5% and 97.5% quantiles of the resampled means), unclipped,
    so it also serves differences. None with fewer than two values."""
    numbers = _numbers(values)
    if len(numbers) < 2:
        return None
    data = np.asarray(numbers)
    means = np.random.default_rng(seed).choice(data, size=(BOOTSTRAP_RESAMPLES, len(data)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(low), 3), round(float(high), 3)


def paired_delta(base: list[dict[str, Any]], other: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    """Mean of the per-case differences other - base over the cases both have, with its 95% bootstrap interval;
    `significant` when the interval excludes 0. None when no case has the metric in both."""
    a, b = case_means(base, metric), case_means(other, metric)
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    deltas = [b[c] - a[c] for c in common]
    interval = bootstrap_interval(deltas)
    low, high = interval if interval else (None, None)
    return {
        "n": len(common),
        "delta": round(sum(deltas) / len(deltas), 3),
        "low": low,
        "high": high,
        "significant": interval is not None and (low > 0 or high < 0),
    }


def non_inferiority(delta: dict[str, Any] | None, margin: float) -> str:
    """Re-run vs baseline: "non-inferior" when the interval's lower bound is above -margin, "regressed" when its
    upper bound is below -margin, else "inconclusive"; "-" without a delta."""
    if not delta or delta.get("low") is None:
        return "-"
    if delta["low"] > -margin:
        return "non-inferior"
    if delta["high"] < -margin:
        return "regressed"
    return "inconclusive"


def _summary(stats: dict[str, Any] | None) -> tuple[str, str]:
    if stats is None:
        return "-", "-"
    return f"{stats['mean']:.2f} ± {stats['sd']:.2f}", f"{stats['median']:.2f} [{stats['q1']:.2f}, {stats['q3']:.2f}]"


def run_table(rows: list[dict[str, Any]], metrics: list[str]) -> list[dict[str, Any]]:
    """Metrics x cases (repeats averaged), plus the summary columns `mean ± SD` and `median [IQR]` over the cases."""
    cases = list(dict.fromkeys(str(r.get("id")) for r in rows))
    table = []
    for metric in metrics:
        means = case_means(rows, metric)
        if not means:
            continue
        mean_sd, median_iqr = _summary(describe(list(means.values())))
        table.append(
            {
                "metric": metric,
                **{c: round(means[c], 3) if c in means else None for c in cases},
                "mean ± SD": mean_sd,
                "median [IQR]": median_iqr,
            }
        )
    return table


def ablation_table(
    rows: list[dict[str, Any]], metrics: list[str], reference: str | None = None
) -> list[dict[str, Any]]:
    """Condition x metric: mean ± SD over cases and the paired difference to the reference condition (the first
    one by default) with its 95% interval and whether it excludes 0."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[condition_of(row)].append(row)
    reference = reference if reference in groups else next(iter(groups), None)
    table = []
    for condition, members in groups.items():
        for metric in metrics:
            stats = describe(list(case_means(members, metric).values()))
            if stats is None:
                continue
            delta = None if condition == reference else paired_delta(groups[reference], members, metric)
            table.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "n": stats["n"],
                    "mean": stats["mean"],
                    "sd": stats["sd"],
                    "delta": delta["delta"] if delta else None,
                    "low": delta["low"] if delta else None,
                    "high": delta["high"] if delta else None,
                    "significant": bool(delta and delta["significant"]),
                }
            )
    return table


def agreement(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any] | None:
    """How two measurements of the same thing agree: % agreement for pass/fail values, Spearman's rho for scores."""
    pairs = [(r[a], r[b]) for r in rows if isinstance(r.get(a), int | float) and isinstance(r.get(b), int | float)]
    if len(pairs) < 2:
        return None
    x, y = (np.asarray([float(p[i]) for p in pairs]) for i in (0, 1))
    if set(x) <= {0.0, 1.0} and set(y) <= {0.0, 1.0}:
        return {"n": len(pairs), "kind": "agreement", "value": round(float((x == y).mean()), 3)}
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    if rx.std() == 0 or ry.std() == 0:
        return {"n": len(pairs), "kind": "spearman", "value": None}
    return {"n": len(pairs), "kind": "spearman", "value": round(float(np.corrcoef(rx, ry)[0, 1]), 3)}


def run_history(folder: Path, suite: str, metrics: list[str] | None = None) -> list[dict[str, Any]]:
    """Per run of `suite`, oldest first, per condition and metric: the run's mean ± SD over cases, with the
    run's dataset version and judge, so a trend only compares runs on the same data and judge."""
    history = []
    for run in reversed(eval_runs(folder)):
        if run["suite"] != suite:
            continue
        try:
            data = json.loads((folder / run["file"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = data.get("rows", [])
        names = metrics or [m for m in metric_columns(rows) if is_rate([r.get(m) for r in rows])]
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[condition_of(row)].append(row)
        for condition, members in groups.items():
            for metric in names:
                if stats := describe(list(case_means(members, metric).values())):
                    history.append(
                        {
                            "time": run["time"],
                            "file": run["file"],
                            "dataset": data.get("dataset", ""),
                            "judge": data.get("judge", ""),
                            "condition": condition,
                            "metric": metric,
                            "mean": stats["mean"],
                            "sd": stats["sd"],
                            "n": stats["n"],
                        }
                    )
    return history
