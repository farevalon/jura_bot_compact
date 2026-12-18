"""The frozen baseline of each experiment: which run file it is, on which dataset version, with which judge.

Two places: the local pointer `evaluation/results/baseline.json` with the full run files (gitignored: they hold
answers and judge reasons), and the committed copy in `config.BASELINE_DIR` (`evaluation/baselines/`): the same
pointers and the runs with scores only (`publish`, done on every freeze), so a fresh clone or CI compares with
the same reference. Per experiment the most recent freeze of the two wins. A re-run with `--compare-baseline`
is compared with its experiment's baseline only when dataset version and judge match; otherwise the comparison
is refused, because the difference could come from the data or the judge.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jura_bot_compact.core import config

POINTER = "baseline.json"
TEXT_FIELDS = ("texts", "reasons", "tool_calls")  # not published: answers, judge reasons, search queries
MAX_TEXT = 200  # longer strings are left out of the published rows too


def _pointers(folder: Path) -> dict[str, dict[str, Any]]:
    path = folder / POINTER
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        return {}


def baselines(folder: Path, store: Path | None = None) -> dict[str, dict[str, Any]]:
    """Experiment name -> {"file", "dataset", "judge", "frozen"} from the local and the committed pointers (the
    most recent freeze wins); {} when nothing is frozen yet."""
    found = _pointers(store or config.BASELINE_DIR)
    for name, entry in _pointers(folder).items():
        if name not in found or entry.get("frozen", "") >= found[name].get("frozen", ""):
            found[name] = entry
    return found


def scores_only(run: dict[str, Any]) -> dict[str, Any]:
    """A run without its texts: ids, conditions, configuration, scores and short labels."""
    rows = [
        {k: v for k, v in row.items() if k not in TEXT_FIELDS and not (isinstance(v, str) and len(v) > MAX_TEXT)}
        for row in run.get("rows", [])
    ]
    return {**run, "rows": rows, "scores_only": True}


def publish(folder: Path, experiment: str, store: Path | None = None) -> Path:
    """Copy the experiment's frozen run, scores only, and its pointer to the committed baseline folder."""
    store = store or config.BASELINE_DIR
    entry = _pointers(folder)[experiment]
    run = json.loads((folder / entry["file"]).read_text(encoding="utf-8"))
    store.mkdir(parents=True, exist_ok=True)
    target = store / entry["file"]
    target.write_text(json.dumps(scores_only(run), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    pointers = _pointers(store)
    old = pointers.get(experiment, {}).get("file")
    if old and old != entry["file"]:
        (store / old).unlink(missing_ok=True)  # one published run per experiment
    pointers[experiment] = entry
    (store / POINTER).write_text(json.dumps(pointers, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


def freeze(folder: Path, experiment: str, run_file: Path) -> dict[str, Any]:
    """Record a run file as the experiment's baseline (replacing an older one) and return the entry."""
    data = json.loads(run_file.read_text(encoding="utf-8"))
    entry = {
        "file": run_file.name,
        "dataset": data.get("dataset", ""),
        "judge": data.get("judge", ""),
        "frozen": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    pointers = _pointers(folder) | {experiment: entry}
    (folder / POINTER).write_text(json.dumps(pointers, indent=2), encoding="utf-8")
    return entry


def baseline_rows(
    folder: Path, experiment: str, dataset: str, judge: str, store: Path | None = None
) -> tuple[list[dict[str, Any]], str]:
    """The baseline's rows and "" when it can be compared; otherwise [] and the reason it cannot. The local run
    file when it exists (with texts), else the committed scores-only copy."""
    store = store or config.BASELINE_DIR
    entry = baselines(folder, store).get(experiment)
    if not entry:
        return [], f"no baseline frozen for {experiment}"
    if entry.get("dataset") != dataset:
        return [], f"dataset changed since the baseline ({entry.get('dataset')} -> {dataset}): freeze a new baseline"
    if entry.get("judge") != judge:
        return [], f"judge changed since the baseline ({entry.get('judge')} -> {judge})"
    path = folder / entry["file"] if (folder / entry["file"]).exists() else store / entry["file"]
    if not path.exists():
        return [], f"baseline run file {entry['file']} is missing"
    return json.loads(path.read_text(encoding="utf-8")).get("rows", []), ""
