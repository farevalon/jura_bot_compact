"""The frozen baseline of each experiment: which run file it is, on which dataset version, with which judge.

The pointer file `evaluation/results/baseline.json` is local like the run files it names (gitignored). A re-run
with `--compare-baseline` is compared with its experiment's baseline only when dataset version and judge match;
otherwise the comparison is refused, because the difference could come from the data or the judge.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

POINTER = "baseline.json"


def baselines(folder: Path) -> dict[str, dict[str, Any]]:
    """Experiment name -> {"file", "dataset", "judge", "frozen"}; {} when nothing is frozen yet."""
    path = folder / POINTER
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        return {}


def freeze(folder: Path, experiment: str, run_file: Path) -> dict[str, Any]:
    """Record a run file as the experiment's baseline (replacing an older one) and return the entry."""
    data = json.loads(run_file.read_text(encoding="utf-8"))
    entry = {
        "file": run_file.name,
        "dataset": data.get("dataset", ""),
        "judge": data.get("judge", ""),
        "frozen": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    pointers = baselines(folder) | {experiment: entry}
    (folder / POINTER).write_text(json.dumps(pointers, indent=2), encoding="utf-8")
    return entry


def baseline_rows(folder: Path, experiment: str, dataset: str, judge: str) -> tuple[list[dict[str, Any]], str]:
    """The baseline's rows and "" when it can be compared; otherwise [] and the reason it cannot."""
    entry = baselines(folder).get(experiment)
    if not entry:
        return [], f"no baseline frozen for {experiment}"
    if entry.get("dataset") != dataset:
        return [], f"dataset changed since the baseline ({entry.get('dataset')} -> {dataset}): freeze a new baseline"
    if entry.get("judge") != judge:
        return [], f"judge changed since the baseline ({entry.get('judge')} -> {judge})"
    path = folder / entry["file"]
    if not path.exists():
        return [], f"baseline run file {entry['file']} is missing"
    return json.loads(path.read_text(encoding="utf-8")).get("rows", []), ""
