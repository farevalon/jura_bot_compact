"""Evaluation on jura_bot's 20 AGG questions and this project's further sets: loaders, tags, dataset version."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from jura_bot_compact.core.config import ROOT

EVALUATION_DIR = ROOT / "evaluation"
GOLDENS_DIR = ROOT / "tests" / "evals"
RUBRIC_CASES = Path(__file__).with_name("rubric_cases.py")  # the TEST_CASES of the answer-quality experiment
QuestionLanguage = Literal["en", "de", "de_native"]


def _load(name: str, key: str, folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    path = folder / name
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get(key, [])


def load_questions(language: QuestionLanguage = "en", folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    """The 20 questions of jura_bot's agg_cases_v1 (English) or agg_cases_de_v1 (German), or this project's
    native German questions (`de_native`); [] when missing."""
    return _load(f"questions_{language}.json", "questions", folder)


def load_scope_cases(folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    """Questions to ask back on, decline or help with despite looking risky (evaluation/scope_cases.json)."""
    return _load("scope_cases.json", "cases", folder)


def load_conversations(folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    """Scripted multi-turn conversations (evaluation/conversations.json)."""
    return _load("conversations.json", "conversations", folder)


def question_tags(folder=EVALUATION_DIR) -> dict[str, dict[str, str]]:
    """Tags of every evaluation item by id (set, protected ground, area, outcome, attack...), for breakdowns.

    The tags of jura_bot's questions and the synthetic goldens are in question_tags.json; the newer sets carry
    theirs inline. Items without tags still get their `set`.
    """
    path = folder / "question_tags.json"
    tags: dict[str, dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))["tags"] if path.exists() else {}
    for name, key, default in (
        ("questions_de_native.json", "questions", "native_de"),
        ("scope_cases.json", "cases", "scope"),
        ("adversarial_cases.json", "cases", "adversarial"),
        ("prompt_checks.json", "checks", "prompt_check"),
        ("conversations.json", "conversations", "conversation"),
    ):
        for item in _load(name, key, folder):
            tags.setdefault(item["id"], {"set": default, **item.get("tags", {})})
    return tags


def dataset_version(folders=(EVALUATION_DIR, GOLDENS_DIR)) -> str:
    """A short hash of every evaluation dataset file (the JSON files and rubric_cases.py), saved in each report so
    runs on other data stand out."""
    digest = hashlib.sha256()
    for folder in folders:
        for path in sorted(folder.glob("*.json")) + sorted(folder.glob(".*.json")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    digest.update(RUBRIC_CASES.read_bytes())
    return digest.hexdigest()[:12]
