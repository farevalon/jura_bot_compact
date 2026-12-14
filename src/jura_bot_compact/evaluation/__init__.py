"""Evaluation on jura_bot's 20 AGG questions: retrieval metrics and an LLM-as-judge answer evaluation."""

from __future__ import annotations

import json
from typing import Any, Literal

from jura_bot_compact.core.config import ROOT

EVALUATION_DIR = ROOT / "evaluation"
QuestionLanguage = Literal["en", "de"]


def load_questions(language: QuestionLanguage = "en", folder=EVALUATION_DIR) -> list[dict[str, Any]]:
    """The 20 questions of jura_bot's agg_cases_v1 (English) or agg_cases_de_v1 (German); [] when missing."""
    path = folder / f"questions_{language}.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("questions", [])
