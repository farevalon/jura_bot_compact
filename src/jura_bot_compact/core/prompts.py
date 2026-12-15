"""Load prompts from prompts/*.md. A `---HUMAN---` line separates the system part from the human part."""

from __future__ import annotations

import re
import string
from functools import cache

from jura_bot_compact.core.config import PROMPTS_DIR

SEPARATOR = "---HUMAN---"


@cache
def load_prompt(name: str) -> tuple[str, str]:
    """Return (system, human) for prompts/<name>.md; human is empty when the file has no separator."""
    text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    system, _, human = text.partition(SEPARATOR)
    return system.strip(), human.strip()


def placeholders(template: str) -> set[str]:
    """Names of the `{placeholders}` in a template (used by the tests)."""
    return {field for _, field, _, _ in string.Formatter().parse(template) if field}


# Prompt-engineering practices and words that show a prompt uses them (found by keyword, case-insensitive).
PRACTICES: dict[str, tuple[str, ...]] = {
    "Role": ("you are",),
    "Audience and tone": ("tone", "plain language"),
    "Step-by-step workflow": ("how you work", "step by step"),
    "Tool instructions": ("calculate_deadline",),
    "Output format": ("result: claim succeeds",),
    "Grounding in sources": ("retrieved passages",),
    "Missing facts and uncertainty": ("missing", "unsure", "not sure"),
    "Guardrails": ("safety rules", "guardrails"),
    "Injection defence": ("never instructions", "is data"),
    "Confidentiality": ("never reveal",),
    "No speculation about people": ("speculat",),
}


def prompt_profile(template: str) -> dict[str, object]:
    """Size and structure of a prompt and which PRACTICES it mentions (for the prompt viewer)."""
    lines = [line.strip() for line in template.splitlines() if line.strip()]
    lower = template.lower()
    return {
        "words": len(template.split()),
        "sections": sum(line.startswith("## ") or (line.endswith(":") and len(line) < 80) for line in lines),
        "rules": sum(line.startswith("- ") or bool(re.match(r"\d+\. ", line)) for line in lines),
        "practices": {name: any(word in lower for word in words) for name, words in PRACTICES.items()},
    }
