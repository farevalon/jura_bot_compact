"""Load prompts from prompts/*.md. A `---HUMAN---` line separates the system part from the human part."""

from __future__ import annotations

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
