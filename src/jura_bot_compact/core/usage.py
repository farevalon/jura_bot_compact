"""Token and cost tracking for every OpenRouter call (chat and embeddings)."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

log = logging.getLogger(__name__)


@dataclass
class UsageRecord:
    timestamp: str
    feature: str
    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    cost_reported: bool  # True when OpenRouter returned the cost, False when it is missing (shown as 0)


@dataclass
class UsageTracker:
    """Collects one record per API call; one tracker per browser session."""

    records: list[UsageRecord] = field(default_factory=list)

    def record(self, feature: str, model: str, usage: dict[str, Any] | None) -> UsageRecord | None:
        """Normalise an OpenAI/OpenRouter `usage` object and store it."""
        if not usage:
            return None
        cost = usage.get("cost")
        rec = UsageRecord(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            feature=feature,
            model=model,
            input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            cost=float(cost or 0.0),
            cost_reported=cost is not None,
        )
        self.records.append(rec)
        log.info("usage feature=%s model=%s in=%d out=%d", feature, model, rec.input_tokens, rec.output_tokens)
        return rec

    @property
    def total_cost(self) -> float:
        return sum(r.cost for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r in self.records)

    def rows(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.records]


class UsageCallback(BaseCallbackHandler):
    """LangChain callback that records the usage of each chat completion."""

    def __init__(self, tracker: UsageTracker, model: str, feature: str):
        self.tracker, self.model, self.feature = tracker, model, feature

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage = (response.llm_output or {}).get("token_usage")
        try:
            self.tracker.record(self.feature, self.model, usage)
        except Exception as exc:  # boundary: tracking must never break a request
            log.warning("Could not record usage: %s", exc)
