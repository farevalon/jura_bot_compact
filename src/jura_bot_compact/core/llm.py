"""The one factory for chat models and the one for embeddings, both through OpenRouter."""

from __future__ import annotations

import requests
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI

from jura_bot_compact.core.config import OPENROUTER_BASE_URL, Settings
from jura_bot_compact.core.usage import UsageCallback, UsageTracker

APP_TITLE = "Jura Bot Compact"
MISSING_KEY = "OPENROUTER_API_KEY is not set. Add it to the .env file (or the host's environment) and restart."


def get_chat_model(settings: Settings, tracker: UsageTracker, feature: str = "Chat") -> ChatOpenAI:
    """ChatOpenAI pointed at OpenRouter; `usage.include` makes every response carry its cost."""
    if not settings.api_key:
        raise ValueError(MISSING_KEY)
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout=60,
        max_retries=2,
        extra_body={"usage": {"include": True}}
        | ({"reasoning": {"enabled": settings.reasoning}} if settings.reasoning is not None else {}),
        default_headers={"X-Title": APP_TITLE},
        callbacks=[UsageCallback(tracker, settings.model, feature)],
    )


class OpenRouterEmbeddings(Embeddings):
    """Calls OpenRouter's /embeddings endpoint directly, so token usage and cost can be recorded."""

    def __init__(self, model: str, api_key: str, tracker: UsageTracker | None = None, batch_size: int = 64):
        if not api_key:
            raise ValueError(MISSING_KEY)
        self.model, self.api_key, self.tracker, self.batch_size = model, api_key, tracker, batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = requests.post(
                f"{OPENROUTER_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}", "X-Title": APP_TITLE},
                json={"model": self.model, "input": texts[i : i + self.batch_size]},
                timeout=60,
            )
            resp.raise_for_status()
            body = resp.json()
            if self.tracker is not None:
                self.tracker.record("Embeddings", self.model, body.get("usage"))
            vectors.extend(item["embedding"] for item in sorted(body["data"], key=lambda d: d["index"]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings(settings: Settings, tracker: UsageTracker | None = None) -> Embeddings:
    return OpenRouterEmbeddings(settings.embedding_model, settings.api_key, tracker)
