"""Fill the embedding cache before the app starts, e.g. in Render's build step.

Render's free plan wipes files written while the app runs, but keeps those written during the build. Embedding
here means the first visit after a restart or wake-up reads the vectors from data/embeddings/ instead of
calling the API; with the Chroma store (the default) the collection in data/chroma/ is filled too. Without
OPENROUTER_API_KEY it does nothing and exits 0, so a build never fails because of it.

    uv run python scripts/warm_cache.py          # the laws that are on by default (config.DEFAULT_LAWS)
    uv run python scripts/warm_cache.py --all    # every law in knowledge/laws/ (about $0.025, 1-2 minutes)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from jura_bot_compact.core import config, llm
from jura_bot_compact.core.config import DEFAULT_LAWS, Settings
from jura_bot_compact.core.usage import UsageTracker
from jura_bot_compact.retrieval import knowledge_base as kbm
from jura_bot_compact.retrieval.embedding_cache import EmbeddingCache
from jura_bot_compact.retrieval.vector_store import ChromaStore


def main(argv: list[str] | None = None) -> int:
    """Build the knowledge base once with the disk cache, so every chunk's vector is stored."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="embed every law, not only the default ones")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    settings = Settings()
    if not settings.api_key:
        print("warm_cache: no OPENROUTER_API_KEY, skipped (the app embeds on its first visit instead)")
        return 0
    skip = frozenset() if args.all else frozenset(r["file"] for r in kbm.law_files() if r["file"] not in DEFAULT_LAWS)
    tracker = UsageTracker()
    started = time.monotonic()
    cache = EmbeddingCache(config.EMBEDDING_CACHE_DIR, settings.embedding_model)
    store = ChromaStore(config.CHROMA_DIR, settings.embedding_model) if settings.vector_store == "chroma" else None
    embed = llm.get_embeddings(settings, tracker).embed_documents
    kb = kbm.build_knowledge_base(embed, cache=cache, skip=skip, store=store)
    print(
        f"warm_cache: {len(kb.chunks)} chunks ({kb.vector_store}), {len(tracker.records)} API calls, "
        f"${tracker.total_cost:.4f}, {time.monotonic() - started:.0f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
