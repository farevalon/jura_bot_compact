"""A disk cache of embedding vectors, one file per embedding model, keyed by a hash of the chunk text.

The whole knowledge base is about 11,800 chunks. Without the cache, every start would embed them again (two to
three minutes and about $0.02); with it, only new or changed chunks are embedded. The cache lives in
data/embeddings/ (gitignored). On hosts with a temporary disk, such as Render's free plan, it is rebuilt after
each restart.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from jura_bot_compact.core.logs import log_event

log = logging.getLogger(__name__)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Vectors by text hash for one model; `embed` fills gaps and saves the file once per call."""

    def __init__(self, folder: Path, model: str) -> None:
        self.path = folder / f"{re.sub(r'[^\w.-]', '_', model)}.npz"
        self.index: dict[str, int] = {}
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        if self.path.exists():
            try:
                with np.load(self.path) as data:
                    self.vectors = data["vectors"].astype(np.float32)
                    self.index = {key: i for i, key in enumerate(data["keys"].tolist())}
            except Exception as exc:  # boundary: a damaged cache file is ignored and rewritten
                log_event(log, "embedding_cache_unreadable", logging.WARNING, error=type(exc).__name__)

    def embed(self, texts: list[str], embed: Callable[[list[str]], list[list[float]]]) -> np.ndarray:
        """Vectors for the texts (float32 rows); `embed` is called only for texts not in the cache."""
        from jura_bot_compact.retrieval.knowledge_base import embed_in_batches  # avoids a circular import

        keys = [text_key(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self.index))
        if missing:
            first = {k: t for k, t in zip(keys, texts, strict=True)}
            new = embed_in_batches([first[k] for k in missing], embed)
            start = len(self.index)
            self.vectors = np.vstack([self.vectors, new]) if self.vectors.size else new
            self.index.update({k: start + i for i, k in enumerate(missing)})
            self._save()
        log_event(log, "embedding_cache", texts=len(texts), embedded=len(missing))
        return self.vectors[[self.index[k] for k in keys]] if keys else np.zeros((0, 0), dtype=np.float32)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(list(self.index)), vectors=self.vectors)
        os.replace(tmp, self.path)  # atomic: a crash never leaves half a file
