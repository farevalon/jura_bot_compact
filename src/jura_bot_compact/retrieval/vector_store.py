"""Chroma as a persistent vector store, for a knowledge base that keeps growing.

The default store keeps every vector in memory as one NumPy matrix and scans all of it per query: fast and
simple up to some ten thousand chunks, but memory grows with the corpus. With Chroma the vectors stay on disk in
`data/chroma/` (gitignored), one collection per embedding model, and queries go to Chroma's HNSW index with a
metadata filter; the knowledge base keeps only the chunk texts (for BM25 and citations) and their ids.

A chunk's id is a hash of its source, page and text, so an unchanged chunk is never embedded again, and a
changed document replaces exactly its own chunks. Chroma's own embedding model is not used (vectors come from
the app's embedding factory, so usage and cost are recorded), and its telemetry is off.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

from jura_bot_compact.core.logs import log_event

log = logging.getLogger(__name__)

BATCH = 1000  # ids per Chroma call (its limit is a few thousand)
META_KEYS = ("source", "page", "doc_type", "language")


def chunk_id(chunk: Document) -> str:
    """Stable id of a chunk: source, page and text (two identical texts in one page share an id)."""
    meta = chunk.metadata
    key = f"{meta['source']}\x00{meta['page']}\x00{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def collection_name(model: str) -> str:
    """A valid Chroma collection name for an embedding model id (3-512 of [a-zA-Z0-9._-], alphanumeric ends)."""
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", model).strip("._-")
    return f"kb_{name}"[:512]


def _batches(items: Sequence[Any], size: int = BATCH) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class ChromaStore:
    """The vectors of one embedding model in a persistent Chroma collection."""

    def __init__(self, folder: Path, model: str, client: Any = None) -> None:
        import chromadb  # imported here: the default NumPy store does not need it
        from chromadb.config import Settings as ChromaSettings

        self.model = model
        self.client = client or chromadb.PersistentClient(
            path=str(folder), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            collection_name(model),
            metadata={"hnsw:space": "cosine", "embedding_model": model},
            embedding_function=None,
        )

    def count(self) -> int:
        return int(self.collection.count())

    def _existing(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for part in _batches(ids):
            found.update(self.collection.get(ids=list(part), include=[])["ids"])
        return found

    def ensure(self, chunks: list[Document], vectors_for: Callable[[list[str]], np.ndarray]) -> int:
        """Store the chunks' vectors, embedding only chunks Chroma does not have; drop the stale chunks of these
        documents (an earlier version). Returns the number of chunks that were embedded."""
        if not chunks:
            return 0
        ids = [chunk_id(c) for c in chunks]
        first = dict(zip(ids, chunks, strict=True))  # duplicates (same text, same page) are stored once
        existing = self._existing(list(first))
        missing = [i for i in first if i not in existing]
        if missing:
            vectors = np.asarray(vectors_for([first[i].page_content for i in missing]), dtype=np.float32)
            for start in range(0, len(missing), BATCH):
                part = missing[start : start + BATCH]
                self.collection.upsert(
                    ids=part,
                    embeddings=vectors[start : start + len(part)],
                    metadatas=[{k: first[i].metadata[k] or "" for k in META_KEYS} for i in part],
                    documents=[first[i].page_content for i in part],
                )
        sources = sorted({c.metadata["source"] for c in chunks})
        stale = set(self.collection.get(where={"source": {"$in": sources}}, include=[])["ids"]) - set(first)
        if stale:
            self.delete_ids(sorted(stale))
        log_event(log, "chroma_ensure", chunks=len(first), embedded=len(missing), stale=len(stale))
        return len(missing)

    def delete_ids(self, ids: list[str]) -> None:
        for part in _batches(ids):
            self.collection.delete(ids=list(part))

    def delete_sources(self, sources: set[str]) -> None:
        """Remove every chunk of these documents (an upload the user deleted)."""
        if sources:
            self.collection.delete(where={"source": {"$in": sorted(sources)}})

    def query(self, vectors: np.ndarray, n: int, sources: set[str]) -> list[list[tuple[str, float]]]:
        """For each query vector, up to n (chunk id, cosine similarity) pairs among the given documents."""
        if n <= 0 or not sources or len(vectors) == 0:
            return [[] for _ in range(len(vectors))]
        result = self.collection.query(
            query_embeddings=np.asarray(vectors, dtype=np.float32),
            n_results=n,
            where={"source": {"$in": sorted(sources)}},
            include=["distances"],
        )
        return [
            [(i, 1.0 - float(d)) for i, d in zip(ids, dists, strict=True)]
            for ids, dists in zip(result["ids"], result["distances"], strict=True)
        ]
