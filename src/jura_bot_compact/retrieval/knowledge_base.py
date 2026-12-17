"""Knowledge base: load documents, split them into pages and chunks, embed the chunks, and keep a BM25 index.

Chunking: each page is split on its own, so every chunk keeps its page number. The splitter tries legal
boundaries first (blank lines, then lines starting with "§" or a clause number), then sentences, with
CHUNK_SIZE characters and CHUNK_OVERLAP characters of overlap. A chunk that continues a section starts with
that section's heading in brackets ("[§ 15 Entschädigung und Schadensersatz]"), so every passage the model
sees names its §.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from jura_bot_compact.core.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKINGS, KNOWLEDGE_DIR, LAWS_DIR, UPLOAD_DIR
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer
from jura_bot_compact.retrieval.embedding_cache import EmbeddingCache
from jura_bot_compact.retrieval.vector_store import ChromaStore, chunk_id

PAGE_SEPARATOR = "<!-- page -->"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
# "§ 15 Entschädigung und Schadensersatz", or "§ 99" alone (older laws such as the VwGO have no section titles)
SECTION_RE = re.compile(r"^((?:§|Art\.?) \d+[a-z]?(?: [^\n]{1,200})?)$", re.MULTILINE)
ABBREVIATION_RE = re.compile(r"\(([^()\n]{1,30})\)\s*$")  # "Allgemeines Gleichbehandlungsgesetz (AGG)"
STORE_POOL = 300  # nearest chunks a Chroma query returns (per document type when matching a whole case)
GERMAN_HINTS = {"der", "die", "das", "und", "nicht", "ist", "des", "wird", "mit", "für", "auf", "dem", "eine"}

SEPARATORS = [r"\n\n", r"\n(?=§ )", r"\n(?=\d+\. )", r"\n", r"(?<=\.) ", r" ", ""]


def make_splitter(size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """The app's splitter (legal boundaries first, then sentences) with the given size and overlap."""
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS, is_separator_regex=True, keep_separator=True
    )


SPLITTER = make_splitter()


def split_page(page: str, chunking: str | None = None) -> list[str]:
    """The texts of one page under a chunking variant of `config.CHUNKINGS` (None: the app's splitter)."""
    if chunking is None:
        return SPLITTER.split_text(page)
    mode, size, overlap = CHUNKINGS[chunking]
    splitter = make_splitter(size, overlap)
    if mode == "recursive":
        return splitter.split_text(page)
    if mode == "page":
        parts = [page]
    else:  # "section": cut before every § / Art. heading line
        starts = sorted({0, *(m.start() for m in SECTION_RE.finditer(page))})
        parts = [page[a:b] for a, b in zip(starts, [*starts[1:], len(page)], strict=True)]
    return [text for part in parts if part.strip() for text in splitter.split_text(part.strip())]


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens for BM25 (works for German umlauts too)."""
    return TOKEN_RE.findall(text.lower())


def detect_language(text: str) -> str:
    """Very small heuristic: 'de' when common German function words dominate, else 'en'."""
    words = tokenize(text[:3000])
    german = sum(w in GERMAN_HINTS for w in words)
    return "de" if words and german / len(words) > 0.04 else "en"


def read_pages(name: str, data: bytes) -> list[str]:
    """Return the pages of a .txt (pages separated by PAGE_SEPARATOR) or .pdf file."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [page.extract_text() or "" for page in reader.pages]
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.split(PAGE_SEPARATOR)


def chunk_document(
    name: str, pages: list[str], doc_type: str, language: str | None = None, chunking: str | None = None
) -> list[Document]:
    """Split pages into chunks with metadata: source, page (1-based), doc_type, language; `chunking` names a
    variant of `config.CHUNKINGS` (the chunking experiment), None is the app's own splitting."""
    language = language or detect_language(" ".join(pages))
    chunks = []
    for page_no, page in enumerate(pages, start=1):
        heading = ""  # the last "§ n Title" line seen, carried into chunks that continue that section
        for text in split_page(page.strip(), chunking):
            text = text.strip()
            content = text if not heading or SECTION_RE.match(text) else f"[{heading}]\n{text}"
            if found := SECTION_RE.findall(text):
                heading = found[-1].strip()[:100]  # long titles (§§ 26a-26i) are shortened
            meta = {"source": name, "page": page_no, "doc_type": doc_type, "language": language}
            chunks.append(Document(page_content=content, metadata=meta))
    return chunks


def load_manifest(folder: Path = KNOWLEDGE_DIR) -> dict:
    path = folder / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"documents": [], "questions": []}


def knowledge_files(folder: Path = KNOWLEDGE_DIR) -> list[tuple[Path, str, str | None]]:
    """(path, doc_type, language) for every .txt/.pdf in the folder; types come from manifest.json."""
    meta = {d["file"]: d for d in load_manifest(folder).get("documents", [])}
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".txt", ".pdf"})
    return [(p, meta.get(p.name, {}).get("type", "other"), meta.get(p.name, {}).get("language")) for p in files]


@dataclass
class KnowledgeBase:
    """Chunks, their embedding vectors and a BM25 index over the same chunks.

    The vectors are either rows of `vectors` (in memory, the default) or, with a `store`, in a Chroma collection
    on disk (see `retrieval/vector_store.py`); `dense_ranking` and `similarities` work with both.
    """

    chunks: list[Document] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    bm25: BM25Okapi | None = None
    store: ChromaStore | None = None
    ids: dict[str, list[int]] = field(default_factory=dict)  # with a store: chunk id -> chunk indexes

    @property
    def vector_store(self) -> str:
        return "chroma" if self.store is not None else "numpy"

    def _reindex(self) -> None:
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks]) if self.chunks else None
        self.ids = {}
        if self.store is not None:
            for i, chunk in enumerate(self.chunks):
                self.ids.setdefault(chunk_id(chunk), []).append(i)

    def add(self, chunks: list[Document], vectors: list[list[float]] | np.ndarray | None = None) -> None:
        """Add chunks (with their vectors, unless they are in the store); replaces earlier chunks of the same source.

        A float32 array is normalised in place (no copy of the largest object in memory), so pass a fresh one.
        """
        names = {c.metadata["source"] for c in chunks}
        keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] not in names]
        if self.store is None:
            if vectors is None:
                raise ValueError("an in-memory knowledge base needs the vectors of the chunks")
            new = np.asarray(vectors, dtype=np.float32)  # float32: half the memory of float64
            new /= np.clip(np.linalg.norm(new, axis=1, keepdims=True), 1e-12, None)  # cosine = dot product
            old = self.vectors[keep] if len(keep) else np.zeros((0, new.shape[1]), dtype=np.float32)
            self.vectors = np.vstack([old, new]) if len(old) else new
        self.chunks = [self.chunks[i] for i in keep] + chunks
        self._reindex()

    def remove(self, names: set[str]) -> None:
        """Drop every chunk of the named documents (from the store too: used when an upload is deleted)."""
        keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] not in names]
        self.chunks = [self.chunks[i] for i in keep]
        if self.store is None:
            self.vectors = (
                self.vectors[keep] if keep else np.zeros((0, self.vectors.shape[1] if self.vectors.ndim == 2 else 0))
            )
        else:
            self.store.delete_sources(names)
        self._reindex()

    def subset(self, names: set[str]) -> KnowledgeBase:
        """A knowledge base with only the named documents (a copy of their vectors or the same store, its own BM25
        index); queries on it see only these documents."""
        keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] in names]
        vectors = self.vectors[keep] if keep and self.store is None else self.vectors[:0]
        part = KnowledgeBase([self.chunks[i] for i in keep], vectors, store=self.store)
        part._reindex()
        return part

    def law_names(self) -> dict[str, str]:
        """Abbreviation per statute file, from its header line ("Allgemeines Gleichbehandlungsgesetz (AGG)")."""
        names: dict[str, str] = {}
        for chunk in self.chunks:
            meta = chunk.metadata
            if meta["doc_type"] == "statute" and meta["page"] == 1 and meta["source"] not in names:
                first_line = chunk.page_content.strip().splitlines()[0] if chunk.page_content.strip() else ""
                found = ABBREVIATION_RE.search(first_line)
                names[meta["source"]] = found[1].strip() if found else meta["source"].rsplit(".", 1)[0].upper()
        return names

    @property
    def sources(self) -> list[dict]:
        """One row per document: name, type, language, pages, chunks."""
        rows: dict[str, dict] = {}
        for c in self.chunks:
            m = c.metadata
            row = rows.setdefault(
                m["source"], {"document": m["source"], "type": m["doc_type"], "language": m["language"], "pages": 0}
            )
            row["pages"] = max(row["pages"], m["page"])
            row["chunks"] = row.get("chunks", 0) + 1
        return list(rows.values())

    def matching(self, doc_type: str = "any", language: str = "any") -> list[int]:
        """Indexes of the chunks that pass the metadata filters (structured retrieval)."""
        return [
            i
            for i, c in enumerate(self.chunks)
            if doc_type in ("any", c.metadata["doc_type"]) and language in ("any", c.metadata["language"])
        ]

    def dense_ranking(self, query_vector: list[float], allowed: list[int], limit: int | None = None) -> list[int]:
        """Allowed chunk indexes ordered by cosine similarity to the query (the best `limit`, or all in memory)."""
        if not allowed:
            return []
        q = np.asarray(query_vector, dtype=float)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        if self.store is None:
            scores = self.vectors[allowed] @ q
            return [allowed[i] for i in np.argsort(-scores)][:limit]
        wanted = set(allowed)
        sources = {self.chunks[i].metadata["source"] for i in allowed}
        n = min(len(allowed), limit or STORE_POOL)
        ranked = []
        for cid, _ in self.store.query(q[None, :], n, sources)[0]:
            ranked += [i for i in self.ids.get(cid, []) if i in wanted]
        return ranked[:limit]

    def similarities(self, query_vectors: np.ndarray) -> np.ndarray:
        """Per chunk, the highest cosine similarity to any of the (normalised) query vectors.

        In memory every chunk gets its score. With a store, Chroma returns the STORE_POOL nearest chunks per query
        and document type (so laws cannot crowd out the case notes); all other chunks score 0, which only matters
        for chunks that would never be shown among the best matches.
        """
        scores = np.zeros(len(self.chunks))
        if not self.chunks:
            return scores
        if self.store is None:
            return (self.vectors @ np.asarray(query_vectors).T).max(axis=1)
        by_type: dict[str, set[str]] = {}
        for chunk in self.chunks:
            by_type.setdefault(chunk.metadata["doc_type"], set()).add(chunk.metadata["source"])
        for sources in by_type.values():
            n = min(STORE_POOL, sum(1 for c in self.chunks if c.metadata["source"] in sources))
            for hits in self.store.query(np.asarray(query_vectors), n, sources):
                for cid, similarity in hits:
                    for i in self.ids.get(cid, []):
                        scores[i] = max(scores[i], similarity)
        return scores

    def keyword_ranking(self, query: str, allowed: list[int]) -> list[int]:
        """Allowed chunk indexes with a positive BM25 score, best first."""
        if not allowed or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(allowed, key=lambda i: -scores[i])
        return [i for i in ranked if scores[i] > 0]


def save_upload(name: str, data: bytes, doc_type: str, folder: Path | None = None) -> Path:
    """Store an uploaded file in the upload folder and record its type in that folder's manifest.json."""
    folder = folder or UPLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.-]", "_", Path(name).name)
    path = folder / safe
    path.write_bytes(data)
    manifest = load_manifest(folder)
    manifest["documents"] = [d for d in manifest.get("documents", []) if d["file"] != safe]
    manifest["documents"].append({"file": safe, "type": doc_type})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def remove_upload(name: str, folder: Path | None = None) -> None:
    """Delete an uploaded file and its manifest entry."""
    folder = folder or UPLOAD_DIR
    (folder / Path(name).name).unlink(missing_ok=True)
    manifest = load_manifest(folder)
    manifest["documents"] = [d for d in manifest.get("documents", []) if d["file"] != Path(name).name]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def shipped_folders() -> tuple[Path, ...]:
    """jura_bot's corpus and the further laws, both in git (read at call time, so tests can redirect them)."""
    return KNOWLEDGE_DIR, LAWS_DIR


def default_folders() -> tuple[Path, ...]:
    """The shipped folders and the upload folder."""
    return (*shipped_folders(), UPLOAD_DIR)


def law_files(folders: tuple[Path, ...] | None = None) -> list[dict]:
    """The laws that can be switched on and off: every statute in knowledge/laws/ and the uploads (not the AGG).

    One row per file: file, abbreviation, title, sections (pages after the header) and whether the user added it.
    """
    rows = []
    for folder in folders or (LAWS_DIR, UPLOAD_DIR):
        if not folder.exists():
            continue
        for path, doc_type, _ in knowledge_files(folder):
            if doc_type != "statute":
                continue
            pages = read_pages(path.name, path.read_bytes())
            first = pages[0].strip().splitlines()[0] if pages and pages[0].strip() else path.stem
            found = ABBREVIATION_RE.search(first)
            rows.append(
                {
                    "file": path.name,
                    "abbreviation": found[1].strip() if found else path.stem.upper(),
                    "title": ABBREVIATION_RE.sub("", first).strip(),
                    "sections": max(len(pages) - 1, 0),
                    "added": folder == UPLOAD_DIR,
                }
            )
    return rows


def corpus_names() -> set[str]:
    """File names of jura_bot's corpus (AGG + case notes): the documents the evaluation searches."""
    return {path.name for path, _, _ in knowledge_files(KNOWLEDGE_DIR)} if KNOWLEDGE_DIR.exists() else set()


def fingerprint(folders: tuple[Path, ...] | None = None) -> tuple[tuple[str, int], ...]:
    """Names and modification times of all knowledge files; changes when a file is added or edited."""
    folders = folders or default_folders()
    return tuple((str(p), p.stat().st_mtime_ns) for f in folders if f.exists() for p, _, _ in knowledge_files(f))


EMBED_BATCH = 128  # chunks per embeddings request
EMBED_WORKERS = 4  # requests at the same time: the full knowledge base embeds in about 2 instead of 7 minutes


def load_chunks(
    paths: list[tuple[Path, str, str | None]],
    pseudonymizer: Pseudonymizer | None = None,
    chunking: str | None = None,
) -> list[Document]:
    """Read, (optionally) pseudonymize and chunk the given (path, doc_type, language) files.

    Statutes are not pseudonymized: they hold no personal data, and the rules would mask words in them.
    """
    chunks: list[Document] = []
    for path, doc_type, language in paths:
        pages = read_pages(path.name, path.read_bytes())
        if pseudonymizer is not None and doc_type != "statute":
            pages = [pseudonymizer.pseudonymize(page) for page in pages]
        chunks += chunk_document(path.name, pages, doc_type, language, chunking)
    return chunks


def add_files(
    kb: KnowledgeBase,
    paths: list[tuple[Path, str, str | None]],
    embed: Callable[[list[str]], list[list[float]]],
    pseudonymizer: Pseudonymizer | None = None,
    cache: EmbeddingCache | None = None,
    chunking: str | None = None,
) -> int:
    """Embed only these files and add them to the knowledge base (replacing earlier versions); returns chunks.

    With a cache, only chunk texts it has not seen are embedded. With a Chroma store (`kb.store`), the vectors
    go to the store, which embeds only chunks it does not have (taking them from the cache when it has them).
    """
    chunks = load_chunks(paths, pseudonymizer, chunking)
    if not chunks:
        return 0

    def vectors_for(texts: list[str]) -> np.ndarray:  # in batches: few API requests
        return cache.embed(texts, embed) if cache else embed_in_batches(texts, embed)

    if kb.store is not None:
        kb.store.ensure(chunks, vectors_for)
        kb.add(chunks)
    else:
        kb.add(chunks, vectors_for([c.page_content for c in chunks]))
    return len(chunks)


def embed_in_batches(texts: list[str], embed: Callable[[list[str]], list[list[float]]]) -> np.ndarray:
    """One request per EMBED_BATCH texts, EMBED_WORKERS at a time, in order; each batch becomes float32 at once."""
    parts = [texts[i : i + EMBED_BATCH] for i in range(0, len(texts), EMBED_BATCH)]
    if len(parts) <= 1:
        batches = [np.asarray(embed(part), dtype=np.float32) for part in parts]
    else:
        with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
            batches = list(pool.map(lambda part: np.asarray(embed(part), dtype=np.float32), parts))
    return np.vstack(batches) if batches else np.zeros((0, 0), dtype=np.float32)


def build_knowledge_base(
    embed: Callable[[list[str]], list[list[float]]],
    folders: tuple[Path, ...] | None = None,
    pseudonymizer: Pseudonymizer | None = None,
    cache: EmbeddingCache | None = None,
    skip: frozenset[str] = frozenset(),
    store: ChromaStore | None = None,
    chunking: str | None = None,
) -> KnowledgeBase:
    """Load, (optionally) pseudonymize, chunk and embed every document in the folders except those in `skip`;
    with a `store`, the vectors go to Chroma instead of memory."""
    paths = [
        entry
        for folder in folders or default_folders()
        if folder.exists()
        for entry in knowledge_files(folder)
        if entry[0].name not in skip
    ]
    kb = KnowledgeBase(store=store)
    add_files(kb, paths, embed, pseudonymizer, cache, chunking)
    return kb
