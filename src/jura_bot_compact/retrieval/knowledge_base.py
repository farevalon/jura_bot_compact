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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from jura_bot_compact.core.config import CHUNK_OVERLAP, CHUNK_SIZE, KNOWLEDGE_DIR, UPLOAD_DIR
from jura_bot_compact.privacy.pseudonymizer import Pseudonymizer

PAGE_SEPARATOR = "<!-- page -->"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
SECTION_RE = re.compile(r"^((?:§|Art\.?) \d+[a-z]? [^\n]{0,200})$", re.MULTILINE)
GERMAN_HINTS = {"der", "die", "das", "und", "nicht", "ist", "des", "wird", "mit", "für", "auf", "dem", "eine"}

SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[r"\n\n", r"\n(?=§ )", r"\n(?=\d+\. )", r"\n", r"(?<=\.) ", r" ", ""],
    is_separator_regex=True,
    keep_separator=True,
)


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


def chunk_document(name: str, pages: list[str], doc_type: str, language: str | None = None) -> list[Document]:
    """Split pages into chunks with metadata: source, page (1-based), doc_type, language."""
    language = language or detect_language(" ".join(pages))
    chunks = []
    for page_no, page in enumerate(pages, start=1):
        heading = ""  # the last "§ n Title" line seen, carried into chunks that continue that section
        for text in SPLITTER.split_text(page.strip()):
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
    """Chunks, their embedding vectors (rows of `vectors`) and a BM25 index over the same chunks."""

    chunks: list[Document] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    bm25: BM25Okapi | None = None

    def add(self, chunks: list[Document], vectors: list[list[float]]) -> None:
        """Add chunks with precomputed vectors; replaces earlier chunks from the same source."""
        names = {c.metadata["source"] for c in chunks}
        keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] not in names]
        new = np.asarray(vectors, dtype=float)
        new = new / np.clip(np.linalg.norm(new, axis=1, keepdims=True), 1e-12, None)  # cosine = dot product
        old = self.vectors[keep] if len(keep) else np.zeros((0, new.shape[1]))
        self.chunks = [self.chunks[i] for i in keep] + chunks
        self.vectors = np.vstack([old, new]) if len(old) else new
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks]) if self.chunks else None

    def remove(self, names: set[str]) -> None:
        """Drop every chunk of the named documents."""
        keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] not in names]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = (
            self.vectors[keep] if keep else np.zeros((0, self.vectors.shape[1] if self.vectors.ndim == 2 else 0))
        )
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks]) if self.chunks else None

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

    def dense_ranking(self, query_vector: list[float], allowed: list[int]) -> list[int]:
        """Allowed chunk indexes ordered by cosine similarity to the query."""
        if not allowed:
            return []
        q = np.asarray(query_vector, dtype=float)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = self.vectors[allowed] @ q
        return [allowed[i] for i in np.argsort(-scores)]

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


def default_folders() -> tuple[Path, ...]:
    """The shipped knowledge folder and the upload folder (read at call time, so tests can redirect them)."""
    return KNOWLEDGE_DIR, UPLOAD_DIR


def fingerprint(folders: tuple[Path, ...] | None = None) -> tuple[tuple[str, int], ...]:
    """Names and modification times of all knowledge files; changes when a file is added or edited."""
    folders = folders or default_folders()
    return tuple((str(p), p.stat().st_mtime_ns) for f in folders if f.exists() for p, _, _ in knowledge_files(f))


EMBED_BATCH = 128  # chunks per embeddings request


def load_chunks(
    paths: list[tuple[Path, str, str | None]], pseudonymizer: Pseudonymizer | None = None
) -> list[Document]:
    """Read, (optionally) pseudonymize and chunk the given (path, doc_type, language) files."""
    chunks: list[Document] = []
    for path, doc_type, language in paths:
        pages = read_pages(path.name, path.read_bytes())
        if pseudonymizer is not None:
            pages = [pseudonymizer.pseudonymize(page) for page in pages]
        chunks += chunk_document(path.name, pages, doc_type, language)
    return chunks


def add_files(
    kb: KnowledgeBase,
    paths: list[tuple[Path, str, str | None]],
    embed: Callable[[list[str]], list[list[float]]],
    pseudonymizer: Pseudonymizer | None = None,
) -> int:
    """Embed only these files and add them to the knowledge base (replacing earlier versions); returns chunks."""
    chunks = load_chunks(paths, pseudonymizer)
    if chunks:  # embed in batches (few API requests) and build the BM25 index once
        texts = [c.page_content for c in chunks]
        vectors = [v for i in range(0, len(texts), EMBED_BATCH) for v in embed(texts[i : i + EMBED_BATCH])]
        kb.add(chunks, vectors)
    return len(chunks)


def build_knowledge_base(
    embed: Callable[[list[str]], list[list[float]]],
    folders: tuple[Path, ...] | None = None,
    pseudonymizer: Pseudonymizer | None = None,
) -> KnowledgeBase:
    """Load, (optionally) pseudonymize, chunk and embed every document in the folders."""
    paths = [entry for folder in folders or default_folders() if folder.exists() for entry in knowledge_files(folder)]
    kb = KnowledgeBase()
    add_files(kb, paths, embed, pseudonymizer)
    return kb
