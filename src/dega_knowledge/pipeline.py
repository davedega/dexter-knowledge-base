from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import DocumentChunk, SearchResult
from .pdf_loader import load_pdf
from .vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class Embeddings(Protocol):
    def split_text(self, text: str) -> list[str]: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SearchPipeline(Protocol):
    def search(self, query: str, limit: int = 5) -> list[SearchResult]: ...


@dataclass(frozen=True)
class IngestionResult:
    source: str
    pages: int
    chunks: int
    skipped: bool = False


class KnowledgePipeline:
    def __init__(self, embeddings: Embeddings, store: ChromaVectorStore) -> None:
        self._embeddings = embeddings
        self._store = store

    def ingest_pdf(self, path: Path) -> IngestionResult:
        document = load_pdf(path)
        state = self._store.source_state(path.name, str(path.resolve()))
        if state and state[0] == document.sha256:
            return IngestionResult(path.name, len(document.pages), state[1], True)
        chunks: list[DocumentChunk] = []
        for page in document.pages:
            for index, text in enumerate(self._embeddings.split_text(page.text)):
                digest = hashlib.sha256(
                    f"{path.name}:{document.sha256}:{page.number}:{index}:{text}".encode()
                ).hexdigest()
                chunks.append(
                    DocumentChunk(digest, text, path.name, page.number, index, document.sha256)
                )
        if not chunks:
            raise ValueError(f"No indexable text in {path.name}")
        logger.info(
            "Embedding %s: %d pages, %d chunks", path.name, len(document.pages), len(chunks)
        )
        vectors = self._embeddings.embed_documents([chunk.text for chunk in chunks])
        self._store.replace_source(chunks, vectors, source_path=str(path.resolve()))
        return IngestionResult(path.name, len(document.pages), len(chunks))

    def ingest_directory(self, path: Path) -> list[IngestionResult]:
        paths = sorted(item for item in path.iterdir() if item.suffix.lower() == ".pdf")
        if not paths:
            raise ValueError(f"No PDF files found in {path}")
        return [self.ingest_pdf(item) for item in paths]

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        return self._store.hybrid_search(query, self._embeddings.embed_query(query), limit=limit)
