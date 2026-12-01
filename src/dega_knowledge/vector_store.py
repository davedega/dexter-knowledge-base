from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence

import chromadb
import numpy as np
from chromadb.config import Settings

from .config import DIMENSION, KnowledgeConfig
from .models import DocumentChunk, SearchResult

logger = logging.getLogger(__name__)


def _terms(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


class ChromaVectorStore:
    def __init__(self, config: KnowledgeConfig) -> None:
        self.collection_name = config.collection_name
        self._client = chromadb.PersistentClient(
            path=str(config.chroma_path), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine", "index_spec": config.index_spec},
        )
        if (self._collection.metadata or {}).get("index_spec") != config.index_spec:
            raise RuntimeError("Stored index configuration differs; use a fresh index directory")

    def source_state(self, source: str, source_path: str) -> tuple[str, int] | None:
        stored = self._collection.get(where={"source": source}, include=["metadatas"])
        metadata = stored["metadatas"] or []
        if not metadata:
            return None
        if any(item["source_path"] != source_path for item in metadata):
            raise ValueError(
                f"A different PDF named {source} is already indexed; use unique PDF filenames"
            )
        checksums = {str(item["document_sha256"]) for item in metadata}
        counts = {int(item["source_chunk_count"]) for item in metadata}
        if len(checksums) != 1 or counts != {len(metadata)}:
            logger.warning("Incomplete source index detected; re-embedding %s", source)
            return None
        return next(iter(checksums)), len(metadata)

    def replace_source(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        source_path: str,
    ) -> None:
        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("Each source must have chunks and one vector per chunk")
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique")
        source = chunks[0].source
        if any(
            chunk.source != source or chunk.document_sha256 != chunks[0].document_sha256
            for chunk in chunks
        ):
            raise ValueError("Replacement chunks must belong to the same source and checksum")
        vectors = np.asarray(embeddings)
        if vectors.shape != (len(chunks), DIMENSION) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding shape or nonfinite values; source was not replaced")
        self.source_state(source, source_path)
        previous = self._collection.get(where={"source": source}, include=[])["ids"]
        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                embeddings=[list(vector) for vector in embeddings[start : start + batch_size]],
                metadatas=[
                    {
                        "source": chunk.source,
                        "source_path": source_path,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "document_sha256": chunk.document_sha256,
                        "source_chunk_count": len(chunks),
                    }
                    for chunk in batch
                ],
            )
        current_ids = {chunk.id for chunk in chunks}
        stale = [chunk_id for chunk_id in previous if chunk_id not in current_ids]
        for start in range(0, len(stale), batch_size):
            self._collection.delete(ids=stale[start : start + batch_size])

    def count(self) -> int:
        return self._collection.count()

    def hybrid_search(
        self, query: str, query_embedding: Sequence[float], *, limit: int = 5
    ) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be positive")
        vector = np.asarray(query_embedding)
        if vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding")
        count = self.count()
        if not count:
            return []
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(max(25, limit), count),
            include=["documents", "metadatas", "distances"],
        )
        if result["documents"] is None or result["metadatas"] is None:
            raise RuntimeError("Vector store returned no passage metadata")
        if result["distances"] is None:
            raise RuntimeError("Vector store returned no distances")
        semantic: list[SearchResult] = []
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            semantic.append(
                SearchResult(
                    DocumentChunk(
                        chunk_id,
                        text,
                        str(metadata["source"]),
                        int(metadata["page"]),
                        int(metadata["chunk_index"]),
                        str(metadata["document_sha256"]),
                    ),
                    float(distance),
                )
            )
        lexical = self._lexical_search(query, max(25, limit))
        scores: dict[str, float] = {}
        candidates: dict[str, SearchResult] = {}
        for ranking in (semantic, lexical):
            for rank, item in enumerate(ranking, start=1):
                scores[item.chunk.id] = scores.get(item.chunk.id, 0.0) + 1.0 / (60 + rank)
                candidates.setdefault(item.chunk.id, item)
        return [
            candidates[chunk_id]
            for chunk_id in sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
        ]

    def _lexical_search(self, query: str, limit: int) -> list[SearchResult]:
        stored = self._collection.get(include=["documents", "metadatas"])
        documents = stored["documents"] or []
        metadata = stored["metadatas"] or []
        if not documents:
            return []
        terms = [_terms(text) for text in documents]
        average_length = sum(map(len, terms)) / len(terms)
        if not average_length:
            raise RuntimeError("Indexed passages contain no searchable terms; re-ingest the source")
        query_terms = set(_terms(query))
        frequency = Counter(term for passage in terms for term in set(passage) & query_terms)
        scored: list[tuple[float, int]] = []
        for index, passage in enumerate(terms):
            counts = Counter(passage)
            score = 0.0
            for term in query_terms & counts.keys():
                inverse_frequency = math.log(
                    1 + (len(terms) - frequency[term] + 0.5) / (frequency[term] + 0.5)
                )
                denominator = counts[term] + 1.5 * (0.25 + 0.75 * len(passage) / average_length)
                score += inverse_frequency * counts[term] * 2.5 / denominator
            if score:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchResult(
                DocumentChunk(
                    stored["ids"][index],
                    documents[index],
                    str(metadata[index]["source"]),
                    int(metadata[index]["page"]),
                    int(metadata[index]["chunk_index"]),
                    str(metadata[index]["document_sha256"]),
                ),
                1.0 / (1.0 + score),
            )
            for score, index in scored[:limit]
        ]
