from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    text: str
    source: str
    page: int
    chunk_index: int
    document_sha256: str


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    distance: float
