from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

MODEL = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSION = 1024


class KnowledgeConfigurationError(ValueError):
    """Invalid local configuration, with an operator-safe diagnostic."""


@dataclass(frozen=True)
class KnowledgeConfig:
    cache_dir: Path = Path.home() / ".cache/huggingface/hub"
    chroma_path: Path = Path(".chroma")
    max_tokens: int = 512
    chunk_tokens: int = 480
    overlap_tokens: int = 64
    batch_size: int = 1
    threads: int = 2

    def __post_init__(self) -> None:
        if not 8 <= self.max_tokens <= 8192:
            raise KnowledgeConfigurationError("KNOWLEDGE_MAX_TOKENS must be between 8 and 8192")
        if not 1 <= self.chunk_tokens < self.max_tokens:
            raise KnowledgeConfigurationError(
                "KNOWLEDGE_CHUNK_TOKENS must be positive and below MAX_TOKENS"
            )
        if not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise KnowledgeConfigurationError(
                "KNOWLEDGE_OVERLAP_TOKENS must be >= 0 and below CHUNK_TOKENS"
            )
        if self.batch_size < 1 or self.threads < 1:
            raise KnowledgeConfigurationError(
                "KNOWLEDGE_BATCH_SIZE and KNOWLEDGE_THREADS must be positive"
            )

    @classmethod
    def from_env(cls) -> KnowledgeConfig:
        def path(name: str, default: Path) -> Path:
            return Path(os.environ.get(name, str(default))).expanduser()

        def number(name: str, default: int) -> int:
            try:
                return int(os.environ.get(name, str(default)))
            except ValueError as error:
                raise KnowledgeConfigurationError(f"{name} must be an integer") from error

        return cls(
            cache_dir=path("KNOWLEDGE_MODEL_CACHE_DIR", cls.cache_dir),
            chroma_path=path("KNOWLEDGE_CHROMA_PATH", cls.chroma_path),
            max_tokens=number("KNOWLEDGE_MAX_TOKENS", 512),
            chunk_tokens=number("KNOWLEDGE_CHUNK_TOKENS", 480),
            overlap_tokens=number("KNOWLEDGE_OVERLAP_TOKENS", 64),
            batch_size=number("KNOWLEDGE_BATCH_SIZE", 1),
            threads=number("KNOWLEDGE_THREADS", 2),
        )

    @property
    def index_spec(self) -> str:
        return json.dumps(
            {
                "schema": 1,
                "model": MODEL,
                "revision": REVISION,
                "dimension": DIMENSION,
                "normalize": True,
                "prompt": "none",
                "max_tokens": self.max_tokens,
                "chunk_tokens": self.chunk_tokens,
                "overlap_tokens": self.overlap_tokens,
                "chunking": "fast-tokenizer-offsets-whitespace-v1",
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @property
    def collection_name(self) -> str:
        digest = hashlib.sha256(self.index_spec.encode()).hexdigest()[:24]
        return f"knowledge-bge-m3-{digest}"
