from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .config import DIMENSION, MODEL, REVISION, KnowledgeConfig, KnowledgeConfigurationError

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class QueryTooLongError(ValueError):
    """The query exceeds the selected model's effective input limit."""


class LocalEmbeddingError(RuntimeError):
    """An embedding failure with a diagnostic that contains no source/query text."""


def offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"


def provision_model(config: KnowledgeConfig) -> Path:
    # Provisioning is the only command allowed to contact the model registry.
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=MODEL,
            revision=REVISION,
            cache_dir=str(config.cache_dir),
            allow_patterns=[
                "*.json",
                "sentencepiece.bpe.model",
                "model.safetensors",
                "pytorch_model.bin",
                "1_Pooling/config.json",
            ],
            max_workers=2,
        )
    )
    if snapshot.name != REVISION:
        raise RuntimeError("Downloaded model revision differs from the pinned revision")
    return snapshot


class LocalEmbeddings:
    def __init__(self, config: KnowledgeConfig) -> None:
        offline_environment()
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(config.threads)
        try:
            model = SentenceTransformer(
                MODEL,
                revision=REVISION,
                cache_folder=str(config.cache_dir),
                device="cpu",
                trust_remote_code=False,
                local_files_only=True,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise LocalEmbeddingError(
                f"Pinned BGE-M3 model is missing or unreadable ({type(error).__name__}). "
                "Run `knowledge provision` "
                "with network access using the same KNOWLEDGE_MODEL_CACHE_DIR."
            ) from error
        self._configure(config, model)
        logger.info("Loaded %s revision=%s device=cpu", MODEL, REVISION)

    def _configure(self, config: KnowledgeConfig, model: SentenceTransformer) -> None:
        if model.get_sentence_embedding_dimension() != DIMENSION:
            raise LocalEmbeddingError("Pinned BGE-M3 must produce 1024-dimensional embeddings")
        if config.max_tokens > model.max_seq_length:
            raise KnowledgeConfigurationError(
                "Configured token limit exceeds the model's supported sequence length"
            )
        if not model.tokenizer.is_fast:
            raise LocalEmbeddingError(
                "A fast BGE-M3 tokenizer is required for lossless source offsets"
            )
        model.max_seq_length = config.max_tokens
        self.model = model
        self.config = config
        self.tokenizer = model.tokenizer
        self._special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        if config.chunk_tokens + self._special_tokens > config.max_tokens:
            raise KnowledgeConfigurationError(
                "CHUNK_TOKENS plus model special tokens exceeds MAX_TOKENS"
            )

    def token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text.strip(), add_special_tokens=True, truncation=False))

    def split_text(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return []
        encoded = self.tokenizer(
            normalized, add_special_tokens=False, return_offsets_mapping=True, truncation=False
        )
        offsets = encoded["offset_mapping"]
        pieces: list[str] = []
        start = 0
        while start < len(offsets):
            end = min(start + self.config.chunk_tokens, len(offsets))
            piece = normalized[offsets[start][0] : offsets[end - 1][1]].strip()
            while self.token_count(piece) > self.config.max_tokens and end > start + 1:
                end -= 1
                piece = normalized[offsets[start][0] : offsets[end - 1][1]].strip()
            if not piece or self.token_count(piece) > self.config.max_tokens:
                raise ValueError("Cannot fit source text in the configured model token budget")
            pieces.append(piece)
            if end == len(offsets):
                break
            start = max(start + 1, end - self.config.overlap_tokens)
        return pieces

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        for text in texts:
            if not text.strip():
                raise ValueError("Cannot embed blank text")
            if self.token_count(text) > self.config.max_tokens:
                raise ValueError(
                    f"Input exceeds {self.config.max_tokens} model tokens; "
                    "shorten the query or re-ingest with tokenizer-aware chunking"
                )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = list(texts[start : start + self.config.batch_size])
            encoded = self.model.encode(
                batch,
                batch_size=self.config.batch_size,
                normalize_embeddings=True,
                prompt="",
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            import numpy as np

            if encoded.shape != (len(batch), DIMENSION) or not np.isfinite(encoded).all():
                raise LocalEmbeddingError(
                    "Model returned invalid embedding count, dimension, or values"
                )
            if not np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=1e-4):
                raise LocalEmbeddingError("Model returned non-normalized or zero embeddings")
            vectors.extend(encoded.tolist())
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if self.token_count(text) > self.config.max_tokens:
            raise QueryTooLongError(
                f"Query exceeds {self.config.max_tokens} model tokens; shorten the query"
            )
        return self.embed_documents([text])[0]
