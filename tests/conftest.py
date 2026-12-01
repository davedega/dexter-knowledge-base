import re
from unittest.mock import Mock

import numpy as np
import pytest

from dega_knowledge.config import DIMENSION, KnowledgeConfig
from dega_knowledge.embeddings import LocalEmbeddings


class Tokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}

    def encode(self, text, add_special_tokens=True, **kwargs):
        return [1] * (len(text.split()) + (2 if add_special_tokens else 0))


class Model:
    def __init__(self):
        self.max_seq_length = 8192
        self.tokenizer = Tokenizer()
        self.encode = Mock(side_effect=self._encode)

    def get_sentence_embedding_dimension(self):
        return DIMENSION

    def _encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for index, text in enumerate(texts):
            vectors[index, sum(text.encode()) % DIMENSION] = 1
        return vectors


@pytest.fixture
def config(tmp_path):
    return KnowledgeConfig(
        chroma_path=tmp_path / "index",
        cache_dir=tmp_path / "cache",
        max_tokens=16,
        chunk_tokens=8,
        overlap_tokens=2,
        batch_size=2,
    )


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def embeddings(config, model):
    instance = LocalEmbeddings.__new__(LocalEmbeddings)
    instance._configure(config, model)
    return instance
