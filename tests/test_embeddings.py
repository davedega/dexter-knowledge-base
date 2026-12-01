import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dega_knowledge.config import DIMENSION, MODEL, REVISION, KnowledgeConfig
from dega_knowledge.embeddings import LocalEmbeddings, provision_model


def test_model_loaded_once_offline_cpu(config, model, monkeypatch):
    constructor = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor)
    )
    instance = LocalEmbeddings(config)
    instance.embed_query("first")
    instance.embed_query("second")
    constructor.assert_called_once_with(
        MODEL,
        revision=REVISION,
        cache_folder=str(config.cache_dir),
        device="cpu",
        trust_remote_code=False,
        local_files_only=True,
    )
    import os

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_order_batching_normalization_and_empty(embeddings, model):
    assert embeddings.embed_documents([]) == []
    texts = ["first", "second", "third"]
    vectors = embeddings.embed_documents(texts)
    assert len(vectors) == 3
    assert len(model.encode.call_args_list) == 2
    assert model.encode.call_args_list[0].args[0] == texts[:2]
    assert model.encode.call_args_list[1].args[0] == texts[2:]
    for call in model.encode.call_args_list:
        assert call.kwargs["normalize_embeddings"] is True
        assert call.kwargs["prompt"] == ""
    assert vectors == model._encode(texts).tolist()
    assert embeddings.embed_query("first") == vectors[0]


@pytest.mark.parametrize("kind", ["count", "dimension", "nan", "infinity", "zero"])
def test_invalid_vectors_rejected(embeddings, model, kind):
    invalid = np.zeros((1, DIMENSION))
    if kind == "count":
        invalid = np.zeros((2, DIMENSION))
    elif kind == "dimension":
        invalid = np.zeros((1, 3))
    elif kind == "nan":
        invalid[0, 0] = np.nan
    elif kind == "infinity":
        invalid[0, 0] = np.inf
    model.encode.side_effect = None
    model.encode.return_value = invalid
    with pytest.raises(RuntimeError, match="invalid|zero"):
        embeddings.embed_query("query")


def test_length_includes_special_tokens_and_never_truncates(embeddings, model):
    assert embeddings.token_count(" ".join(["x"] * 14)) == 16
    embeddings.embed_query(" ".join(["x"] * 14))
    calls = model.encode.call_count
    with pytest.raises(ValueError, match="shorten"):
        embeddings.embed_query(" ".join(["x"] * 15))
    assert model.encode.call_count == calls
    with pytest.raises(ValueError, match="blank"):
        embeddings.embed_query(" ")


def test_chunking_is_deterministic_overlapping_and_bounded(embeddings):
    text = " \n".join(f"word{index}" for index in range(30))
    pieces = embeddings.split_text(text)
    assert pieces == embeddings.split_text(text)
    assert all(embeddings.token_count(piece) <= 16 for piece in pieces)
    assert pieces[0].split()[-2:] == pieces[1].split()[:2]
    assert {word for piece in pieces for word in piece.split()} == set(text.split())
    assert embeddings.split_text(" \n") == []


def test_missing_cache_gives_setup_error(config, monkeypatch):
    constructor = Mock(side_effect=OSError("missing"))
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor)
    )
    with pytest.raises(RuntimeError, match="knowledge provision"):
        LocalEmbeddings(config)
    assert constructor.call_args.kwargs["local_files_only"] is True


def test_explicit_provision_uses_pinned_revision(config, monkeypatch):
    download = Mock(return_value=str(config.cache_dir / REVISION))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert provision_model(config).name == REVISION
    assert download.call_args.kwargs["revision"] == REVISION
    assert "model.safetensors" in download.call_args.kwargs["allow_patterns"]


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": 7},
        {"max_tokens": 8193},
        {"chunk_tokens": 0},
        {"chunk_tokens": 512},
        {"overlap_tokens": -1},
        {"overlap_tokens": 480},
        {"batch_size": 0},
        {"threads": 0},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        KnowledgeConfig(**changes)


def test_special_token_budget_checked_before_encoding(config, model):
    instance = LocalEmbeddings.__new__(LocalEmbeddings)
    with pytest.raises(ValueError, match="special tokens"):
        instance._configure(replace(config, chunk_tokens=15), model)


def test_configuration_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("KNOWLEDGE_MODEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("KNOWLEDGE_THREADS", "3")
    config = KnowledgeConfig.from_env()
    assert config.cache_dir == tmp_path
    assert config.threads == 3
    monkeypatch.setenv("KNOWLEDGE_THREADS", "not-an-integer")
    with pytest.raises(ValueError, match="KNOWLEDGE_THREADS must be an integer"):
        KnowledgeConfig.from_env()


def test_model_revision_is_part_of_index_identity(config, monkeypatch):
    original = config.collection_name
    monkeypatch.setattr("dega_knowledge.config.REVISION", "f" * 40)
    assert config.collection_name != original
