from dataclasses import replace

import numpy as np
import pymupdf
import pytest

from dega_knowledge.models import DocumentChunk
from dega_knowledge.pdf_loader import load_pdf
from dega_knowledge.pipeline import KnowledgePipeline
from dega_knowledge.vector_store import ChromaVectorStore, _terms


def make_pdf(path, text):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
        pdf.save(path)


def test_ingest_persist_skip_and_replace(config, embeddings, tmp_path):
    path = tmp_path / "book.pdf"
    make_pdf(path, "Hermes studied the stars and the ancient Egyptian sacred books.")
    store = ChromaVectorStore(config)
    pipeline = KnowledgePipeline(embeddings, store)
    first = pipeline.ingest_pdf(path)
    assert first.pages == 1 and first.chunks > 1 and not first.skipped
    assert pipeline.ingest_pdf(path).skipped
    restarted = KnowledgePipeline(embeddings, ChromaVectorStore(config))
    hits = restarted.search("Egyptian sacred books")
    assert hits[0].chunk.source == "book.pdf"
    assert hits[0].chunk.page == 1
    make_pdf(path, "Completely changed source text.")
    updated = restarted.ingest_pdf(path)
    assert not updated.skipped
    assert restarted._store.count() == updated.chunks
    assert all("Completely" in hit.chunk.text for hit in restarted.search("changed"))


def test_index_identity_isolates_preprocessing(config, embeddings, tmp_path):
    changed = replace(config, overlap_tokens=1)
    assert changed.collection_name != config.collection_name
    assert replace(config, threads=1, batch_size=1).collection_name == config.collection_name
    assert replace(config, max_tokens=32).collection_name != config.collection_name
    path = tmp_path / "book.pdf"
    make_pdf(path, "An indexed document about Hermes.")
    first = KnowledgePipeline(embeddings, ChromaVectorStore(config)).ingest_pdf(path)
    second = KnowledgePipeline(embeddings, ChromaVectorStore(changed)).ingest_pdf(path)
    assert not first.skipped and not second.skipped
    assert ChromaVectorStore(config).count() == first.chunks


def test_failed_embeddings_do_not_delete_source(config, embeddings, tmp_path, monkeypatch):
    path = tmp_path / "book.pdf"
    make_pdf(path, "Original source document.")
    store = ChromaVectorStore(config)
    pipeline = KnowledgePipeline(embeddings, store)
    first = pipeline.ingest_pdf(path)
    make_pdf(path, "Changed source document.")

    def fail(texts):
        raise RuntimeError("bad model")

    monkeypatch.setattr(embeddings, "embed_documents", fail)
    with pytest.raises(RuntimeError, match="bad model"):
        pipeline.ingest_pdf(path)
    assert store.count() == first.chunks


def test_store_validates_before_mutation(config):
    store = ChromaVectorStore(config)
    chunk = DocumentChunk("id", "Some text", "book.pdf", 1, 0, "digest")
    with pytest.raises(ValueError, match="embedding shape"):
        store.replace_source([chunk], [[1.0, 2.0]], source_path="/book.pdf")
    assert store.count() == 0
    with pytest.raises(ValueError, match="query embedding"):
        store.hybrid_search("query", np.zeros(3))


def test_duplicate_source_names_fail_explicitly(config, embeddings, tmp_path):
    path = tmp_path / "book.pdf"
    other = tmp_path / "other"
    other.mkdir()
    make_pdf(path, "A book about stars.")
    make_pdf(other / path.name, "A different book.")
    pipeline = KnowledgePipeline(embeddings, ChromaVectorStore(config))
    pipeline.ingest_pdf(path)
    with pytest.raises(ValueError, match="unique PDF filenames"):
        pipeline.ingest_pdf(other / path.name)


def test_empty_pdf_and_empty_directory_fail(config, embeddings, tmp_path):
    path = tmp_path / "empty.pdf"
    make_pdf(path, "")
    with pytest.raises(ValueError, match="OCR"):
        load_pdf(path)
    empty = tmp_path / "empty"
    empty.mkdir()
    pipeline = KnowledgePipeline(embeddings, ChromaVectorStore(config))
    with pytest.raises(ValueError, match="No PDF"):
        pipeline.ingest_directory(empty)
    with pytest.raises(ValueError, match="empty"):
        pipeline.search(" ")
    with pytest.raises(ValueError, match="positive"):
        pipeline.search("book", 0)


def test_unicode_lexical_tokenization():
    assert _terms("Egyptische kennis: een café!") == ["egyptische", "kennis", "een", "café"]


def test_interrupted_replacement_is_not_skipped(config, embeddings, tmp_path, monkeypatch):
    path = tmp_path / "book.pdf"
    make_pdf(path, "Original words about stars.")
    store = ChromaVectorStore(config)
    pipeline = KnowledgePipeline(embeddings, store)
    pipeline.ingest_pdf(path)
    make_pdf(path, " ".join(f"new{index}" for index in range(20)))
    upsert = store._collection.upsert
    calls = 0

    def interrupted(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return upsert(**kwargs)

    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 1)
    monkeypatch.setattr(store._collection, "upsert", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.ingest_pdf(path)
    assert store.source_state(path.name, str(path.resolve())) is None
    monkeypatch.setattr(store._collection, "upsert", upsert)
    result = pipeline.ingest_pdf(path)
    assert not result.skipped
    assert store.count() == result.chunks
    assert pipeline.ingest_pdf(path).skipped


def test_lexical_ranking_contributes_to_semantic_fusion(config):
    store = ChromaVectorStore(config)
    chunks = [
        DocumentChunk("a", "Unrelated text", "book.pdf", 1, 0, "sha"),
        DocumentChunk("b", "Another passage", "book.pdf", 2, 0, "sha"),
        DocumentChunk("c", "Egyptische sterrenkunde", "book.pdf", 3, 0, "sha"),
    ]
    vectors = np.zeros((3, 1024))
    vectors[:, :3] = np.eye(3)
    store.replace_source(chunks, vectors.tolist(), source_path="/book.pdf")
    results = store.hybrid_search("sterrenkunde", vectors[0], limit=1)
    assert results[0].chunk.id == "c"


def test_stored_identity_is_checked(config):
    store = ChromaVectorStore(config)
    store._collection.modify(metadata={"index_spec": "wrong configuration"})
    with pytest.raises(RuntimeError, match="Stored index configuration differs"):
        ChromaVectorStore(config)
