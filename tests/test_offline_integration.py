"""Opt-in real-model test; run under OS-level network denial after provisioning."""

import errno
import json
import os
import platform
import resource
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import pymupdf
import pytest
from dexter.chat import create_app
from dexter.conversation import ConversationService
from dexter.plugins import CapabilityGateway, register_plugins
from fastapi.testclient import TestClient

from dega_knowledge.cli import create_pipeline
from dega_knowledge.config import MODEL, REVISION, KnowledgeConfig
from dega_knowledge.embeddings import LocalEmbeddings
from dega_knowledge.plugin import KnowledgePlugin

pytestmark = pytest.mark.skipif(
    not os.environ.get("KNOWLEDGE_INTEGRATION_CACHE"),
    reason="Set KNOWLEDGE_INTEGRATION_CACHE to run the explicit cached-model integration test",
)


def test_real_model_offline_restart_and_host(tmp_path, monkeypatch):
    if os.environ.get("KNOWLEDGE_NETWORK_ISOLATION"):
        with pytest.raises(OSError) as denied:
            socket.create_connection(("1.1.1.1", 443), timeout=2)
        assert denied.value.errno in (errno.EPERM, errno.EACCES, errno.ENETUNREACH)

    config = KnowledgeConfig(
        cache_dir=Path(os.environ["KNOWLEDGE_INTEGRATION_CACHE"]),
        chroma_path=tmp_path / "index",
    )
    monkeypatch.setenv("KNOWLEDGE_MODEL_CACHE_DIR", str(config.cache_dir))
    monkeypatch.setenv("KNOWLEDGE_CHROMA_PATH", str(config.chroma_path))
    before = psutil.virtual_memory().available
    start = time.perf_counter()
    pipeline = create_pipeline(config)
    loaded = time.perf_counter() - start
    pdf_path = tmp_path / "fixture.pdf"
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text(
            (72, 72),
            "The archive's observatory was founded in 1842. Its telescope measures starlight.",
        )
        second = pdf.new_page()
        second.insert_text(
            (72, 72),
            "De bibliotheek bewaart oude boeken over sterrenkunde en de geschiedenis van Egypte.",
        )
        pdf.save(pdf_path)
    start = time.perf_counter()
    ingestion = pipeline.ingest_pdf(pdf_path)
    ingest_seconds = time.perf_counter() - start
    assert ingestion.pages == 2 and ingestion.chunks == 2
    assert pipeline.ingest_pdf(pdf_path).skipped
    embeddings = pipeline._embeddings
    assert isinstance(embeddings, LocalEmbeddings)
    vectors = embeddings.embed_documents(["observatory", "bibliotheek"])
    assert np.asarray(vectors).shape == (2, 1024)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    long_text = " ".join(["Egyptische sterrenkunde café 漢字"] * 400)
    pieces = embeddings.split_text(long_text)
    assert len(pieces) > 1
    assert all(embeddings.token_count(piece) <= config.max_tokens for piece in pieces)
    for piece in pieces:
        position = long_text.find(piece)
        assert position >= 0
    unique_text = " ".join(f"woord{index} café 漢字" for index in range(800))
    covered = [False] * len(unique_text)
    previous_position = -1
    for piece in embeddings.split_text(unique_text):
        position = unique_text.find(piece, previous_position + 1)
        assert position >= 0
        covered[position : position + len(piece)] = [True] * len(piece)
        previous_position = position
    assert all(covered[index] or char.isspace() for index, char in enumerate(unique_text))
    latencies = []
    for _ in range(20):
        start = time.perf_counter()
        hits = pipeline.search("When was the observatory founded?", limit=1)
        latencies.append(time.perf_counter() - start)
        assert hits[0].chunk.page == 1
    assert pipeline.search("Waar bewaart de bibliotheek oude boeken?", limit=1)[0].chunk.page == 2
    gateway = CapabilityGateway()
    registry = register_plugins([KnowledgePlugin(lambda: pipeline)], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "What does the document say about the observatory?"},
        )
        assert response.status_code == 200
        assert response.json()["data"]["citations"][0]["page"] == 1
    restarted = subprocess.run(
        [
            sys.executable,
            "-m",
            "dega_knowledge.cli",
            "search",
            "When was the observatory founded?",
            "--limit",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert json.loads(restarted.stdout)[0]["chunk"]["page"] == 1
    missing = replace(config, cache_dir=tmp_path / "nonexistent")
    with pytest.raises(RuntimeError, match="knowledge provision"):
        LocalEmbeddings(missing)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "status": "passed",
        "corpus": "synthetic two-page integration fixture, not real-corpus quality",
        "model": MODEL,
        "revision": REVISION,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device": "cpu",
        "max_tokens": config.max_tokens,
        "threads": config.threads,
        "batch_size": config.batch_size,
        "pages": ingestion.pages,
        "chunks": ingestion.chunks,
        "load_seconds": loaded,
        "ingestion_seconds": ingest_seconds,
        "chunks_per_second": ingestion.chunks / ingest_seconds,
        "queries": len(latencies),
        "query_mean_seconds": statistics.mean(latencies),
        "query_p95_seconds": sorted(latencies)[18],
        "peak_process_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        "available_memory_before_bytes": before,
        "network_isolation": os.environ.get("KNOWLEDGE_NETWORK_ISOLATION", "not OS-verified"),
        "restart_search_passed": True,
        "host_http_citations_passed": True,
    }
    destination = os.environ.get("KNOWLEDGE_INTEGRATION_REPORT")
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
