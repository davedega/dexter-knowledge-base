"""Explicit real-corpus validation; never downloads model weights or changes source PDFs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import psutil
from dexter.chat import create_app
from dexter.conversation import ConversationService
from dexter.plugins import CapabilityGateway, register_plugins
from fastapi.testclient import TestClient

from dega_knowledge.cli import create_pipeline
from dega_knowledge.config import MODEL, REVISION, KnowledgeConfig
from dega_knowledge.evaluation import evaluate, load_cases
from dega_knowledge.plugin import KnowledgePlugin


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.corpus.is_dir():
        parser.error("Corpus must be an existing PDF directory")
    root = Path(__file__).resolve().parents[1]
    config = KnowledgeConfig.from_env()
    english_cases = load_cases(root / "evaluation/questions.json")
    dutch_cases = load_cases(root / "evaluation/questions.nl.json")
    before = psutil.virtual_memory().available
    started = time.perf_counter()
    pipeline = create_pipeline(config)
    load_seconds = time.perf_counter() - started
    print(f"Model loaded in {load_seconds:.2f}s; ingesting {args.corpus}", flush=True)
    started = time.perf_counter()
    ingestion = []
    for path in sorted(args.corpus.glob("*.pdf")):
        result = pipeline.ingest_pdf(path)
        ingestion.append(asdict(result))
        print(f"{result.source}: {result.pages} pages, {result.chunks} chunks", flush=True)
    if not ingestion:
        parser.error("No PDFs found")
    ingestion_seconds = time.perf_counter() - started
    english = evaluate(pipeline, english_cases)
    dutch = evaluate(pipeline, dutch_cases)
    latencies = []
    for index in range(20):
        started = time.perf_counter()
        pipeline.search(english_cases[index % len(english_cases)].question)
        latencies.append(time.perf_counter() - started)
    restarted = subprocess.run(
        [
            sys.executable,
            "-m",
            "dega_knowledge.cli",
            "search",
            english_cases[0].question,
            "--limit",
            "5",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    restarted_hits = json.loads(restarted.stdout)
    restart_passed = [(hit["chunk"]["source"], hit["chunk"]["page"]) for hit in restarted_hits] == [
        (hit.chunk.source, hit.chunk.page) for hit in pipeline.search(english_cases[0].question)
    ]
    gateway = CapabilityGateway()
    registry = register_plugins([KnowledgePlugin(lambda: pipeline)], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": f"In the book: {english_cases[0].question}"},
        )
        host_passed = response.status_code == 200 and any(
            citation["source"] == english_cases[0].expected_source
            and citation["page"] in english_cases[0].expected_pages
            for citation in response.json()["data"].get("citations", [])
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    new_chunks = sum(item["chunks"] for item in ingestion if not item["skipped"])
    report = {
        "status": (
            "passed"
            if english["recall_at_k"] >= 0.8 and restart_passed and host_passed
            else "failed"
        ),
        "model": MODEL,
        "revision": REVISION,
        "application_version": version("dega-dexter-knowledge-base"),
        "quality_gate": {"english_min_recall_at_5": 0.8, "dutch": "diagnostic_only"},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device": "cpu",
        "index_spec": json.loads(config.index_spec),
        "versions": {
            name: version(name)
            for name in ("torch", "sentence-transformers", "chromadb", "pymupdf")
        },
        "threads": config.threads,
        "batch_size": config.batch_size,
        "network_isolation": os.environ.get("KNOWLEDGE_NETWORK_ISOLATION", "not OS-verified"),
        "load_seconds": load_seconds,
        "ingestion": ingestion,
        "total_pages": sum(item["pages"] for item in ingestion),
        "total_chunks": sum(item["chunks"] for item in ingestion),
        "ingestion_seconds": ingestion_seconds,
        "new_chunks_per_second": new_chunks / ingestion_seconds if new_chunks else None,
        "english": english,
        "dutch": dutch,
        "queries": len(latencies),
        "query_mean_seconds": statistics.mean(latencies),
        "query_p95_seconds": sorted(latencies)[18],
        "peak_process_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        "available_memory_before_bytes": before,
        "memory_total_bytes": psutil.virtual_memory().total,
        "logical_cpus": os.cpu_count(),
        "disk_free_bytes_after": shutil.disk_usage(config.chroma_path).free,
        "index_bytes": sum(
            item.stat().st_size for item in config.chroma_path.rglob("*") if item.is_file()
        ),
        "restart_search_passed": restart_passed,
        "host_http_citations_passed": host_passed,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"English Recall@5={english['recall_at_k']:.0%}; "
        f"Dutch Recall@5={dutch['recall_at_k']:.0%}; report={args.report}",
        flush=True,
    )
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
