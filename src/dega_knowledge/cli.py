from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from .config import KnowledgeConfig
from .embeddings import LocalEmbeddings, provision_model
from .evaluation import evaluate, load_cases
from .pipeline import KnowledgePipeline
from .vector_store import ChromaVectorStore


def create_pipeline(config: KnowledgeConfig) -> KnowledgePipeline:
    return KnowledgePipeline(LocalEmbeddings(config), ChromaVectorStore(config))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="knowledge")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("provision", help="Explicitly download the pinned BGE-M3 model")
    ingest = commands.add_parser("ingest", help="Index a PDF or directory of PDFs offline")
    ingest.add_argument("path", type=Path)
    search = commands.add_parser("search", help="Search the local index offline")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    check = commands.add_parser("evaluate", help="Evaluate source/page Recall@k offline")
    check.add_argument("path", type=Path)
    check.add_argument("--limit", type=int, default=5)
    check.add_argument("--min-recall", type=float, default=0.8)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = KnowledgeConfig.from_env()
        if args.command == "provision":
            print(provision_model(config))
            return
        if args.command == "ingest" and not args.path.exists():
            raise ValueError(f"PDF path does not exist: {args.path}")
        if args.command in ("search", "evaluate") and args.limit < 1:
            raise ValueError("--limit must be positive")
        if args.command == "evaluate" and not 0.8 <= args.min_recall <= 1:
            raise ValueError("--min-recall must be between 0.8 and 1; the quality gate is 80%")
        cases = load_cases(args.path) if args.command == "evaluate" else None
        pipeline = create_pipeline(config)
        if args.command == "ingest":
            results = (
                pipeline.ingest_directory(args.path)
                if args.path.is_dir()
                else [pipeline.ingest_pdf(args.path)]
            )
            print(json.dumps([asdict(item) for item in results], indent=2))
        elif args.command == "evaluate":
            assert cases is not None
            report = evaluate(pipeline, cases, args.limit)
            print(json.dumps(report, indent=2))
            raise SystemExit(0 if report["recall_at_k"] >= args.min_recall else 1)
        else:
            hits = pipeline.search(args.query, args.limit)
            print(json.dumps([asdict(hit) for hit in hits], indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"knowledge: {error}\n")


if __name__ == "__main__":
    main()
