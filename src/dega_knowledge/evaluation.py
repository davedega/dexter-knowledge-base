from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .pipeline import SearchPipeline


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    expected_source: str
    expected_pages: tuple[int, ...]


def load_cases(path: Path) -> list[EvaluationCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Evaluation file must contain a nonempty JSON array")
    cases = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation case must be an object")
        question = item.get("question")
        source = item.get("expected_source")
        pages = item.get("expected_pages")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Each evaluation case requires a nonblank question")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Each evaluation case requires an expected_source")
        if (
            not isinstance(pages, list)
            or not pages
            or any(type(page) is not int or page < 1 for page in pages)
        ):
            raise ValueError("Each evaluation case requires positive one-based expected_pages")
        cases.append(EvaluationCase(question, source, tuple(pages)))
    return cases


def evaluate(pipeline: SearchPipeline, cases: list[EvaluationCase], limit: int = 5) -> dict:
    if not cases or limit < 1:
        raise ValueError("Evaluation requires cases and a positive limit")
    results = []
    for case in cases:
        hits = pipeline.search(case.question, limit=limit)
        rank = next(
            (
                rank
                for rank, hit in enumerate(hits, start=1)
                if hit.chunk.source == case.expected_source
                and hit.chunk.page in case.expected_pages
            ),
            None,
        )
        results.append(
            {
                "question": case.question,
                "matched_rank": rank,
                "passed": rank is not None,
                "retrieved": [{"source": hit.chunk.source, "page": hit.chunk.page} for hit in hits],
            }
        )
    passed = sum(item["passed"] for item in results)
    return {
        "limit": limit,
        "passed": passed,
        "total": len(cases),
        "recall_at_k": passed / len(cases),
        "results": results,
    }
