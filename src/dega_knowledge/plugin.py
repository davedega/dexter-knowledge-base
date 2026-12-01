from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from dexter.plugins import AgentContext, PluginManifest

from .config import KnowledgeConfigurationError
from .embeddings import LocalEmbeddingError, QueryTooLongError
from .pipeline import SearchPipeline

logger = logging.getLogger(__name__)

MESSAGES = {
    "en": {
        "empty": "Please ask a question about the indexed documents.",
        "missing": "I could not find evidence in the indexed documents.",
        "invalid": "The question cannot be searched. Please shorten it and try again.",
        "unavailable": "The local knowledge service is unavailable. Please contact its operator.",
        "found": "I found these relevant passages:",
        "page": "page",
    },
    "nl": {
        "empty": "Stel een vraag over de geindexeerde documenten.",
        "missing": "Ik kon geen bewijs vinden in de geindexeerde documenten.",
        "invalid": "De vraag kan niet worden doorzocht. Maak deze korter en probeer opnieuw.",
        "unavailable": (
            "De lokale kennisdienst is niet beschikbaar. Neem contact op met de beheerder."
        ),
        "found": "Ik heb deze relevante passages gevonden:",
        "page": "pagina",
    },
}


def _pipeline() -> SearchPipeline:
    from .cli import create_pipeline
    from .config import KnowledgeConfig

    return create_pipeline(KnowledgeConfig.from_env())


class KnowledgePlugin:
    manifest = PluginManifest(
        name="dega-knowledge-base",
        handled_intents=("document_question",),
        keywords={
            "document_question": (
                "document",
                "documents",
                "pdf",
                "book",
                "books",
                "knowledge base",
                "documenten",
                "boek",
                "boeken",
                "kennisbank",
                "hermes",
                "trismegistus",
            )
        },
    )

    def __init__(self, pipeline_factory: Callable[[], SearchPipeline] = _pipeline) -> None:
        self._pipeline_factory = pipeline_factory
        self._pipeline: SearchPipeline | None = None
        self._lock = threading.Lock()

    def execute(self, payload: dict[str, Any], context: AgentContext) -> dict[str, Any]:
        messages = MESSAGES["nl" if context.language == "nl" else "en"]
        question = payload.get("message", "")
        if not isinstance(question, str) or not question.strip():
            return self._output(messages["empty"], [], "invalid_query")
        try:
            # The host can execute different sessions concurrently; bound CPU inference to one.
            with self._lock:
                if self._pipeline is None:
                    self._pipeline = self._pipeline_factory()
                results = self._pipeline.search(question.strip(), limit=5)
        except QueryTooLongError:
            logger.warning("Query exceeds token budget request_id=%s", context.request_id)
            return self._output(messages["invalid"], [], "query_too_long")
        except (KnowledgeConfigurationError, LocalEmbeddingError) as error:
            logger.error(
                "Local embedding failure request_id=%s reason=%s", context.request_id, error
            )
            return self._output(messages["unavailable"], [], "retrieval_unavailable")
        except Exception as error:
            logger.error(
                "Local retrieval failed request_id=%s error_type=%s; check pinned model cache, "
                "index permissions and KNOWLEDGE_* configuration with the knowledge CLI",
                context.request_id,
                type(error).__name__,
            )
            return self._output(messages["unavailable"], [], "retrieval_unavailable")
        citations = [
            {
                "source": hit.chunk.source,
                "page": hit.chunk.page,
                "text": hit.chunk.text,
                "distance": hit.distance,
            }
            for hit in results
        ]
        if not citations:
            return self._output(messages["missing"], [])
        passages = [
            f"[{index}] {item['source']}, {messages['page']} {item['page']}: {item['text']}"
            for index, item in enumerate(citations, start=1)
        ]
        return self._output("\n\n".join([messages["found"], *passages]), citations)

    @staticmethod
    def _output(
        response: str, citations: list[dict[str, Any]], error: str | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"citations": citations}
        if error is not None:
            data["error"] = error
        return {
            "response": response,
            "intent": "document_question",
            "data": data,
            "continue_conversation": False,
        }
