import logging
from importlib.metadata import entry_points
from unittest.mock import Mock

from dexter.chat import create_app
from dexter.conversation import ConversationService
from dexter.plugins import AgentContext, CapabilityGateway, discover_plugins, register_plugins
from dexter.runtime import build_app
from fastapi.testclient import TestClient

from dega_knowledge.embeddings import LocalEmbeddingError, QueryTooLongError
from dega_knowledge.models import DocumentChunk, SearchResult
from dega_knowledge.plugin import KnowledgePlugin


def hit():
    return SearchResult(DocumentChunk("id", "Grounded evidence.", "book.pdf", 7, 0, "sha"), 0.1)


def context(language="en"):
    return AgentContext("request", "session", language, {}, {})


def test_real_entry_point_discovery_and_host_registration():
    discovered = entry_points(group="dexter.plugins")
    assert any(item.name == "dega-knowledge-base" for item in discovered)
    plugins = discover_plugins(["dega-knowledge-base"])
    registry = register_plugins(plugins, CapabilityGateway())
    assert registry.capabilities_for("dega-knowledge-base") == set()


def test_host_startup_discovers_plugin_without_loading_model(monkeypatch):
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "dega-knowledge-base")
    with TestClient(build_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_http_routing_session_language_and_citations():
    pipeline = Mock()
    pipeline.search.return_value = [hit()]
    factory = Mock(return_value=pipeline)
    plugin = KnowledgePlugin(factory)
    gateway = CapabilityGateway()
    registry = register_plugins([plugin], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat", json={**session, "message": "Zoek in dit boek", "language": "nl"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["intent"] == "document_question"
        assert body["continue_conversation"] is False
        assert body["data"]["citations"][0]["page"] == 7
        assert body["data"]["citations"][0]["source"] == "book.pdf"
        assert "pagina 7" in body["response"]
        again = client.post("/api/chat", json={**session, "message": "search the book"})
        assert again.status_code == 200
        denied = client.post(
            "/api/chat", json={**session, "session_token": "x" * 32, "message": "book"}
        )
        assert denied.status_code == 401
    factory.assert_called_once()


def test_errors_are_logged_and_explicit_without_leaking_text(caplog):
    pipeline = Mock()
    pipeline.search.side_effect = RuntimeError("private document text")
    plugin = KnowledgePlugin(lambda: pipeline)
    with caplog.at_level(logging.ERROR):
        body = plugin.execute({"message": "private query"}, context())
    assert body["data"]["error"] == "retrieval_unavailable"
    assert "request_id=request" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "private" not in caplog.text
    assert "private" not in str(body)


def test_empty_input_and_no_results():
    pipeline = Mock()
    pipeline.search.return_value = []
    plugin = KnowledgePlugin(lambda: pipeline)
    assert plugin.execute({"message": ""}, context())["data"]["error"] == "invalid_query"
    assert plugin.execute({"message": "book"}, context())["data"]["citations"] == []


def test_query_limit_is_distinguished_from_broken_configuration(caplog):
    pipeline = Mock()
    pipeline.search.side_effect = QueryTooLongError("too long")
    plugin = KnowledgePlugin(lambda: pipeline)
    assert plugin.execute({"message": "book"}, context())["data"]["error"] == "query_too_long"
    pipeline.search.side_effect = ValueError("bad private configuration")
    with caplog.at_level(logging.ERROR):
        result = plugin.execute({"message": "book"}, context())
    assert result["data"]["error"] == "retrieval_unavailable"
    assert "private" not in caplog.text


def test_safe_model_diagnostic_reaches_operator_logs(caplog):
    factory = Mock(side_effect=LocalEmbeddingError("Model unavailable: run knowledge provision"))
    with caplog.at_level(logging.ERROR):
        result = KnowledgePlugin(factory).execute({"message": "book"}, context())
    assert result["data"]["error"] == "retrieval_unavailable"
    assert "run knowledge provision" in caplog.text
    assert "knowledge provision" not in result["response"]
