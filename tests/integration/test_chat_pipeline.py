import logging
import sqlite3
from dataclasses import dataclass
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from smartllm_gateway.api.dependencies import get_request_service
from smartllm_gateway.core.config import settings
from smartllm_gateway.database.telemetry_repository import TelemetryRepository
from smartllm_gateway.main import create_app
from smartllm_gateway.services.cost_estimator import CostEstimator
from smartllm_gateway.services.model_executor import ModelExecutor
from smartllm_gateway.services.query_validator import QueryValidator
from smartllm_gateway.services.request_service import RequestService
from smartllm_gateway.services.routing_service import RoutingService
from smartllm_gateway.services.semantic_cache import SemanticCache


class FixedEmbeddingService:
    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class FailingEmbeddingService:
    def embed(self, text: str) -> list[float]:
        raise RuntimeError("embedding model unavailable")

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding model unavailable")


@dataclass
class IntegrationHarness:
    client: TestClient
    cache: SemanticCache
    telemetry: TelemetryRepository
    service: RequestService


def fetch_request_logs(repository: TelemetryRepository) -> list[dict]:
    with sqlite3.connect(repository.database_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                query,
                status,
                selected_model,
                routing_reason,
                input_tokens,
                output_tokens,
                latency_ms,
                estimated_cost,
                cache_similarity,
                validation_reason
            FROM request_logs
            ORDER BY rowid
            """
        ).fetchall()

    return [dict(row) for row in rows]


@pytest.fixture
def harness(tmp_path, monkeypatch) -> IntegrationHarness:
    monkeypatch.setattr(
        settings,
        "qdrant_storage_path",
        tmp_path / "qdrant",
    )
    monkeypatch.setattr(
        settings,
        "qdrant_collection_name",
        "integration_cache",
    )
    monkeypatch.setattr(settings, "embedding_dimension", 3)
    monkeypatch.setattr(settings, "cache_similarity_threshold", 0.90)

    cache = SemanticCache(
        embedding_service=FixedEmbeddingService(),
    )
    telemetry = TelemetryRepository(tmp_path / "telemetry.db")
    service = RequestService(
        semantic_cache=cache,
        query_validator=QueryValidator(),
        routing_service=RoutingService(),
        model_executor=ModelExecutor(),
        cost_estimator=CostEstimator(),
        telemetry_repository=telemetry,
    )

    app = create_app()
    app.dependency_overrides[get_request_service] = lambda: service

    try:
        yield IntegrationHarness(
            client=TestClient(app),
            cache=cache,
            telemetry=telemetry,
            service=service,
        )
    finally:
        cache.close()


def test_first_request_is_cache_miss_and_creates_telemetry(harness):
    response = harness.client.post(
        "/api/v1/chat",
        json={"query": "What is Python?"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["selected_model"] is not None
    assert body["routing_reason"] is not None
    assert body["input_tokens"] > 0
    assert body["output_tokens"] > 0
    assert body["latency_ms"] >= 0
    assert body["estimated_cost"] is not None
    assert body["estimated_cost"] > 0

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["query"] == "What is Python?"
    assert logs[0]["status"] == "cache_miss"
    assert logs[0]["selected_model"] == body["selected_model"]


def test_repeated_request_is_cache_hit_and_bypasses_model_execution(harness):
    executor = harness.service.model_executor

    with patch.object(
        executor,
        "execute",
        wraps=executor.execute,
    ) as execute:
        first_response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is Python?"},
        )
        second_response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is Python?"},
        )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert execute.call_count == 1

    first_body = first_response.json()
    second_body = second_response.json()

    assert first_body["status"] == "cache_miss"
    assert second_body["status"] == "cache_hit"
    assert second_body["response"] == first_body["response"]
    assert second_body["selected_model"] is None
    assert second_body["routing_reason"] is None
    assert second_body["cache_similarity"] == pytest.approx(1.0)
    assert second_body["input_tokens"] is None
    assert second_body["output_tokens"] is None
    assert second_body["latency_ms"] is None
    assert second_body["estimated_cost"] is None

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 2
    assert [log["status"] for log in logs] == ["cache_miss", "cache_hit"]


def test_cache_validation_rejection_executes_and_logs_request(harness):
    harness.cache.store(
        "What is 10 times 10?",
        "Cached answer that must not be reused.",
    )

    response = harness.client.post(
        "/api/v1/chat",
        json={"query": "What is 10 times 20?"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["response"] != "Cached answer that must not be reused."
    assert body["response"].startswith("Mock response from")
    assert body["selected_model"] is not None

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["query"] == "What is 10 times 20?"
    assert logs[0]["status"] == "cache_miss"
    assert logs[0]["validation_reason"] == "number_mismatch"


def test_cache_entity_mismatch_executes_and_logs_request(harness):
    cached_response = "Cached answer that must not be reused."
    harness.cache.store(
        "What is the capital of Algeria?",
        cached_response,
    )
    executor = harness.service.model_executor

    with patch.object(
        executor,
        "execute",
        wraps=executor.execute,
    ) as execute:
        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is the capital of Morocco?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["response"] != cached_response
    assert body["response"].startswith("Mock response from")
    assert body["selected_model"] is not None
    execute.assert_called_once()

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["query"] == "What is the capital of Morocco?"
    assert logs[0]["status"] == "cache_miss"
    assert logs[0]["validation_reason"] == "entity_mismatch"


def test_cache_entity_match_allows_hit_and_bypasses_model_execution(harness):
    cached_response = "Cached answer for Algeria's capital."
    harness.cache.store(
        "What is the capital of Algeria?",
        cached_response,
    )
    executor = harness.service.model_executor

    with patch.object(
        executor,
        "execute",
        wraps=executor.execute,
    ) as execute:
        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "Which city is the capital of Algeria?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_hit"
    assert body["response"] == cached_response
    assert body["cache_similarity"] == pytest.approx(1.0)
    execute.assert_not_called()

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["status"] == "cache_hit"
    assert logs[0]["validation_reason"] == "accepted"


def test_cache_intent_mismatch_executes_and_logs_request(harness):
    cached_response = "Cached answer that must not be reused."
    harness.cache.store(
        "When was Python created?",
        cached_response,
    )
    executor = harness.service.model_executor

    with patch.object(
        executor,
        "execute",
        wraps=executor.execute,
    ) as execute:
        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "Who created Python?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["response"] != cached_response
    assert body["response"].startswith("Mock response from")
    assert body["selected_model"] is not None
    execute.assert_called_once()

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["query"] == "Who created Python?"
    assert logs[0]["status"] == "cache_miss"
    assert logs[0]["validation_reason"] == "intent_mismatch"


def test_cache_intent_match_allows_hit_and_bypasses_model_execution(harness):
    cached_response = "Cached answer for Python's creator."
    harness.cache.store(
        "Who founded Python?",
        cached_response,
    )
    executor = harness.service.model_executor

    with patch.object(
        executor,
        "execute",
        wraps=executor.execute,
    ) as execute:
        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "Who created Python?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_hit"
    assert body["response"] == cached_response
    assert body["cache_similarity"] == pytest.approx(1.0)
    execute.assert_not_called()

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["status"] == "cache_hit"
    assert logs[0]["validation_reason"] == "accepted"


def test_cache_storage_failure_returns_200_and_records_telemetry(
    harness,
    caplog,
):
    with patch.object(
        harness.cache,
        "store",
        side_effect=RuntimeError("disk full"),
    ):
        caplog.set_level(logging.ERROR)

        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is Python?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["response"].startswith("Mock response from")
    assert "Semantic cache storage failed" in caplog.text
    assert "disk full" in caplog.text

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["status"] == "cache_miss"


def test_embedding_failure_falls_back_to_model(
    tmp_path,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(
        settings,
        "qdrant_storage_path",
        tmp_path / "embedding_failure_qdrant",
    )
    monkeypatch.setattr(
        settings,
        "qdrant_collection_name",
        "embedding_failure_cache",
    )
    monkeypatch.setattr(settings, "embedding_dimension", 3)
    monkeypatch.setattr(settings, "cache_similarity_threshold", 0.90)

    cache = SemanticCache(
        embedding_service=FailingEmbeddingService(),
    )
    telemetry = TelemetryRepository(tmp_path / "telemetry.db")
    service = RequestService(
        semantic_cache=cache,
        query_validator=QueryValidator(),
        routing_service=RoutingService(),
        model_executor=ModelExecutor(),
        cost_estimator=CostEstimator(),
        telemetry_repository=telemetry,
    )

    app = create_app()
    app.dependency_overrides[get_request_service] = lambda: service

    try:
        caplog.set_level(logging.ERROR)

        response = TestClient(app).post(
            "/api/v1/chat",
            json={"query": "What is Python?"},
        )

        assert response.status_code == 200

        body = response.json()
        assert body["status"] == "cache_miss"
        assert body["response"].startswith("Mock response from")
        assert "Semantic cache lookup failed" in caplog.text
        assert "embedding model unavailable" in caplog.text

        logs = fetch_request_logs(telemetry)
        assert len(logs) == 1
        assert logs[0]["status"] == "cache_miss"
    finally:
        cache.close()


def test_cache_disabled_bypasses_cache_and_executes_model(harness):
    with (
        patch.object(
            harness.cache,
            "search",
            wraps=harness.cache.search,
        ) as search,
        patch.object(
            harness.cache,
            "store",
            wraps=harness.cache.store,
        ) as store,
    ):
        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is Python?", "use_cache": False},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_disabled"
    assert body["response"].startswith("Mock response from")
    assert body["selected_model"] is not None
    assert body["estimated_cost"] is not None

    search.assert_not_called()
    store.assert_not_called()

    logs = fetch_request_logs(harness.telemetry)
    assert len(logs) == 1
    assert logs[0]["query"] == "What is Python?"
    assert logs[0]["status"] == "cache_disabled"


def test_telemetry_failure_does_not_interrupt_request(harness, caplog):
    def fail_to_save(log):
        raise sqlite3.OperationalError("simulated telemetry failure")

    with patch.object(
        harness.telemetry,
        "save",
        side_effect=fail_to_save,
    ):
        caplog.set_level(logging.ERROR)

        response = harness.client.post(
            "/api/v1/chat",
            json={"query": "What is Python?"},
        )

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "cache_miss"
    assert body["response"].startswith("Mock response from")
    assert body["selected_model"] is not None
    assert "Failed to persist telemetry" in caplog.text
    assert "simulated telemetry failure" in caplog.text

    logs = fetch_request_logs(harness.telemetry)
    assert logs == []
