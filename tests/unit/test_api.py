import asyncio
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

import smartllm_gateway.main
from smartllm_gateway.api.dependencies import get_request_service
from smartllm_gateway.core.config import settings
from smartllm_gateway.core.model_config import CHEAP_MODEL
from smartllm_gateway.core.schemas import QueryRequest
from smartllm_gateway.main import create_app
from smartllm_gateway.services.query_analyzer import QueryAnalysis
from smartllm_gateway.services.request_service import (
    RequestResult,
    RequestStatus,
)
from smartllm_gateway.services.routing_service import RoutingDecision


def make_decision():
    return RoutingDecision(
        analysis=QueryAnalysis(
            task_type="general",
            complexity_score=0.0,
            query_length=10,
            instruction_count=0,
            requires_reasoning=False,
            requires_code=False,
            requires_math=False,
        ),
        selected_model=CHEAP_MODEL,
        routing_reason="general_query",
    )


class FakeRequestService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.requests = []

    def process(self, request):
        self.requests.append(request)

        if self.error is not None:
            raise self.error

        return self.result


def make_client(service):
    app = create_app()
    app.dependency_overrides[get_request_service] = lambda: service
    return TestClient(app)


def test_health_endpoint_returns_success():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "smartllm-gateway",
    }


def test_app_uses_configured_metadata():
    app = create_app()

    assert app.title == settings.app_name
    assert app.version == settings.app_version
    assert app.description == settings.app_description
    assert app.debug == settings.debug


def test_chat_endpoint_returns_response_metadata():
    result = RequestResult(
        status=RequestStatus.CACHE_MISS,
        response="Generated response",
        routing_decision=make_decision(),
        selected_model=CHEAP_MODEL,
        input_tokens=10,
        output_tokens=20,
        latency_ms=150.5,
        estimated_cost=0.0000135,
    )
    service = FakeRequestService(result=result)
    client = make_client(service)

    response = client.post(
        "/api/v1/chat",
        json={"query": "What is Python?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "response": "Generated response",
        "status": "cache_miss",
        "selected_model": "cheap",
        "routing_reason": "general_query",
        "cache_similarity": None,
        "input_tokens": 10,
        "output_tokens": 20,
        "latency_ms": 150.5,
        "estimated_cost": 0.0000135,
    }
    assert service.requests == [QueryRequest(query="What is Python?")]


def test_chat_cache_hit_exposes_null_model_metrics():
    result = RequestResult(
        status=RequestStatus.CACHE_HIT,
        response="Cached response",
        cache_similarity=0.95,
    )
    service = FakeRequestService(result=result)
    client = make_client(service)

    response = client.post(
        "/api/v1/chat",
        json={"query": "What is Python?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "response": "Cached response",
        "status": "cache_hit",
        "selected_model": None,
        "routing_reason": None,
        "cache_similarity": 0.95,
        "input_tokens": None,
        "output_tokens": None,
        "latency_ms": None,
        "estimated_cost": None,
    }


def test_chat_rejects_invalid_request():
    service = FakeRequestService(result=RequestResult(status=RequestStatus.CACHE_HIT))
    client = make_client(service)

    response = client.post(
        "/api/v1/chat",
        json={"query": "   "},
    )

    assert response.status_code == 422
    assert service.requests == []


def test_chat_processing_failure_returns_generic_error_and_logs(caplog):
    service = FakeRequestService(error=RuntimeError("secret model failure"))
    client = make_client(service)

    caplog.set_level(logging.ERROR)

    response = client.post(
        "/api/v1/chat",
        json={"query": "What is Python?"},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Request processing failed."}
    assert "secret model failure" not in response.text
    assert "Failed to process request" in caplog.text


def test_lifespan_initializes_and_closes_shared_services(monkeypatch):
    closed = []

    class FakeEmbeddingService:
        pass

    class FakeSemanticCache:
        def __init__(self, embedding_service):
            self.embedding_service = embedding_service

        def close(self):
            closed.append(True)

    class FakeRequestService:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(
        smartllm_gateway.main,
        "EmbeddingService",
        FakeEmbeddingService,
    )
    monkeypatch.setattr(
        smartllm_gateway.main,
        "SemanticCache",
        FakeSemanticCache,
    )
    monkeypatch.setattr(smartllm_gateway.main, "QueryValidator", lambda: object())
    monkeypatch.setattr(smartllm_gateway.main, "RoutingService", lambda: object())
    monkeypatch.setattr(smartllm_gateway.main, "ModelExecutor", lambda: object())
    monkeypatch.setattr(smartllm_gateway.main, "CostEstimator", lambda: object())
    monkeypatch.setattr(
        smartllm_gateway.main,
        "TelemetryRepository",
        lambda: object(),
    )
    monkeypatch.setattr(
        smartllm_gateway.main,
        "RequestService",
        FakeRequestService,
    )

    app = FastAPI()

    async def run_lifespan():
        async with smartllm_gateway.main.lifespan(app):
            assert isinstance(app.state.request_service, FakeRequestService)
            assert isinstance(
                app.state.request_service.kwargs["semantic_cache"],
                FakeSemanticCache,
            )

    asyncio.run(run_lifespan())

    assert closed == [True]
