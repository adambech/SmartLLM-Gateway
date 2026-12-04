from smartllm_gateway.core.model_config import CHEAP_MODEL
from smartllm_gateway.services.query_validator import ValidationReason
from smartllm_gateway.services.request_service import (
    RequestResult,
    RequestStatus,
)
from smartllm_gateway.services.routing_service import (
    QueryAnalysis,
    RoutingDecision,
)
from smartllm_gateway.database.telemetry import RequestLog


def test_cache_hit_creates_log_without_model_metrics():
    result = RequestResult(
        status=RequestStatus.CACHE_HIT,
        response="Cached response",
        cache_similarity=0.95,
        validation_reason=ValidationReason.ACCEPTED,
    )

    log = RequestLog.from_request_result("What is Python?", result)

    assert log.status == "cache_hit"
    assert log.selected_model is None
    assert log.routing_reason is None
    assert log.input_tokens is None
    assert log.output_tokens is None
    assert log.estimated_cost is None
    assert log.cache_similarity == 0.95
    assert log.validation_reason == "accepted"


def test_cache_miss_creates_log_with_model_metrics():
    analysis = QueryAnalysis(
        task_type="general",
        complexity_score=0.0,
        query_length=3,
        instruction_count=0,
        requires_reasoning=False,
        requires_code=False,
        requires_math=False,
    )

    decision = RoutingDecision(
        analysis=analysis,
        selected_model=CHEAP_MODEL,
        routing_reason="general_query",
    )

    result = RequestResult(
        status=RequestStatus.CACHE_MISS,
        response="Generated response",
        routing_decision=decision,
        selected_model=CHEAP_MODEL,
        input_tokens=10,
        output_tokens=20,
        latency_ms=150.5,
        estimated_cost=0.0000135,
    )

    log = RequestLog.from_request_result("What is Python?", result)

    assert log.status == "cache_miss"
    assert log.selected_model == "cheap"
    assert log.routing_reason == "general_query"
    assert log.input_tokens == 10
    assert log.output_tokens == 20
    assert log.latency_ms == 150.5
    assert log.estimated_cost == 0.0000135


def test_cache_disabled_creates_log_without_cache_similarity():
    result = RequestResult(
        status=RequestStatus.CACHE_DISABLED,
        response="Generated response",
        selected_model=CHEAP_MODEL,
        input_tokens=5,
        output_tokens=10,
        latency_ms=100.0,
        estimated_cost=0.00000675,
    )

    log = RequestLog.from_request_result("Explain RAG", result)

    assert log.status == "cache_disabled"
    assert log.cache_similarity is None
    assert log.selected_model == "cheap"
