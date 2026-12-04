import logging
from unittest.mock import Mock

from smartllm_gateway.core.model_config import CHEAP_MODEL
from smartllm_gateway.core.schemas import QueryRequest
from smartllm_gateway.services.llm_provider import LLMResponse
from smartllm_gateway.services.query_analyzer import QueryAnalysis
from smartllm_gateway.services.query_validator import ValidationReason
from smartllm_gateway.services.request_service import (
    RequestService,
    RequestStatus,
)
from smartllm_gateway.services.routing_service import RoutingDecision
from smartllm_gateway.services.semantic_cache import CacheCandidate


class RecordingTelemetryRepository:
    def __init__(self):
        self.logs = []

    def save(self, log):
        self.logs.append(log)


class FailingTelemetryRepository:
    def save(self, log):
        raise RuntimeError("telemetry unavailable")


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
        routing_reason="test",
    )


def test_valid_cache_candidate_returns_cached_response():
    cache = Mock()
    cache.search.return_value = CacheCandidate(
        query="What is 10 times 10?",
        response="100",
        similarity=0.95,
    )

    router = Mock()
    executor = Mock()
    validator = Mock()
    validator.validate.return_value.accepted = True
    validator.validate.return_value.reason = ValidationReason.ACCEPTED

    service = RequestService(
        semantic_cache=cache,
        query_validator=validator,
        routing_service=router,
        model_executor=executor,
    )

    result = service.process(
        QueryRequest(query="Calculate 10 times 10.")
    )

    assert result.status == RequestStatus.CACHE_HIT
    assert result.response == "100"
    router.decide.assert_not_called()
    executor.execute.assert_not_called()


def test_cache_search_failure_falls_back_to_model(caplog):
    cache = Mock()
    cache.search.side_effect = RuntimeError("qdrant unavailable")

    router = Mock()
    router.decide.return_value = make_decision()

    executor = Mock()
    executor.execute.return_value = LLMResponse(
        content="Python is a programming language.",
        model_name="cheap",
        input_tokens=5,
        output_tokens=7,
        latency_ms=2.0,
    )

    cost_estimator = Mock()
    cost_estimator.estimate.return_value = 0.00001

    telemetry = RecordingTelemetryRepository()

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
        telemetry_repository=telemetry,
    )

    caplog.set_level(logging.ERROR)

    result = service.process(QueryRequest(query="What is Python?"))

    assert result.status == RequestStatus.CACHE_MISS
    assert result.response == "Python is a programming language."
    router.decide.assert_called_once()
    executor.execute.assert_called_once()
    assert "Semantic cache lookup failed" in caplog.text
    assert "qdrant unavailable" in caplog.text
    assert len(telemetry.logs) == 1


def test_cache_validation_failure_falls_back_to_model(caplog):
    cache = Mock()
    cache.search.return_value = CacheCandidate(
        query="What is 10 times 10?",
        response="100",
        similarity=0.95,
    )

    validator = Mock()
    validator.validate.side_effect = RuntimeError("validator unavailable")

    router = Mock()
    router.decide.return_value = make_decision()

    executor = Mock()
    executor.execute.return_value = LLMResponse(
        content="Python is a programming language.",
        model_name="cheap",
        input_tokens=5,
        output_tokens=7,
        latency_ms=2.0,
    )

    cost_estimator = Mock()
    cost_estimator.estimate.return_value = 0.00001

    service = RequestService(
        semantic_cache=cache,
        query_validator=validator,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
    )

    caplog.set_level(logging.ERROR)

    result = service.process(QueryRequest(query="What is Python?"))

    assert result.status == RequestStatus.CACHE_MISS
    assert result.response == "Python is a programming language."
    assert result.validation_reason is None
    router.decide.assert_called_once()
    executor.execute.assert_called_once()
    assert "Semantic cache validation failed" in caplog.text
    assert "validator unavailable" in caplog.text


def test_cache_storage_failure_returns_response_and_records_telemetry(caplog):
    cache = Mock()
    cache.search.return_value = None
    cache.store.side_effect = RuntimeError("disk full")

    router = Mock()
    router.decide.return_value = make_decision()

    executor = Mock()
    executor.execute.return_value = LLMResponse(
        content="Python is a programming language.",
        model_name="cheap",
        input_tokens=5,
        output_tokens=7,
        latency_ms=2.0,
    )

    cost_estimator = Mock()
    cost_estimator.estimate.return_value = 0.00001

    telemetry = RecordingTelemetryRepository()

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
        telemetry_repository=telemetry,
    )

    caplog.set_level(logging.ERROR)

    result = service.process(QueryRequest(query="What is Python?"))

    assert result.status == RequestStatus.CACHE_MISS
    assert result.response == "Python is a programming language."
    assert len(telemetry.logs) == 1
    assert telemetry.logs[0].status == "cache_miss"
    assert "Semantic cache storage failed" in caplog.text
    assert "disk full" in caplog.text


def test_number_mismatch_continues_to_routing():
    cache = Mock()
    cache.search.return_value = CacheCandidate(
        query="What is 10 times 10?",
        response="100",
        similarity=0.95,
    )

    validator = Mock()
    validator.validate.return_value.accepted = False
    validator.validate.return_value.reason = ValidationReason.NUMBER_MISMATCH

    routing_decision = make_decision()
    router = Mock()
    router.decide.return_value = routing_decision

    service = RequestService(
        semantic_cache=cache,
        query_validator=validator,
        routing_service=router,
    )

    result = service.process(
        QueryRequest(query="Calculate 10 times 20.")
    )

    assert result.status == RequestStatus.CACHE_MISS
    assert result.routing_decision == routing_decision
    assert result.validation_reason == ValidationReason.NUMBER_MISMATCH
    router.decide.assert_called_once()


def test_cache_disabled_skips_cache_lookup():
    cache = Mock()
    router = Mock()
    executor = Mock()
    cost_estimator = Mock()

    decision = RoutingDecision(
        analysis=QueryAnalysis(
            task_type="general",
            complexity_score=0.0,
            query_length=16,
            instruction_count=0,
            requires_reasoning=False,
            requires_code=False,
            requires_math=False,
        ),
        selected_model=CHEAP_MODEL,
        routing_reason="general_query",
    )

    router.decide.return_value = decision

    executor.execute.return_value = LLMResponse(
        content="Python is a programming language.",
        model_name="cheap",
        input_tokens=5,
        output_tokens=7,
        latency_ms=2.0,
    )

    cost_estimator.estimate.return_value = 0.00001

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
    )

    result = service.process(
        QueryRequest(query="What is Python?", use_cache=False)
    )

    cache.search.assert_not_called()
    cache.store.assert_not_called()
    router.decide.assert_called_once()
    executor.execute.assert_called_once()
    cost_estimator.estimate.assert_called_once()

    assert result.status == RequestStatus.CACHE_DISABLED
    assert result.response == "Python is a programming language."

def test_empty_cache_continues_to_routing():
    cache = Mock()
    cache.search.return_value = None

    router = Mock()
    router.decide.return_value = make_decision()

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
    )

    result = service.process(
        QueryRequest(query="What is Python?")
    )

    assert result.status == RequestStatus.CACHE_MISS
    assert result.validation_reason is None
    router.decide.assert_called_once()


def test_cache_hit_saves_telemetry_record():
    cache = Mock()
    cache.search.return_value = CacheCandidate(
        query="What is 10 times 10?",
        response="100",
        similarity=0.95,
    )

    validator = Mock()
    validator.validate.return_value.accepted = True
    validator.validate.return_value.reason = ValidationReason.ACCEPTED

    executor = Mock()
    telemetry = RecordingTelemetryRepository()

    service = RequestService(
        semantic_cache=cache,
        query_validator=validator,
        routing_service=Mock(),
        model_executor=executor,
        telemetry_repository=telemetry,
    )

    result = service.process(
        QueryRequest(query="Calculate 10 times 10.")
    )

    assert result.status == RequestStatus.CACHE_HIT
    assert len(telemetry.logs) == 1
    log = telemetry.logs[0]
    assert log.query == "Calculate 10 times 10."
    assert log.status == "cache_hit"
    assert log.cache_similarity == 0.95
    assert log.validation_reason == "accepted"
    executor.execute.assert_not_called()


def test_cache_miss_saves_telemetry_record():
    cache = Mock()
    cache.search.return_value = None

    router = Mock()
    router.decide.return_value = make_decision()

    executor = Mock()
    executor.execute.return_value = LLMResponse(
        content="42",
        model_name="cheap",
        input_tokens=4,
        output_tokens=1,
        latency_ms=1.5,
    )

    cost_estimator = Mock()
    cost_estimator.estimate.return_value = 0.000001

    telemetry = RecordingTelemetryRepository()

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
        telemetry_repository=telemetry,
    )

    result = service.process(QueryRequest(query="What is 6 times 7?"))

    assert result.status == RequestStatus.CACHE_MISS
    assert len(telemetry.logs) == 1
    log = telemetry.logs[0]
    assert log.query == "What is 6 times 7?"
    assert log.status == "cache_miss"
    assert log.selected_model == "cheap"
    assert log.input_tokens == 4
    assert log.output_tokens == 1
    assert log.estimated_cost == 0.000001


def test_cache_disabled_saves_telemetry_record():
    cache = Mock()

    router = Mock()
    router.decide.return_value = make_decision()

    executor = Mock()
    executor.execute.return_value = LLMResponse(
        content="Generated response",
        model_name="cheap",
        input_tokens=5,
        output_tokens=2,
        latency_ms=2.0,
    )

    cost_estimator = Mock()
    cost_estimator.estimate.return_value = 0.000002

    telemetry = RecordingTelemetryRepository()

    service = RequestService(
        semantic_cache=cache,
        routing_service=router,
        model_executor=executor,
        cost_estimator=cost_estimator,
        telemetry_repository=telemetry,
    )

    result = service.process(
        QueryRequest(query="Explain RAG.", use_cache=False)
    )

    assert result.status == RequestStatus.CACHE_DISABLED
    assert len(telemetry.logs) == 1
    log = telemetry.logs[0]
    assert log.query == "Explain RAG."
    assert log.status == "cache_disabled"
    assert log.selected_model == "cheap"


def test_telemetry_failure_does_not_prevent_successful_response(caplog):
    cache = Mock()
    cache.search.return_value = CacheCandidate(
        query="What is 10 times 10?",
        response="100",
        similarity=0.95,
    )

    validator = Mock()
    validator.validate.return_value.accepted = True
    validator.validate.return_value.reason = ValidationReason.ACCEPTED

    service = RequestService(
        semantic_cache=cache,
        query_validator=validator,
        routing_service=Mock(),
        telemetry_repository=FailingTelemetryRepository(),
    )

    caplog.set_level(logging.ERROR)

    result = service.process(
        QueryRequest(query="Calculate 10 times 10.")
    )

    assert result.status == RequestStatus.CACHE_HIT
    assert result.response == "100"
    assert "Failed to persist telemetry" in caplog.text
