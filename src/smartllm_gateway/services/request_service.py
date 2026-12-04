import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from smartllm_gateway.core.model_config import ModelConfig
from smartllm_gateway.core.schemas import QueryRequest
from smartllm_gateway.services.cost_estimator import CostEstimator
from smartllm_gateway.services.model_executor import ModelExecutor
from smartllm_gateway.services.query_validator import (
    QueryValidator,
    ValidationReason,
)
from smartllm_gateway.services.routing_service import (
    RoutingDecision,
    RoutingService,
)
from smartllm_gateway.services.semantic_cache import SemanticCache

if TYPE_CHECKING:
    from smartllm_gateway.database.telemetry_repository import (
        TelemetryRepository,
    )


logger = logging.getLogger(__name__)


class RequestStatus(str, Enum):
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    CACHE_DISABLED = "cache_disabled"


@dataclass
class RequestResult:
    status: RequestStatus
    response: str | None = None
    routing_decision: RoutingDecision | None = None
    cache_similarity: float | None = None
    validation_reason: ValidationReason | None = None
    selected_model: ModelConfig | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    estimated_cost: float | None = None


class RequestService:
    def __init__(
        self,
        semantic_cache: SemanticCache | None = None,
        query_validator: QueryValidator | None = None,
        routing_service: RoutingService | None = None,
        model_executor: ModelExecutor | None = None,
        cost_estimator: CostEstimator | None = None,
        telemetry_repository: "TelemetryRepository | None" = None,
    ):
        self.semantic_cache = semantic_cache
        self.query_validator = query_validator or QueryValidator()
        self.routing_service = routing_service or RoutingService()
        self.model_executor = model_executor or ModelExecutor()
        self.cost_estimator = cost_estimator or CostEstimator()
        self.telemetry_repository = telemetry_repository

    def _record_telemetry(self, query: str, result: RequestResult) -> None:
        if self.telemetry_repository is None:
            return

        try:
            from smartllm_gateway.database.telemetry import RequestLog

            log = RequestLog.from_request_result(query, result)
            self.telemetry_repository.save(log)
        except Exception:
            logger.exception("Failed to persist telemetry for request.")

    def process(self, request: QueryRequest) -> RequestResult:
        validation_reason = None

        if request.use_cache and self.semantic_cache is not None:
            try:
                candidate = self.semantic_cache.search(request.query)
            except Exception:
                logger.exception(
                    "Semantic cache lookup failed; continuing without cache."
                )
                candidate = None

            if candidate is not None:
                try:
                    validation = self.query_validator.validate(
                        incoming_query=request.query,
                        cached_query=candidate.query,
                    )
                except Exception:
                    logger.exception(
                        "Semantic cache validation failed; "
                        "continuing without cache."
                    )
                else:
                    if validation.accepted:
                        result = RequestResult(
                            status=RequestStatus.CACHE_HIT,
                            response=candidate.response,
                            cache_similarity=candidate.similarity,
                            validation_reason=validation.reason,
                        )
                        self._record_telemetry(request.query, result)
                        return result

                    validation_reason = validation.reason

        routing_decision = self.routing_service.decide(request.query)

        llm_response = self.model_executor.execute(
            query=request.query,
            decision=routing_decision,
        )

        estimated_cost = self.cost_estimator.estimate(
            model=routing_decision.selected_model,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
        )

        if request.use_cache and self.semantic_cache is not None:
            try:
                self.semantic_cache.store(
                    query=request.query,
                    response=llm_response.content,
                )
            except Exception:
                logger.exception(
                    "Semantic cache storage failed; "
                    "returning generated response."
                )

        result = RequestResult(
            status=(
                RequestStatus.CACHE_MISS
                if request.use_cache and self.semantic_cache is not None
                else RequestStatus.CACHE_DISABLED
            ),
            response=llm_response.content,
            routing_decision=routing_decision,
            validation_reason=validation_reason,
            selected_model=routing_decision.selected_model,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            latency_ms=llm_response.latency_ms,
            estimated_cost=estimated_cost,
        )
        self._record_telemetry(request.query, result)
        return result
