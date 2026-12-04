from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from smartllm_gateway.services.request_service import RequestResult


@dataclass
class RequestLog:
    request_id: str
    query: str
    status: str
    selected_model: str | None
    routing_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float | None
    estimated_cost: float | None
    cache_similarity: float | None
    validation_reason: str | None
    created_at: datetime

    @classmethod
    def from_request_result(
        cls,
        query: str,
        result: RequestResult,
    ) -> "RequestLog":
        return cls(
            request_id=str(uuid4()),
            query=query,
            status=result.status.value,
            selected_model=(
                result.selected_model.name
                if result.selected_model else None
            ),
            routing_reason=(
                result.routing_decision.routing_reason
                if result.routing_decision else None
            ),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            estimated_cost=result.estimated_cost,
            cache_similarity=result.cache_similarity,
            validation_reason=(
                result.validation_reason.value
                if result.validation_reason else None
            ),
            created_at=datetime.now(timezone.utc),
        )
