from pydantic import BaseModel

from smartllm_gateway.services.request_service import RequestResult


class ChatResponse(BaseModel):
    response: str | None
    status: str
    selected_model: str | None = None
    routing_reason: str | None = None
    cache_similarity: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    estimated_cost: float | None = None

    @classmethod
    def from_result(cls, result: RequestResult) -> "ChatResponse":
        return cls(
            response=result.response,
            status=result.status.value,
            selected_model=(
                result.selected_model.name
                if result.selected_model else None
            ),
            routing_reason=(
                result.routing_decision.routing_reason
                if result.routing_decision else None
            ),
            cache_similarity=result.cache_similarity,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            estimated_cost=result.estimated_cost,
        )
