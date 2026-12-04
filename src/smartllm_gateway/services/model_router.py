from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
    ModelConfig,
)
from smartllm_gateway.services.query_analyzer import QueryAnalysis


class ModelRouter:
    def __init__(
        self,
        cheap_model: ModelConfig = CHEAP_MODEL,
        expensive_model: ModelConfig = EXPENSIVE_MODEL,
        complexity_threshold: float = 0.4,
    ):
        self.cheap_model = cheap_model
        self.expensive_model = expensive_model
        self.complexity_threshold = complexity_threshold

    def route(self, analysis: QueryAnalysis) -> tuple[ModelConfig, str]:
        if analysis.requires_code:
            return self.expensive_model, "coding_required"

        if analysis.requires_reasoning:
            if analysis.requires_math:
                return (
                    self.expensive_model,
                    "mathematical_reasoning_required",
                )

            return self.expensive_model, "reasoning_required"

        if analysis.requires_math:
            return self.cheap_model, "simple_arithmetic"

        if analysis.complexity_score >= self.complexity_threshold:
            return self.expensive_model, "complexity_threshold_exceeded"

        return self.cheap_model, "general_query"
