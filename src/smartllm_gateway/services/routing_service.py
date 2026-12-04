from dataclasses import dataclass

from smartllm_gateway.core.model_config import ModelConfig
from smartllm_gateway.services.model_router import ModelRouter
from smartllm_gateway.services.query_analyzer import (
    QueryAnalysis,
    QueryAnalyzer,
)


@dataclass
class RoutingDecision:
    analysis: QueryAnalysis
    selected_model: ModelConfig
    routing_reason: str

class RoutingService:
    def __init__(
        self,
        analyzer: QueryAnalyzer | None = None,
        router: ModelRouter | None = None,
    ):
        self.analyzer = analyzer or QueryAnalyzer()
        self.router = router or ModelRouter()

    def decide(self, query: str) -> RoutingDecision:
        analysis = self.analyzer.analyze(query)
        selected_model, routing_reason = self.router.route(analysis)

        return RoutingDecision(
            analysis=analysis,
            selected_model=selected_model,
	    routing_reason=routing_reason,
        )
