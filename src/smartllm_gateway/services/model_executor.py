from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
)
from smartllm_gateway.services.llm_provider import (
    LLMProvider,
    LLMResponse,
)
from smartllm_gateway.services.mock_llm_provider import MockLLMProvider
from smartllm_gateway.services.routing_service import RoutingDecision


class ModelExecutor:
    def __init__(
        self,
        cheap_provider: LLMProvider | None = None,
        expensive_provider: LLMProvider | None = None,
    ) -> None:
        self.providers: dict[str, LLMProvider] = {
            CHEAP_MODEL.name: cheap_provider or MockLLMProvider("cheap"),
            EXPENSIVE_MODEL.name: expensive_provider or MockLLMProvider("expensive"),
        }

    def execute(self, query: str, decision: RoutingDecision) -> LLMResponse:
        model_name = decision.selected_model.name

        provider = self.providers.get(model_name)

        if provider is None:
            raise ValueError(f"No provider registered for model: {model_name}")

        return provider.generate(query)
