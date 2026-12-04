from time import perf_counter

from smartllm_gateway.services.llm_provider import LLMResponse


class MockLLMProvider:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def generate(self, query: str) -> LLMResponse:
        start_time = perf_counter()

        content = (
            f"Mock response from {self.model_name} "
            f"for query: {query}"
        )

        latency_ms = (perf_counter() - start_time) * 1000

        return LLMResponse(
            content=content,
            model_name=self.model_name,
            input_tokens=len(query.split()),
            output_tokens=len(content.split()),
            latency_ms=latency_ms,
        )
