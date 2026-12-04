from smartllm_gateway.services.llm_provider import (
    LLMProvider,
    LLMResponse,
)
from smartllm_gateway.services.mock_llm_provider import MockLLMProvider


def test_mock_provider_returns_llm_response():
    provider = MockLLMProvider(model_name="cheap")

    result = provider.generate("What is Python?")

    assert isinstance(result, LLMResponse)
    assert result.model_name == "cheap"
    assert result.content
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    assert result.latency_ms >= 0


def test_mock_provider_implements_llm_protocol():
    provider: LLMProvider = MockLLMProvider(model_name="expensive")

    result = provider.generate("Explain RAG.")

    assert result.model_name == "expensive"
