from unittest.mock import Mock

import pytest

from smartllm_gateway.core.model_config import CHEAP_MODEL, EXPENSIVE_MODEL
from smartllm_gateway.services.llm_provider import LLMResponse
from smartllm_gateway.services.model_executor import ModelExecutor
from smartllm_gateway.services.query_analyzer import QueryAnalysis
from smartllm_gateway.services.routing_service import RoutingDecision


def make_decision(model):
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
        selected_model=model,
        routing_reason="test",
    )


def test_executor_uses_cheap_provider():
    cheap = Mock()
    expensive = Mock()

    cheap.generate.return_value = LLMResponse(
        content="Cheap answer",
        model_name="cheap",
        input_tokens=5,
        output_tokens=10,
        latency_ms=2.0,
    )

    executor = ModelExecutor(cheap_provider=cheap, expensive_provider=expensive)

    result = executor.execute("What is Python?", make_decision(CHEAP_MODEL))

    cheap.generate.assert_called_once_with("What is Python?")
    expensive.generate.assert_not_called()
    assert result.content == "Cheap answer"


def test_executor_uses_expensive_provider():
    cheap = Mock()
    expensive = Mock()

    expensive.generate.return_value = LLMResponse(
        content="Detailed answer",
        model_name="expensive",
        input_tokens=5,
        output_tokens=20,
        latency_ms=5.0,
    )

    executor = ModelExecutor(cheap_provider=cheap, expensive_provider=expensive)

    result = executor.execute(
        "Explain RAG architecture",
        make_decision(EXPENSIVE_MODEL),
    )

    expensive.generate.assert_called_once_with("Explain RAG architecture")
    cheap.generate.assert_not_called()
    assert result.content == "Detailed answer"


def test_executor_rejects_unknown_model():
    executor = ModelExecutor()

    unknown_model = CHEAP_MODEL.model_copy(update={"name": "unknown"})
    decision = make_decision(unknown_model)

    with pytest.raises(ValueError, match="No provider registered"):
        executor.execute("Hello", decision)
