from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
)
from smartllm_gateway.services.model_router import ModelRouter
from smartllm_gateway.services.query_analyzer import QueryAnalyzer


def test_general_query_uses_cheap_model():
    analyzer = QueryAnalyzer()
    router = ModelRouter()

    analysis = analyzer.analyze("What is Python?")
    selected, reason = router.route(analysis)

    assert selected == CHEAP_MODEL
    assert reason == "general_query"

def test_reasoning_query_uses_expensive_model():
    analyzer = QueryAnalyzer()
    router = ModelRouter()

    analysis = analyzer.analyze("Compare two architectures.")
    selected, reason = router.route(analysis)

    assert selected == EXPENSIVE_MODEL
    assert reason == "reasoning_required"


def test_coding_query_uses_expensive_model():
    analyzer = QueryAnalyzer()
    router = ModelRouter()

    analysis = analyzer.analyze("Write a Python function.")
    selected, reason = router.route(analysis)

    assert selected == EXPENSIVE_MODEL
    assert reason == "coding_required"

def test_mathematical_reasoning_query_uses_expensive_model():
    analyzer = QueryAnalyzer()
    router = ModelRouter()

    analysis = analyzer.analyze("Calculate the derivative of x squared.")
    selected, reason = router.route(analysis)

    assert selected == EXPENSIVE_MODEL
    assert reason == "mathematical_reasoning_required"


def test_simple_arithmetic_uses_cheap_model():
    analyzer = QueryAnalyzer()
    router = ModelRouter()

    analysis = analyzer.analyze("Calculate 2 + 2.")
    selected, reason = router.route(analysis)

    assert selected == CHEAP_MODEL
    assert reason == "simple_arithmetic"
