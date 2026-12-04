import pytest

from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
)
from smartllm_gateway.services.routing_service import RoutingService


def test_simple_query_routes_to_cheap_model():
    service = RoutingService()

    decision = service.decide("What is Python?")

    assert decision.selected_model == CHEAP_MODEL
    assert decision.routing_reason == "general_query"
    assert decision.analysis.task_type == "general"


def test_coding_query_routes_to_expensive_model():
    service = RoutingService()

    decision = service.decide("Write a Python function to sort a list.")

    assert decision.selected_model == EXPENSIVE_MODEL
    assert decision.routing_reason == "coding_required"
    assert decision.analysis.requires_code is True


def test_reasoning_query_routes_to_expensive_model():
    service = RoutingService()

    decision = service.decide("Compare two database architectures.")

    assert decision.selected_model == EXPENSIVE_MODEL
    assert decision.routing_reason == "reasoning_required"
    assert decision.analysis.requires_reasoning is True


@pytest.mark.parametrize(
    "query,expected_model,expected_reason",
    [
        ("What is the capital of France?", CHEAP_MODEL, "general_query"),
        ("Why is the sky blue?", CHEAP_MODEL, "general_query"),
        ("Why does ice float on water?", CHEAP_MODEL, "general_query"),
        ("Explain how Python works.", CHEAP_MODEL, "general_query"),
        ("Create a class schedule for next week.", CHEAP_MODEL, "general_query"),
        ("What is 2 + 2?", CHEAP_MODEL, "simple_arithmetic"),
        ("Calculate 10 multiplied by 10.", CHEAP_MODEL, "simple_arithmetic"),
        ("Calculate 15 multiplied by 23.", CHEAP_MODEL, "simple_arithmetic"),
        (
            "What is the square root of 81?",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "How many prime numbers are below 50?",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "Solve for x in the equation 3x - 7 = 14.",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "Calculate 2 + 3, then multiply the result by 4.",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "Calculate the area of a circle with radius 4.",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "Calculate the derivative of x squared.",
            EXPENSIVE_MODEL,
            "mathematical_reasoning_required",
        ),
        (
            "Fix this bug in my code.",
            EXPENSIVE_MODEL,
            "coding_required",
        ),
        (
            "Make this function faster.",
            EXPENSIVE_MODEL,
            "coding_required",
        ),
        (
            "Debug this Python script that fails on empty input.",
            EXPENSIVE_MODEL,
            "coding_required",
        ),
        (
            "What are the pros and cons of remote work?",
            EXPENSIVE_MODEL,
            "reasoning_required",
        ),
        (
            "Should we use PostgreSQL or MySQL?",
            EXPENSIVE_MODEL,
            "reasoning_required",
        ),
    ],
)
def test_routing_decisions_and_reasons(
    query,
    expected_model,
    expected_reason,
):
    decision = RoutingService().decide(query)

    assert decision.selected_model == expected_model
    assert decision.routing_reason == expected_reason
