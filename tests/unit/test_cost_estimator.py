import pytest

from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
)
from smartllm_gateway.services.cost_estimator import CostEstimator


def test_estimate_cheap_model_cost():
    estimator = CostEstimator()

    cost = estimator.estimate(
        model=CHEAP_MODEL,
        input_tokens=1000,
        output_tokens=500,
    )

    expected = (1000 / 1_000_000 * 0.15) + (
        500 / 1_000_000 * 0.60
    )

    assert cost == pytest.approx(expected)


def test_estimate_expensive_model_cost():
    estimator = CostEstimator()

    cost = estimator.estimate(
        model=EXPENSIVE_MODEL,
        input_tokens=1000,
        output_tokens=500,
    )

    expected = (1000 / 1_000_000 * 2.50) + (
        500 / 1_000_000 * 10.00
    )

    assert cost == pytest.approx(expected)


def test_zero_tokens_produce_zero_cost():
    estimator = CostEstimator()

    cost = estimator.estimate(CHEAP_MODEL, 0, 0)

    assert cost == 0.0


@pytest.mark.parametrize(
    "input_tokens, output_tokens",
    [(-1, 100), (100, -1), (-1, -1)],
)
def test_negative_token_counts_are_rejected(
    input_tokens,
    output_tokens,
):
    estimator = CostEstimator()

    with pytest.raises(ValueError):
        estimator.estimate(
            CHEAP_MODEL,
            input_tokens,
            output_tokens,
        )
