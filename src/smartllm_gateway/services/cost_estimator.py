from smartllm_gateway.core.model_config import ModelConfig


class CostEstimator:
    def estimate(
        self,
        model: ModelConfig,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative")

        input_cost = (
            input_tokens / 1_000_000
        ) * model.approximate_input_cost

        output_cost = (
            output_tokens / 1_000_000
        ) * model.approximate_output_cost

        return input_cost + output_cost
