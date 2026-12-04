from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    name: str
    approximate_input_cost: float = Field(ge=0.0)
    approximate_output_cost: float = Field(ge=0.0)


CHEAP_MODEL = ModelConfig(
    name="cheap",
    approximate_input_cost=0.15,
    approximate_output_cost=0.60,
)

EXPENSIVE_MODEL = ModelConfig(
    name="expensive",
    approximate_input_cost=2.50,
    approximate_output_cost=10.00,
)
