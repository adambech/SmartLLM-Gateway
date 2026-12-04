from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    content: str
    model_name: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMProvider(Protocol):
    def generate(self, query: str) -> LLMResponse:
        ...
