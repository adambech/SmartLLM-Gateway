import re
from typing import ClassVar

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    task_type: str
    complexity_score: float = Field(ge=0.0, le=1.0)

    query_length: int
    instruction_count: int

    requires_reasoning: bool
    requires_code: bool
    requires_math: bool


class QueryAnalyzer:

    REASONING_PATTERNS: ClassVar[list[str]] = [
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\banaly[sz]e\b",
        r"\bevaluate\b",
        r"\bjustify\b",
        r"\bprove\b",
        r"\bderive\b",
        r"\bdesign\b",
        r"\boptimi[sz]e\b",
        r"\btrade[- ]offs?\b",
        r"\bpros?\s+and\s+cons?\b",
        r"\badvantages?\s+and\s+disadvantages?\b",
        r"\bshould\s+(?:we|i)\b.*\bor\b",
        r"\bwhich\b.*\b(?:better|prefer|choose|should)\b",
        r"\bversus\b|\bvs\b",
        r"\b(?:affect|affects)\b",
        r"\b(?:impact|impacts)\b",
        r"\b(?:influence|influences)\b",
        r"\brelationship\s+between\b",
        r"\bimplications?\b",
        r"\bconsequences?\b",
        r"\brisks?\b",
        r"\bstrategy\b",
    ]

    CODE_ACTIONS: ClassVar[list[str]] = [
        r"\bimplement\b",
        r"\bwrite\b",
        r"\bbuild\b",
        r"\bcreate\b",
        r"\bdebug\b",
        r"\brefactor\b",
        r"\bfix\b",
        r"\brepair\b",
        r"\btroubleshoot\b",
        r"\bresolve\b",
        r"\boptimi[sz]e\b",
        r"\bmake\b.*\bfaster\b",
        r"\bspeed\s+up\b",
        r"\bimprove\b.*\bperformance\b",
    ]

    CODE_ARTIFACTS: ClassVar[list[str]] = [
        r"\bfunction\b",
        r"\bscript\b",
        r"\bprogram\b",
        r"\bapi\b",
        r"\balgorithm\b",
        r"\bcode\b",
        r"\bpipeline\b",
        r"\bapplication\b",
        r"\bsoftware\b",
        r"\bbug\b",
        r"\berror\b",
        r"\bexception\b",
        r"\bstack\s+trace\b",
        r"\bunit\s+tests?\b",
        r"\btest\s+suite\b",
    ]

    PROGRAMMING_LANGUAGES: ClassVar[list[str]] = [
        r"\bpython\b",
        r"\bjava\b",
        r"\bjavascript\b",
        r"\btypescript\b",
        r"\bsql\b",
        r"\bc\+\+\b",
        r"\brust\b",
        r"\bgo\b",
    ]

    ADVANCED_MATH_PATTERNS: ClassVar[list[str]] = [
        r"\bprove\b",
        r"\bsolve\b",
        r"\bderive\b",
        r"\bderivative\b",
        r"\bintegral\b",
        r"\bequation\b",
        r"\btheorem\b",
        r"\bmatrix\b",
        r"\bprobability\b",
        r"\bsquare\s+roots?\b",
        r"\bcube\s+roots?\b",
        r"\broot\s+of\b",
        r"\bprime\s+numbers?\b",
        r"\bfactorials?\b",
        r"\blogarithms?\b",
        r"\bdeterminant\b",
        r"\birrational\b",
        r"\bgeometry\b",
        r"\btrigonometry\b",
        r"\b(?:area|volume|perimeter)\s+of\b",
    ]

    SIMPLE_ARITHMETIC_PATTERNS: ClassVar[list[str]] = [
        (
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:[+\-*/x×÷]|plus|minus|times|multiplied\s+by|divided\s+by)\s*"
            r"\d+(?:\.\d+)?\b"
        ),
        (
            r"\b(?:sum|difference|product|quotient)\s+of\s+"
            r"\d+(?:\.\d+)?\s+and\s+\d+(?:\.\d+)?\b"
        ),
    ]

    def _matches(self, patterns: list[str], query: str) -> bool:
        return any(
            re.search(pattern, query)
            for pattern in patterns
        )

    def analyze(self, query: str) -> QueryAnalysis:
        normalized = query.lower().strip()

        words = normalized.split()
        query_length = len(words)

        simple_arithmetic = self._matches(
            self.SIMPLE_ARITHMETIC_PATTERNS, normalized
        )

        advanced_math = self._matches(
            self.ADVANCED_MATH_PATTERNS, normalized
        )

        requires_math = simple_arithmetic or advanced_math

        code_action = self._matches(
            self.CODE_ACTIONS, normalized
        )

        code_artifact = self._matches(
            self.CODE_ARTIFACTS, normalized
        )

        has_programming_context = self._matches(
            self.PROGRAMMING_LANGUAGES, normalized
        )

        requires_code = code_action and (
            has_programming_context or code_artifact
        )

        instruction_count = len(
            re.findall(
                (
                    r"\b(and then|after that|additionally|"
                    r"first|second|then|next|finally)\b"
                ),
                normalized,
            )
        ) + 1

        explicit_reasoning = self._matches(
            self.REASONING_PATTERNS, normalized
        )

        multi_step_math = requires_math and instruction_count > 1

        requires_reasoning = (
            explicit_reasoning
            or advanced_math
            or multi_step_math
        )

        score = 0.0

        score += 0.40 if requires_reasoning else 0.0
        score += 0.25 if requires_math else 0.0
        score += 0.15 if requires_code else 0.0
        score += 0.15 if instruction_count > 1 else 0.0

        score = min(score, 1.0)

        if requires_code:
            task_type = "coding"
        elif requires_math:
            task_type = "mathematical"
        elif requires_reasoning:
            task_type = "reasoning"
        else:
            task_type = "general"

        return QueryAnalysis(
            task_type=task_type,
            complexity_score=score,
            query_length=query_length,
            instruction_count=instruction_count,
            requires_reasoning=requires_reasoning,
            requires_code=requires_code,
            requires_math=requires_math,
        )
