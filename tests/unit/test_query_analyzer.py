import pytest

from smartllm_gateway.services.query_analyzer import QueryAnalyzer


def test_simple_query():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze("What is Python?")

    assert result.task_type == "general"
    assert result.complexity_score < 0.35


def test_coding_query():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Implement a Python function to sort a list"
    )

    assert result.requires_code
    assert result.task_type == "coding"


def test_mathematical_query():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Calculate the derivative of x squared"
    )

    assert result.requires_math
    assert result.task_type == "mathematical"


def test_reasoning_query():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Compare BERT and RoBERTa architectures"
    )

    assert result.requires_reasoning
    assert result.task_type == "reasoning"



def test_class_schedule_is_not_coding():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Create a class schedule for next week"
    )

    assert not result.requires_code


def test_rag_pipeline_is_coding():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Implement a RAG pipeline with hybrid retrieval"
    )

    assert result.requires_code
    assert result.task_type == "coding"


def test_python_class_is_coding():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Create a Python class for user authentication"
    )

    assert result.requires_code


def test_explaining_python_is_not_coding():
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(
        "Explain what Python is"
    )

    assert not result.requires_code


@pytest.mark.parametrize(
    "query,expected_task_type,requires_code,requires_math,requires_reasoning",
    [
        ("What is the capital of France?", "general", False, False, False),
        ("Why is the sky blue?", "general", False, False, False),
        ("Why does ice float on water?", "general", False, False, False),
        ("Explain how Python works.", "general", False, False, False),
        ("Create a class schedule for next week.", "general", False, False, False),
        ("What is 2 + 2?", "mathematical", False, True, False),
        ("Calculate 15 multiplied by 23.", "mathematical", False, True, False),
        ("What is the square root of 81?", "mathematical", False, True, True),
        (
            "How many prime numbers are below 50?",
            "mathematical",
            False,
            True,
            True,
        ),
        (
            "Solve for x in the equation 3x - 7 = 14.",
            "mathematical",
            False,
            True,
            True,
        ),
        (
            "Calculate 2 + 3, then multiply the result by 4.",
            "mathematical",
            False,
            True,
            True,
        ),
        ("Calculate the derivative of x squared.", "mathematical", False, True, True),
        ("Fix this bug in my code.", "coding", True, False, False),
        ("Make this function faster.", "coding", True, False, False),
        (
            "Debug this Python script that fails on empty input.",
            "coding",
            True,
            False,
            False,
        ),
        (
            "What are the pros and cons of remote work?",
            "reasoning",
            False,
            False,
            True,
        ),
        (
            "Should we use PostgreSQL or MySQL?",
            "reasoning",
            False,
            False,
            True,
        ),
        (
            "Compare PostgreSQL and MySQL for analytics.",
            "reasoning",
            False,
            False,
            True,
        ),
    ],
)
def test_representative_query_analysis(
    query,
    expected_task_type,
    requires_code,
    requires_math,
    requires_reasoning,
):
    analyzer = QueryAnalyzer()

    result = analyzer.analyze(query)

    assert result.task_type == expected_task_type
    assert result.requires_code is requires_code
    assert result.requires_math is requires_math
    assert result.requires_reasoning is requires_reasoning
    assert 0.0 <= result.complexity_score <= 1.0
