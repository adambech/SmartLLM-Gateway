from smartllm_gateway.services.query_analyzer import QueryAnalyzer

analyzer = QueryAnalyzer()

queries = [
    "What is Python?",
    "Explain how classification works.",
    "I need a class schedule.",
    "Prove that the square root of 2 is irrational.",
    "Write a Python function to calculate the average.",
    "Explain what a database is in simple terms.",
    "Compare two architectures and evaluate their tradeoffs.",
    "Explain the concept of machine learning. " * 20,
    "Explain how classification works.",
    "Create a class schedule for next week.",
    "Write code that classifies customer reviews.",
    "Prove that there are infinitely many prime numbers.",
    "Calculate 2 + 2.",
    "Implement a RAG pipeline with hybrid retrieval.",
    "Debug this Python function and explain why it fails.",
]

for query in queries:
    result = analyzer.analyze(query)

    print("\nQuery:", query[:90])
    print("Task:", result.task_type)
    print("Score:", round(result.complexity_score, 3))
    print("Reasoning:", result.requires_reasoning)
    print("Coding:", result.requires_code)
    print("Math:", result.requires_math)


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
