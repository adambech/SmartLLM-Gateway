
from smartllm_gateway.services.semantic_cache import SemanticCache

cache = SemanticCache()

try:
    query = "What is machine learning?"

    response = (
        "Machine learning is a branch of artificial intelligence "
        "that enables systems to learn from data."
    )

    cache.store(query, response)

    test_queries = [
        "Explain machine learning.",
        "What is the capital of Algeria?",
        "How does machine learning work?",
    ]

    for test_query in test_queries:
        candidate = cache.search(test_query)

        print(f"\nQuery: {test_query}")

        if candidate:
            print("Candidate found!")
            print("Original query:", candidate.query)
            print("Similarity:", round(candidate.similarity, 4))
            print("Response:", candidate.response)
        else:
            print("No candidate found.")

finally:
    cache.close()
