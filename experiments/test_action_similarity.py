from smartllm_gateway.services.embeddings import EmbeddingService

embedding_service = EmbeddingService()

pairs = [
    # Conflicting actions
    ("Cancel my subscription", "Renew my subscription"),
    ("Disable my account", "Enable my account"),
    ("Increase the price by 10%", "Decrease the price by 10%"),
    ("Delete my account", "Restore my account"),

    # Equivalent or potentially equivalent actions
    ("Cancel my subscription", "Terminate my subscription"),
    ("Renew my subscription", "Extend my subscription"),
    ("Delete my account", "Remove my account"),
    ("Increase the price", "Raise the price"),
    (
        "How do I cancel my subscription?",
        "How do I renew my subscription?",
    ),
    (
        "How do I cancel my subscription?",
        "I want to terminate my subscription.",
    ),
    (
        "How do I renew my subscription?",
        "I want to extend my subscription.",
    ),
    (
        "How do I cancel my subscription?",
        "How do I cancel my membership?",
    ),
]

for query_a, query_b in pairs:
    embedding_a = embedding_service.embed(query_a)
    embedding_b = embedding_service.embed(query_b)

    similarity = sum(
        a * b for a, b in zip(embedding_a, embedding_b)
    )

    print(f"\nA: {query_a}")
    print(f"B: {query_b}")
    print(f"Cosine similarity: {similarity:.4f}")
