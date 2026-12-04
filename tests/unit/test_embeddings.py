
from smartllm_gateway.services.embeddings import EmbeddingService


def test_embedding_dimension():
    service = EmbeddingService()

    embedding = service.embed(
        "What is semantic caching?"
    )

    assert len(embedding) == 1024


def test_embedding_values_are_finite():
    service = EmbeddingService()

    embedding = service.embed(
        "What is semantic caching?"
    )

    assert all(
        isinstance(value, float) for value in embedding
    )

    assert all(
        value == value and abs(value) != float("inf")
        for value in embedding
    )
