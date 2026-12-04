
import pytest

from smartllm_gateway.core import config
from smartllm_gateway.services.semantic_cache import SemanticCache


class FakeEmbeddingService:
    """Deterministic embeddings for unit tests."""

    def __init__(self):
        self.vectors = {
            "What is machine learning?": [1.0, 0.0, 0.0],
            "Explain machine learning": [1.0, 0.0, 0.0],
            "What is the weather?": [0.0, 1.0, 0.0],
        }

    def embed(self, text: str) -> list[float]:
        return self.vectors[text]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config.settings,
        "qdrant_storage_path",
        tmp_path / "qdrant",
    )
    monkeypatch.setattr(
        config.settings,
        "qdrant_collection_name",
        "test_cache",
    )
    monkeypatch.setattr(
        config.settings,
        "embedding_dimension",
        3,
    )
    monkeypatch.setattr(
        config.settings,
        "cache_similarity_threshold",
        0.90,
    )

    instance = SemanticCache(
        embedding_service=FakeEmbeddingService()
    )

    yield instance

    instance.close()


def test_store_and_retrieve_candidate(cache):
    cache.store(
        "What is machine learning?",
        "Machine learning is a branch of AI.",
    )

    candidate = cache.search(
        "Explain machine learning"
    )

    assert candidate is not None
    assert candidate.query == "What is machine learning?"
    assert candidate.response == "Machine learning is a branch of AI."
    assert candidate.similarity == pytest.approx(1.0)


def test_reject_candidate_below_threshold(cache):
    cache.store(
        "What is machine learning?",
        "Machine learning is a branch of AI.",
    )

    candidate = cache.search(
        "What is the weather?"
    )

    assert candidate is None


def test_empty_cache_returns_none(cache):
    candidate = cache.search(
        "What is machine learning?"
    )

    assert candidate is None
