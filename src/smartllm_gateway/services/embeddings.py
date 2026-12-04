
from fastembed import TextEmbedding

from smartllm_gateway.core.config import settings


class EmbeddingService:
    """Generate dense vector representations of text."""

    def __init__(self) -> None:
        self.model = TextEmbedding(
            model_name=settings.embedding_model_name
        )

    def embed(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""
        embedding = next(self.model.embed([text]))

        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = self.model.embed(texts)

        return [embedding.tolist() for embedding in embeddings]
