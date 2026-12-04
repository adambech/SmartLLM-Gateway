
from dataclasses import dataclass
from uuid import uuid4

from qdrant_client import QdrantClient, models

from smartllm_gateway.core.config import settings
from smartllm_gateway.services.embeddings import EmbeddingService


@dataclass
class CacheCandidate:
    """A potentially reusable cached response."""

    query: str
    response: str
    similarity: float


class SemanticCache:
    """Persistent semantic cache backed by Qdrant."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

        self.client = QdrantClient(
            path=str(settings.qdrant_storage_path)
        )

        self.collection_name = settings.qdrant_collection_name
        self.threshold = settings.cache_similarity_threshold

        self._initialize_collection()

    def _initialize_collection(self) -> None:
        """Create the collection if it does not exist."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=settings.embedding_dimension,
                    distance=models.Distance.COSINE,
                ),
            )

    def store(self, query: str, response: str) -> None:
        """Store a query and its corresponding response."""

        embedding = self.embedding_service.embed(query)

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=embedding,
                    payload={
                        "query": query,
                        "response": response,
                    },
                )
            ],
        )

    def search(self, query: str) -> CacheCandidate | None:
        """Find a sufficiently similar cached query.

        This method returns a candidate, not an authorized cache hit.
        Query-equivalence validation will be implemented separately.
        """

        embedding = self.embedding_service.embed(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            limit=1,
            with_payload=True,
        ).points

        if not results:
            return None

        result = results[0]
        similarity = float(result.score)

        if similarity < self.threshold:
            return None

        payload = result.payload or {}

        cached_query = payload.get("query")
        cached_response = payload.get("response")

        if not isinstance(cached_query, str):
            return None

        if not isinstance(cached_response, str):
            return None

        return CacheCandidate(
            query=cached_query,
            response=cached_response,
            similarity=similarity,
        )

    def close(self) -> None:
        """Close the Qdrant client."""

        self.client.close()
