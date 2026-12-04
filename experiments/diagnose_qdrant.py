
from qdrant_client import QdrantClient

from smartllm_gateway.core.config import settings
from smartllm_gateway.services.embeddings import EmbeddingService

embeddings = EmbeddingService()

client = QdrantClient(
    path=str(settings.qdrant_storage_path)
)

queries = [
    "What is machine learning?",
    "Explain machine learning.",
    "How does machine learning work?",
    "What is the capital of Algeria?",
]

try:
    print("SIMILARITY DIAGNOSTICS")
    print("=" * 60)

    for query in queries:
        vector = embeddings.embed(query)

        results = client.query_points(
            collection_name=settings.qdrant_collection_name,
            query=vector,
            limit=3,
            with_payload=True,
        ).points

        print(f"\nQuery: {query}")

        if not results:
            print("No results returned by Qdrant.")
            continue

        for result in results:
            print(f"Similarity: {result.score:.4f}")
            print(f"Cached query: {result.payload['query']}")
            print(
                "Above threshold:",
                result.score >= settings.cache_similarity_threshold,
            )

finally:
    client.close()
