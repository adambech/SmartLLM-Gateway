from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from benchmark_utils import (
    environment_metadata,
    format_ms,
    isolated_qdrant,
    latency_stats,
    print_environment,
    print_header,
    print_table,
    write_results,
)
from qdrant_client import models

from smartllm_gateway.core.config import settings
from smartllm_gateway.services.embeddings import EmbeddingService
from smartllm_gateway.services.semantic_cache import SemanticCache

LOOKUP_QUERIES = [
    "What is semantic caching?",
    "Explain how vector databases work.",
    "How does cosine similarity compare vectors?",
    "What is the capital of France?",
    "Write a Python function to reverse a string.",
    "Compare PostgreSQL and MySQL for analytics.",
    "Calculate the integral of x squared.",
    "How do I reset my password?",
]

FIRST_LOOKUP_QUERY = "What is a temporary benchmark collection?"
WARM_LOOKUP_COUNT = 40
SYNTHETIC_SEED_COUNT = 5


def seed_synthetic_points(
    cache: SemanticCache,
    count: int,
) -> None:
    dimension = settings.embedding_dimension
    points = []

    for index in range(count):
        vector = [0.0] * dimension
        vector[index] = 1.0
        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector=vector,
                payload={
                    "query": f"Synthetic benchmark seed query {index}",
                    "response": "Synthetic benchmark response.",
                },
            )
        )

    cache.client.upsert(
        collection_name=cache.collection_name,
        points=points,
    )


def main() -> None:
    metadata = environment_metadata()

    print_header("SmartLLM Gateway Cache Performance Benchmark")
    print_environment(metadata)
    print_header("Method")
    print(
        "Each lookup timing includes FastEmbed inference and Qdrant "
        "vector search. Embedding-model initialization and Qdrant "
        "collection initialization are measured separately and are not "
        "included in warm lookup latency."
    )
    print(
        f"Warm lookups: {WARM_LOOKUP_COUNT}; "
        f"distinct lookup queries: {len(LOOKUP_QUERIES)}."
    )

    with TemporaryDirectory(
        prefix="smartllm-cache-performance-"
    ) as temporary_directory:
        qdrant_path = Path(temporary_directory) / "qdrant"

        initialization_start = perf_counter()
        embedding_service = EmbeddingService()
        embedding_initialization_ms = (perf_counter() - initialization_start) * 1000.0

        with isolated_qdrant(
            qdrant_path,
            "cache_performance",
        ):
            cache_initialization_start = perf_counter()
            cache = SemanticCache(
                embedding_service=embedding_service,
            )
            cache_initialization_ms = (
                perf_counter() - cache_initialization_start
            ) * 1000.0

            try:
                seed_synthetic_points(cache, SYNTHETIC_SEED_COUNT)

                first_lookup_start = perf_counter()
                first_candidate = cache.search(FIRST_LOOKUP_QUERY)
                first_lookup_ms = (perf_counter() - first_lookup_start) * 1000.0

                warm_latencies_ms: list[float] = []

                for index in range(WARM_LOOKUP_COUNT):
                    query = LOOKUP_QUERIES[index % len(LOOKUP_QUERIES)]
                    lookup_start = perf_counter()
                    cache.search(query)
                    warm_latencies_ms.append((perf_counter() - lookup_start) * 1000.0)
            finally:
                cache.close()

    warm_stats = latency_stats(warm_latencies_ms)

    print_header("Initialization")
    print_table(
        ("Measurement", "Milliseconds"),
        [
            (
                "Embedding service initialization",
                format_ms(embedding_initialization_ms),
            ),
            (
                "Qdrant cache initialization",
                format_ms(cache_initialization_ms),
            ),
        ],
    )

    print_header("Lookup latency")
    print(
        "First lookup: "
        f"{format_ms(first_lookup_ms)} ms "
        f"(candidate_found={first_candidate is not None})"
    )
    print_table(
        ("Warm statistic", "Milliseconds"),
        [
            ("Count", str(warm_stats["count"])),
            ("Mean", format_ms(warm_stats["mean_ms"])),
            ("Median (p50)", format_ms(warm_stats["median_ms"])),
            ("p95", format_ms(warm_stats["p95_ms"])),
            ("Minimum", format_ms(warm_stats["min_ms"])),
            ("Maximum", format_ms(warm_stats["max_ms"])),
        ],
    )

    output = {
        "benchmark": "cache_performance",
        "metadata": metadata,
        "method": {
            "measurements_include": [
                "FastEmbed embedding inference",
                "Qdrant vector search",
            ],
            "measurements_exclude": [
                "Embedding model initialization",
                "Qdrant collection initialization",
            ],
            "synthetic_seed_points": SYNTHETIC_SEED_COUNT,
            "warm_lookup_count": WARM_LOOKUP_COUNT,
            "lookup_queries": LOOKUP_QUERIES,
            "first_lookup_query": FIRST_LOOKUP_QUERY,
        },
        "isolation": (
            "A temporary Qdrant storage directory and collection are used; "
            "production Qdrant storage is not opened."
        ),
        "embedding_initialization_ms": embedding_initialization_ms,
        "cache_initialization_ms": cache_initialization_ms,
        "first_lookup_ms": first_lookup_ms,
        "first_lookup_candidate_found": first_candidate is not None,
        "warm_lookup_ms": {
            **warm_stats,
            "values_ms": warm_latencies_ms,
        },
    }
    output_path = write_results("benchmark_cache_performance", output)

    print_header("Result")
    print(f"Machine-readable results: {output_path}")


if __name__ == "__main__":
    main()
