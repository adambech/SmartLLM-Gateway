import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from benchmark_utils import (
    DATA_DIR,
    classification_metrics,
    cosine_similarity,
    environment_metadata,
    format_percentage,
    isolated_qdrant,
    load_jsonl,
    print_environment,
    print_header,
    print_table,
    write_results,
)

from smartllm_gateway.core.config import settings
from smartllm_gateway.services.embeddings import EmbeddingService
from smartllm_gateway.services.query_validator import QueryValidator
from smartllm_gateway.services.semantic_cache import SemanticCache

CACHE_PAIRS_PATH = DATA_DIR / "cache_pairs.jsonl"
DEFAULT_OUTPUT_NAME = "benchmark_cache_quality"
CACHE_RESPONSE = "Benchmark response; it is never returned to a user."


def load_cache_pairs(path: Path) -> list[dict[str, Any]]:
    records = load_jsonl(path)
    required_fields = {
        "id",
        "query_a",
        "query_b",
        "equivalent",
        "category",
    }
    seen_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Record {index} in {path} is missing fields: {sorted(missing_fields)}"
            )

        for field in ("id", "query_a", "query_b", "category"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Record {index} in {path} has an invalid {field!r}")

        if not isinstance(record["equivalent"], bool):
            raise TypeError(f"Record {index} in {path} has a non-boolean 'equivalent'")

        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate record id {record['id']!r} in {path}")

        seen_ids.add(record["id"])

    return records


def evaluate_embedding_retrieval(
    records: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unique_texts = list(
        dict.fromkeys(
            text
            for record in records
            for text in (record["query_a"], record["query_b"])
        )
    )
    embeddings = embedding_service.embed_batch(unique_texts)

    if len(embeddings) != len(unique_texts):
        raise RuntimeError("Embedding service returned an unexpected number of vectors")

    if any(len(embedding) != settings.embedding_dimension for embedding in embeddings):
        raise RuntimeError(
            "Embedding dimension does not match configured dimension "
            f"{settings.embedding_dimension}"
        )

    embedding_by_text = dict(zip(unique_texts, embeddings, strict=True))

    per_pair: list[dict[str, Any]] = []

    for record in records:
        similarity = cosine_similarity(
            embedding_by_text[record["query_a"]],
            embedding_by_text[record["query_b"]],
        )
        predicted_equivalent = similarity >= threshold

        per_pair.append(
            {
                "id": record["id"],
                "category": record["category"],
                "query_a": record["query_a"],
                "query_b": record["query_b"],
                "equivalent": record["equivalent"],
                "similarity": similarity,
                "threshold": threshold,
                "predicted_equivalent": predicted_equivalent,
            }
        )

    metrics = classification_metrics(
        [record["equivalent"] for record in records],
        [record["predicted_equivalent"] for record in per_pair],
    )
    category_metrics = grouped_metrics(per_pair)

    return per_pair, {
        "threshold": threshold,
        "metrics": metrics,
        "by_category": category_metrics,
    }


def evaluate_final_acceptance(
    records: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    temporary_qdrant_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validator = QueryValidator()
    per_pair: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        collection_name = f"cache_quality_{index:03d}"

        with isolated_qdrant(temporary_qdrant_path, collection_name):
            cache = SemanticCache(embedding_service=embedding_service)

            try:
                cache.store(record["query_a"], CACHE_RESPONSE)
                candidate = cache.search(record["query_b"])

                if candidate is None:
                    accepted = False
                    validation_reason = "no_candidate_above_threshold"
                    candidate_similarity = None
                    cached_query = None
                else:
                    validation = validator.validate(
                        incoming_query=record["query_b"],
                        cached_query=candidate.query,
                    )
                    accepted = validation.accepted
                    validation_reason = validation.reason.value
                    candidate_similarity = candidate.similarity
                    cached_query = candidate.query
            finally:
                cache.close()

        per_pair.append(
            {
                "id": record["id"],
                "category": record["category"],
                "query_a": record["query_a"],
                "query_b": record["query_b"],
                "equivalent": record["equivalent"],
                "candidate_found": candidate is not None,
                "candidate_similarity": candidate_similarity,
                "cached_query": cached_query,
                "validation_reason": validation_reason,
                "predicted_equivalent": accepted,
            }
        )

    metrics = classification_metrics(
        [record["equivalent"] for record in records],
        [record["predicted_equivalent"] for record in per_pair],
    )
    reason_counts = Counter(record["validation_reason"] for record in per_pair)
    category_metrics = grouped_metrics(per_pair)

    return per_pair, {
        "metrics": metrics,
        "by_category": category_metrics,
        "validation_reason_counts": dict(reason_counts),
        "candidate_found_count": sum(record["candidate_found"] for record in per_pair),
    }


def grouped_metrics(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, int | float | None]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        grouped[record["category"]].append(record)

    return {
        category: classification_metrics(
            [record["equivalent"] for record in category_records],
            [record["predicted_equivalent"] for record in category_records],
        )
        for category, category_records in sorted(grouped.items())
    }


def print_metrics(title: str, metrics: dict[str, Any]) -> None:
    print_header(title)
    print(
        "TP={true_positive} FP={false_positive} "
        "TN={true_negative} FN={false_negative}".format(**metrics)
    )
    print(
        "Precision={} Recall={} F1={} Accuracy={}".format(
            format_percentage(metrics["precision"]),
            format_percentage(metrics["recall"]),
            format_percentage(metrics["f1"]),
            format_percentage(metrics["accuracy"]),
        )
    )


def print_category_metrics(
    title: str,
    category_metrics: dict[str, dict[str, Any]],
) -> None:
    print_header(title)
    rows = []

    for category, metrics in category_metrics.items():
        rows.append(
            (
                category,
                metrics["support"],
                metrics["true_positive"],
                metrics["false_positive"],
                metrics["true_negative"],
                metrics["false_negative"],
                format_percentage(metrics["precision"]),
                format_percentage(metrics["recall"]),
                format_percentage(metrics["f1"]),
            )
        )

    print_table(
        (
            "Category",
            "N",
            "TP",
            "FP",
            "TN",
            "FN",
            "Precision",
            "Recall",
            "F1",
        ),
        rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the cache quality benchmark")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=CACHE_PAIRS_PATH,
        help="Path to the cache pair JSONL dataset",
    )
    parser.add_argument(
        "--output-name",
        default=DEFAULT_OUTPUT_NAME,
        help="Result filename without the .json extension",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_cache_pairs(args.dataset)
    metadata = environment_metadata()

    print_header("SmartLLM Gateway Cache Quality Benchmark")
    print_environment(metadata)

    category_counts = Counter(record["category"] for record in records)
    equivalent_counts = Counter(record["equivalent"] for record in records)

    print_header("Dataset")
    print(f"Dataset: {args.dataset}")
    print(f"Pairs: {len(records)}")
    print(f"Equivalent pairs: {equivalent_counts[True]}")
    print(f"Non-equivalent pairs: {equivalent_counts[False]}")
    print(f"Categories: {dict(sorted(category_counts.items()))}")

    embedding_service = EmbeddingService()
    threshold = settings.cache_similarity_threshold

    retrieval_pairs, retrieval_results = evaluate_embedding_retrieval(
        records,
        embedding_service,
        threshold,
    )

    with TemporaryDirectory(prefix="smartllm-cache-quality-") as temporary_directory:
        final_pairs, final_results = evaluate_final_acceptance(
            records,
            embedding_service,
            Path(temporary_directory) / "qdrant",
        )

    print_metrics(
        f"Embedding retrieval at threshold {threshold:.2f}",
        retrieval_results["metrics"],
    )
    print_category_metrics(
        "Embedding retrieval by category",
        retrieval_results["by_category"],
    )

    print_metrics(
        "Final cache acceptance (retrieval + validator)",
        final_results["metrics"],
    )
    print_category_metrics(
        "Final cache acceptance by category",
        final_results["by_category"],
    )

    reason_rows = sorted(final_results["validation_reason_counts"].items())
    print_header("Final validation reasons")
    print_table(("Reason", "Count"), reason_rows)

    embedding_false_positives = retrieval_results["metrics"]["false_positive"]
    final_false_positives = final_results["metrics"]["false_positive"]
    print(
        "False-positive reduction from validation: "
        f"{embedding_false_positives} -> {final_false_positives}"
    )
    print(
        "Candidates found above the embedding threshold: "
        f"{final_results['candidate_found_count']}"
    )

    output = {
        "benchmark": "cache_quality",
        "metadata": metadata,
        "dataset": {
            "path": str(args.dataset),
            "pair_count": len(records),
            "equivalent_count": equivalent_counts[True],
            "non_equivalent_count": equivalent_counts[False],
            "category_counts": dict(sorted(category_counts.items())),
        },
        "isolation": (
            "A unique temporary Qdrant collection is used for each pair; "
            "production Qdrant storage is not opened."
        ),
        "embedding_retrieval": {
            **retrieval_results,
            "pairs": retrieval_pairs,
        },
        "final_cache_acceptance": {
            **final_results,
            "pairs": final_pairs,
        },
        "false_positive_reduction": (embedding_false_positives - final_false_positives),
    }
    output_path = write_results(args.output_name, output)

    print_header("Result")
    print(f"Machine-readable results: {output_path}")
    print(
        "Embedding retrieval and final cache acceptance are separate. "
        "The validator can only reject candidates that retrieval returned."
    )


if __name__ == "__main__":
    main()
