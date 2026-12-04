import statistics
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from unittest.mock import patch

from benchmark_utils import (
    DATA_DIR,
    environment_metadata,
    format_cost,
    format_ms,
    isolated_qdrant,
    latency_stats,
    load_jsonl,
    print_environment,
    print_header,
    print_table,
    write_results,
)

from smartllm_gateway.core.schemas import QueryRequest
from smartllm_gateway.services.cost_estimator import CostEstimator
from smartllm_gateway.services.embeddings import EmbeddingService
from smartllm_gateway.services.model_executor import ModelExecutor
from smartllm_gateway.services.query_validator import QueryValidator
from smartllm_gateway.services.request_service import (
    RequestResult,
    RequestService,
)
from smartllm_gateway.services.routing_service import RoutingService
from smartllm_gateway.services.semantic_cache import SemanticCache

E2E_QUERIES_PATH = DATA_DIR / "e2e_queries.jsonl"


def load_e2e_queries(path: Path) -> list[dict[str, Any]]:
    records = load_jsonl(path)
    required_fields = {"id", "query", "category"}
    seen_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Record {index} in {path} is missing fields: {sorted(missing_fields)}"
            )

        for field in ("id", "query", "category"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Record {index} in {path} has an invalid {field!r}")

        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate record id {record['id']!r} in {path}")

        seen_ids.add(record["id"])

    return records


def build_service(cache: SemanticCache) -> RequestService:
    return RequestService(
        semantic_cache=cache,
        query_validator=QueryValidator(),
        routing_service=RoutingService(),
        model_executor=ModelExecutor(),
        cost_estimator=CostEstimator(),
        telemetry_repository=None,
    )


def process_with_execution_count(
    service: RequestService,
    query_text: str,
    *,
    use_cache: bool,
) -> tuple[RequestResult, float, int]:
    original_execute = service.model_executor.execute
    execution_count = 0

    def counting_execute(query, decision):
        nonlocal execution_count
        execution_count += 1
        return original_execute(
            query=query,
            decision=decision,
        )

    with patch.object(
        service.model_executor,
        "execute",
        side_effect=counting_execute,
    ):
        start = perf_counter()
        result = service.process(QueryRequest(query=query_text, use_cache=use_cache))
        pipeline_latency_ms = (perf_counter() - start) * 1000.0

    return result, pipeline_latency_ms, execution_count


def sample_from_result(
    record: dict[str, Any],
    result: RequestResult,
    pipeline_latency_ms: float,
    execution_count: int,
) -> dict[str, Any]:
    routing_decision = result.routing_decision

    return {
        "id": record["id"],
        "category": record["category"],
        "query": record["query"],
        "status": result.status.value,
        "selected_model": (
            result.selected_model.name if result.selected_model is not None else None
        ),
        "routing_reason": (
            routing_decision.routing_reason if routing_decision is not None else None
        ),
        "cache_similarity": result.cache_similarity,
        "validation_reason": (
            result.validation_reason.value
            if result.validation_reason is not None
            else None
        ),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "simulated_provider_latency_ms": result.latency_ms,
        "estimated_cost": result.estimated_cost,
        "pipeline_latency_ms": pipeline_latency_ms,
        "model_execution_calls": execution_count,
    }


def summarize_scenario(
    name: str,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies = [sample["pipeline_latency_ms"] for sample in samples]
    costs = [
        sample["estimated_cost"]
        for sample in samples
        if sample["estimated_cost"] is not None
    ]
    provider_latencies = [
        sample["simulated_provider_latency_ms"]
        for sample in samples
        if sample["simulated_provider_latency_ms"] is not None
    ]
    similarities = [
        sample["cache_similarity"]
        for sample in samples
        if sample["cache_similarity"] is not None
    ]

    return {
        "scenario": name,
        "sample_count": len(samples),
        "latency": latency_stats(latencies),
        "status_counts": dict(
            sorted(Counter(sample["status"] for sample in samples).items())
        ),
        "model_distribution": dict(
            sorted(
                Counter(
                    sample["selected_model"]
                    for sample in samples
                    if sample["selected_model"] is not None
                ).items()
            )
        ),
        "routing_reason_distribution": dict(
            sorted(
                Counter(
                    sample["routing_reason"]
                    for sample in samples
                    if sample["routing_reason"] is not None
                ).items()
            )
        ),
        "model_execution_calls": sum(
            sample["model_execution_calls"] for sample in samples
        ),
        "estimated_cost_mean": (statistics.fmean(costs) if costs else None),
        "estimated_cost_total": (sum(costs) if costs else None),
        "estimated_cost_record_count": len(costs),
        "mean_simulated_provider_latency_ms": (
            statistics.fmean(provider_latencies) if provider_latencies else None
        ),
        "mean_cache_similarity": (
            statistics.fmean(similarities) if similarities else None
        ),
        "values_ms": latencies,
    }


def run_cache_miss_scenario(
    records: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    temporary_qdrant_path: Path,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        with isolated_qdrant(
            temporary_qdrant_path,
            f"e2e_miss_{index:03d}",
        ):
            cache = SemanticCache(embedding_service=embedding_service)

            try:
                service = build_service(cache)
                result, latency_ms, execution_count = process_with_execution_count(
                    service,
                    record["query"],
                    use_cache=True,
                )
            finally:
                cache.close()

        sample = sample_from_result(
            record,
            result,
            latency_ms,
            execution_count,
        )
        samples.append(sample)

    unexpected = [sample for sample in samples if sample["status"] != "cache_miss"]

    if unexpected:
        details = ", ".join(
            f"{sample['id']}={sample['status']}" for sample in unexpected
        )
        raise RuntimeError(
            "Cache-miss scenario did not produce a true miss for every "
            f"query: {details}"
        )

    return samples


def run_cache_hit_scenario(
    records: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    temporary_qdrant_path: Path,
) -> list[dict[str, Any]]:
    with isolated_qdrant(temporary_qdrant_path, "e2e_hits"):
        cache = SemanticCache(embedding_service=embedding_service)

        try:
            for record in records:
                cache.store(
                    record["query"],
                    f"Cached benchmark response for {record['id']}.",
                )

            service = build_service(cache)
            samples: list[dict[str, Any]] = []

            for record in records:
                result, latency_ms, execution_count = process_with_execution_count(
                    service,
                    record["query"],
                    use_cache=True,
                )
                samples.append(
                    sample_from_result(
                        record,
                        result,
                        latency_ms,
                        execution_count,
                    )
                )
        finally:
            cache.close()

    unexpected = [sample for sample in samples if sample["status"] != "cache_hit"]

    if unexpected:
        details = ", ".join(
            f"{sample['id']}={sample['status']}" for sample in unexpected
        )
        raise RuntimeError(
            f"Cache-hit scenario did not produce a hit for every query: {details}"
        )

    execution_calls = sum(sample["model_execution_calls"] for sample in samples)

    if execution_calls != 0:
        raise RuntimeError(
            "Accepted cache hits executed the model "
            f"{execution_calls} time(s); expected 0"
        )

    return samples


def run_cache_disabled_scenario(
    records: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    temporary_qdrant_path: Path,
) -> list[dict[str, Any]]:
    with isolated_qdrant(temporary_qdrant_path, "e2e_disabled"):
        cache = SemanticCache(embedding_service=embedding_service)

        try:
            service = build_service(cache)
            samples: list[dict[str, Any]] = []

            for record in records:
                result, latency_ms, execution_count = process_with_execution_count(
                    service,
                    record["query"],
                    use_cache=False,
                )
                samples.append(
                    sample_from_result(
                        record,
                        result,
                        latency_ms,
                        execution_count,
                    )
                )
        finally:
            cache.close()

    unexpected = [sample for sample in samples if sample["status"] != "cache_disabled"]

    if unexpected:
        details = ", ".join(
            f"{sample['id']}={sample['status']}" for sample in unexpected
        )
        raise RuntimeError(
            "Cache-disabled scenario did not bypass the cache for every "
            f"query: {details}"
        )

    return samples


def print_scenario_summary(summary: dict[str, Any]) -> None:
    latency = summary["latency"]

    print_header(summary["scenario"])
    print_table(
        ("Metric", "Value"),
        [
            ("Samples", str(summary["sample_count"])),
            ("Mean pipeline latency", f"{format_ms(latency['mean_ms'])} ms"),
            ("p50 pipeline latency", f"{format_ms(latency['median_ms'])} ms"),
            ("p95 pipeline latency", f"{format_ms(latency['p95_ms'])} ms"),
            ("Minimum", f"{format_ms(latency['min_ms'])} ms"),
            ("Maximum", f"{format_ms(latency['max_ms'])} ms"),
            (
                "Mean estimated cost per request",
                format_cost(summary["estimated_cost_mean"]),
            ),
            (
                "Model execution calls",
                str(summary["model_execution_calls"]),
            ),
            (
                "Status counts",
                str(summary["status_counts"]),
            ),
            (
                "Model distribution",
                str(summary["model_distribution"]),
            ),
            (
                "Routing reasons",
                str(summary["routing_reason_distribution"]),
            ),
            (
                "Mean simulated provider latency",
                (
                    f"{format_ms(summary['mean_simulated_provider_latency_ms'])} ms"
                    if summary["mean_simulated_provider_latency_ms"] is not None
                    else "N/A"
                ),
            ),
        ],
    )


def main() -> None:
    records = load_e2e_queries(E2E_QUERIES_PATH)
    metadata = environment_metadata()

    print_header("SmartLLM Gateway End-to-End Benchmark")
    print_environment(metadata)

    print_header("Method and caveats")
    print(f"Dataset: {E2E_QUERIES_PATH}")
    print(f"Queries per scenario: {len(records)}")
    print(
        "Pipeline latency is wall-clock time around RequestService.process. "
        "It includes embedding inference, Qdrant search/store, routing, "
        "cost estimation, and mock-provider execution when applicable."
    )
    print(
        "Cache misses use a fresh empty temporary cache per query so earlier "
        "cache entries cannot turn later misses into hits."
    )
    print(
        "Cache hits use one temporary cache seeded with every query before "
        "timing. Cache-disabled requests bypass cache search and store."
    )
    print("Mock-provider latency is simulated and is not real LLM inference latency.")

    with TemporaryDirectory(prefix="smartllm-end-to-end-") as temporary_directory:
        qdrant_path = Path(temporary_directory) / "qdrant"
        embedding_service = EmbeddingService()

        disabled_samples = run_cache_disabled_scenario(
            records,
            embedding_service,
            qdrant_path,
        )
        miss_samples = run_cache_miss_scenario(
            records,
            embedding_service,
            qdrant_path,
        )
        hit_samples = run_cache_hit_scenario(
            records,
            embedding_service,
            qdrant_path,
        )

    scenarios = {
        "cache_miss": summarize_scenario(
            "Cache miss",
            miss_samples,
        ),
        "cache_hit": summarize_scenario(
            "Cache hit",
            hit_samples,
        ),
        "cache_disabled": summarize_scenario(
            "Cache disabled",
            disabled_samples,
        ),
    }

    for scenario in scenarios.values():
        print_scenario_summary(scenario)

    print_header("Verification")
    print_table(
        ("Check", "Result"),
        [
            (
                "Cache misses all reported cache_miss",
                "PASS",
            ),
            (
                "Cache hits all reported cache_hit",
                "PASS",
            ),
            (
                "Cache-disabled requests all reported cache_disabled",
                "PASS",
            ),
            (
                "Accepted cache hits bypassed model execution",
                "PASS (0 model calls)",
            ),
        ],
    )

    output = {
        "benchmark": "end_to_end",
        "metadata": metadata,
        "dataset": {
            "path": str(E2E_QUERIES_PATH),
            "query_count": len(records),
            "categories": dict(
                sorted(Counter(record["category"] for record in records).items())
            ),
        },
        "method": {
            "pipeline_timing": ("Wall-clock time around RequestService.process."),
            "includes": [
                "FastEmbed inference for cache search/store",
                "Qdrant search/store",
                "routing",
                "cost estimation",
                "mock-provider execution when applicable",
            ],
            "cache_miss_isolation": (
                "A fresh empty temporary cache is used for each miss."
            ),
            "cache_hit_setup": (
                "All queries are stored in one temporary cache before hits "
                "are measured."
            ),
            "mock_provider_latency": ("Simulated; not real LLM inference latency."),
        },
        "isolation": (
            "Temporary Qdrant storage only; no telemetry repository is "
            "configured, so production Qdrant and SQLite are not modified."
        ),
        "scenarios": scenarios,
        "samples": {
            "cache_miss": miss_samples,
            "cache_hit": hit_samples,
            "cache_disabled": disabled_samples,
        },
        "verification": {
            "cache_miss_all_true_misses": True,
            "cache_hit_all_hits": True,
            "cache_disabled_all_bypassed": True,
            "cache_hits_bypass_model_execution": True,
        },
    }
    output_path = write_results("benchmark_end_to_end", output)

    print_header("Result")
    print(f"Machine-readable results: {output_path}")


if __name__ == "__main__":
    main()
