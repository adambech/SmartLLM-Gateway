from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from benchmark_cache_quality import (
    CACHE_PAIRS_PATH,
    evaluate_final_acceptance,
    load_cache_pairs,
)
from benchmark_utils import (
    environment_metadata,
    format_cost,
    print_environment,
    print_header,
    print_table,
    write_results,
)

from smartllm_gateway.services.cost_estimator import CostEstimator
from smartllm_gateway.services.embeddings import EmbeddingService
from smartllm_gateway.services.mock_llm_provider import MockLLMProvider
from smartllm_gateway.services.routing_service import RoutingService


def evaluate_workload(
    records: list[dict[str, Any]],
    cache_results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    routing_service = RoutingService()
    cost_estimator = CostEstimator()
    providers = {
        "cheap": MockLLMProvider("cheap"),
        "expensive": MockLLMProvider("expensive"),
    }
    results_by_id = {result["id"]: result for result in cache_results}
    workload_results: list[dict[str, Any]] = []

    for record in records:
        cache_result = results_by_id[record["id"]]
        routing_decision = routing_service.decide(record["query_b"])
        model = routing_decision.selected_model
        provider = providers.get(model.name)

        if provider is None:
            raise RuntimeError(
                f"No token-counting provider for routed model {model.name!r}"
            )

        llm_response = provider.generate(record["query_b"])
        baseline_cost = cost_estimator.estimate(
            model=model,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
        )
        accepted_cache_hit = cache_result["predicted_equivalent"]
        cost_with_cache = 0.0 if accepted_cache_hit else baseline_cost

        workload_results.append(
            {
                "id": record["id"],
                "category": record["category"],
                "equivalent": record["equivalent"],
                "query_a": record["query_a"],
                "query_b": record["query_b"],
                "selected_model": model.name,
                "routing_reason": routing_decision.routing_reason,
                "input_tokens": llm_response.input_tokens,
                "output_tokens": llm_response.output_tokens,
                "baseline_cost": baseline_cost,
                "accepted_cache_hit": accepted_cache_hit,
                "cost_with_cache": cost_with_cache,
                "avoided_cost": baseline_cost - cost_with_cache,
                "validation_reason": cache_result["validation_reason"],
            }
        )

    baseline_total = sum(result["baseline_cost"] for result in workload_results)
    cache_total = sum(result["cost_with_cache"] for result in workload_results)
    avoided_total = baseline_total - cache_total
    accepted_results = [
        result for result in workload_results if result["accepted_cache_hit"]
    ]
    true_positive_hits = [result for result in accepted_results if result["equivalent"]]
    false_positive_hits = [
        result for result in accepted_results if not result["equivalent"]
    ]
    avoided_true_positive = sum(result["avoided_cost"] for result in true_positive_hits)
    avoided_false_positive = sum(
        result["avoided_cost"] for result in false_positive_hits
    )
    model_distribution = Counter(
        result["selected_model"] for result in workload_results
    )

    summary = {
        "workload_size": len(workload_results),
        "baseline_total_cost": baseline_total,
        "cache_total_cost": cache_total,
        "avoided_total_cost": avoided_total,
        "percentage_reduction": (
            avoided_total / baseline_total if baseline_total else 0.0
        ),
        "accepted_cache_hits": len(accepted_results),
        "true_positive_cache_hits": len(true_positive_hits),
        "false_positive_cache_hits": len(false_positive_hits),
        "avoided_true_positive_cost": avoided_true_positive,
        "avoided_false_positive_cost": avoided_false_positive,
        "baseline_average_cost_per_request": (
            baseline_total / len(workload_results) if workload_results else 0.0
        ),
        "cache_average_cost_per_request": (
            cache_total / len(workload_results) if workload_results else 0.0
        ),
        "model_distribution": dict(sorted(model_distribution.items())),
    }

    return workload_results, summary


def main() -> None:
    records = load_cache_pairs(CACHE_PAIRS_PATH)
    metadata = environment_metadata()

    print_header("SmartLLM Gateway Estimated Cost Impact Benchmark")
    print_environment(metadata)

    print_header("Workload and assumptions")
    print(f"Dataset: {CACHE_PAIRS_PATH}")
    print(
        f"Incoming requests: {len(records)} (one query_b per pair, "
        "with query_a pre-seeded in an isolated cache)."
    )
    print("Model selection: existing RoutingService applied to query_b.")
    print(
        "Token assumption: input and output token counts come from the "
        "existing MockLLMProvider. No real inference is billed."
    )
    print(
        "Prices: approximate per-1M-token input/output prices from "
        "core/model_config.py."
    )

    with TemporaryDirectory(prefix="smartllm-cost-impact-") as temporary_directory:
        embedding_service = EmbeddingService()
        cache_results, _cache_summary = evaluate_final_acceptance(
            records,
            embedding_service,
            Path(temporary_directory) / "qdrant",
        )

    workload_results, summary = evaluate_workload(
        records,
        cache_results,
    )

    print_header("Estimated cost")
    print_table(
        ("Metric", "Value"),
        [
            (
                "Workload size",
                str(summary["workload_size"]),
            ),
            (
                "Baseline total estimated cost",
                format_cost(summary["baseline_total_cost"]),
            ),
            (
                "With-cache total estimated cost",
                format_cost(summary["cache_total_cost"]),
            ),
            (
                "Estimated avoided cost",
                format_cost(summary["avoided_total_cost"]),
            ),
            (
                "Percentage reduction",
                f"{summary['percentage_reduction']:.1%}",
            ),
        ],
    )

    print_header("Cache acceptance and honesty check")
    print_table(
        ("Metric", "Value"),
        [
            (
                "Accepted cache hits",
                str(summary["accepted_cache_hits"]),
            ),
            (
                "True-positive accepted hits",
                str(summary["true_positive_cache_hits"]),
            ),
            (
                "False-positive accepted hits",
                str(summary["false_positive_cache_hits"]),
            ),
            (
                "Avoided cost from true positives",
                format_cost(summary["avoided_true_positive_cost"]),
            ),
            (
                "Arithmetic avoided cost from false positives",
                format_cost(summary["avoided_false_positive_cost"]),
            ),
        ],
    )
    print(
        "False-positive accepted hits are unsafe cache reuse. Their "
        "arithmetic cost avoidance is reported separately and must not be "
        "treated as a real benefit."
    )

    print_header("Routed model distribution")
    print_table(
        ("Model", "Requests"),
        [(model, str(count)) for model, count in summary["model_distribution"].items()],
    )

    print(
        "Approximate costs are not provider invoices. Mock-provider token "
        "counts are used only to make the token assumptions explicit."
    )

    output = {
        "benchmark": "cost_impact",
        "metadata": metadata,
        "dataset": {
            "path": str(CACHE_PAIRS_PATH),
            "pair_count": len(records),
        },
        "method": {
            "workload": (
                "Each labeled cache pair contributes one incoming query_b "
                "request. query_a is pre-seeded in an isolated cache."
            ),
            "cache_acceptance": (
                "Actual SemanticCache retrieval plus QueryValidator "
                "decision, using a unique temporary collection per pair."
            ),
            "model_selection": ("Existing RoutingService applied to query_b."),
            "token_counts": ("Input and output token counts from MockLLMProvider."),
            "cost_estimator": "Existing CostEstimator.",
            "price_source": "core/model_config.py approximate prices.",
        },
        "isolation": (
            "Temporary Qdrant storage only; production Qdrant and SQLite "
            "are not modified."
        ),
        "summary": summary,
        "workload_results": workload_results,
    }
    output_path = write_results("benchmark_cost_impact", output)

    print_header("Result")
    print(f"Machine-readable results: {output_path}")


if __name__ == "__main__":
    main()
