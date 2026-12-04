from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmark_utils import (
    DATA_DIR,
    environment_metadata,
    format_percentage,
    load_jsonl,
    print_environment,
    print_header,
    print_table,
    write_results,
)

from smartllm_gateway.services.routing_service import RoutingService

ROUTING_CASES_PATH = DATA_DIR / "routing_cases.jsonl"
VALID_ROUTES = {"cheap", "expensive"}


def load_routing_cases(path: Path) -> list[dict[str, Any]]:
    records = load_jsonl(path)
    required_fields = {
        "id",
        "query",
        "expected_route",
        "category",
    }
    seen_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Record {index} in {path} is missing fields: {sorted(missing_fields)}"
            )

        for field in ("id", "query", "expected_route", "category"):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Record {index} in {path} has an invalid {field!r}")

        if record["expected_route"] not in VALID_ROUTES:
            raise ValueError(
                f"Record {index} in {path} has an invalid expected route: "
                f"{record['expected_route']!r}"
            )

        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate record id {record['id']!r} in {path}")

        seen_ids.add(record["id"])

    return records


def evaluate_routes(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    service = RoutingService()
    results: list[dict[str, Any]] = []

    for record in records:
        decision = service.decide(record["query"])
        actual_route = decision.selected_model.name

        results.append(
            {
                "id": record["id"],
                "category": record["category"],
                "query": record["query"],
                "expected_route": record["expected_route"],
                "actual_route": actual_route,
                "correct": actual_route == record["expected_route"],
                "routing_reason": decision.routing_reason,
                "task_type": decision.analysis.task_type,
                "complexity_score": decision.analysis.complexity_score,
                "requires_reasoning": (decision.analysis.requires_reasoning),
                "requires_code": decision.analysis.requires_code,
                "requires_math": decision.analysis.requires_math,
            }
        )

    return results


def main() -> None:
    records = load_routing_cases(ROUTING_CASES_PATH)
    results = evaluate_routes(records)
    metadata = environment_metadata()

    total = len(results)
    correct = sum(result["correct"] for result in results)
    incorrect = total - correct
    accuracy = correct / total

    category_counts = Counter(record["category"] for record in records)
    actual_distribution = Counter(result["actual_route"] for result in results)
    expected_distribution = Counter(record["expected_route"] for record in records)
    confusion = Counter(
        (result["expected_route"], result["actual_route"]) for result in results
    )
    category_totals: dict[str, int] = defaultdict(int)
    category_correct: dict[str, int] = defaultdict(int)

    for result in results:
        category_totals[result["category"]] += 1
        if result["correct"]:
            category_correct[result["category"]] += 1

    misclassified = [result for result in results if not result["correct"]]

    print_header("SmartLLM Gateway Routing Benchmark")
    print_environment(metadata)

    print_header("Dataset")
    print(f"Dataset: {ROUTING_CASES_PATH}")
    print(f"Examples: {total}")
    print(f"Categories: {dict(sorted(category_counts.items()))}")
    print(f"Expected distribution: {dict(sorted(expected_distribution.items()))}")

    print_header("Summary")
    print_table(
        ("Metric", "Value"),
        [
            ("Total examples", str(total)),
            ("Correct decisions", str(correct)),
            ("Incorrect decisions", str(incorrect)),
            ("Routing accuracy", format_percentage(accuracy)),
        ],
    )

    print_header("Actual route distribution")
    print_table(
        ("Route", "Count"),
        [(route, str(actual_distribution[route])) for route in sorted(VALID_ROUTES)],
    )

    print_header("Confusion matrix")
    print_table(
        ("Expected", "Predicted cheap", "Predicted expensive"),
        [
            (
                expected,
                str(confusion[(expected, "cheap")]),
                str(confusion[(expected, "expensive")]),
            )
            for expected in ("cheap", "expensive")
        ],
    )

    print_header("Accuracy by category")
    print_table(
        ("Category", "Correct", "Total", "Accuracy"),
        [
            (
                category,
                str(category_correct[category]),
                str(category_totals[category]),
                format_percentage(
                    category_correct[category] / category_totals[category]
                ),
            )
            for category in sorted(category_totals)
        ],
    )

    print_header("Misclassified examples")
    if not misclassified:
        print("None.")
    else:
        print_table(
            (
                "ID",
                "Category",
                "Expected",
                "Actual",
                "Routing reason",
                "Query",
            ),
            [
                (
                    result["id"],
                    result["category"],
                    result["expected_route"],
                    result["actual_route"],
                    result["routing_reason"],
                    result["query"],
                )
                for result in misclassified
            ],
        )

    print_header("Interpretation")
    print(
        "This evaluates the existing rule-based analyzer and router. "
        "It is not a claim that the router understands every possible query."
    )

    output = {
        "benchmark": "routing",
        "metadata": metadata,
        "dataset": {
            "path": str(ROUTING_CASES_PATH),
            "example_count": total,
            "category_counts": dict(sorted(category_counts.items())),
            "expected_distribution": dict(sorted(expected_distribution.items())),
        },
        "summary": {
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": accuracy,
            "actual_distribution": dict(sorted(actual_distribution.items())),
            "confusion_matrix": {
                expected: {
                    actual: confusion[(expected, actual)]
                    for actual in ("cheap", "expensive")
                }
                for expected in ("cheap", "expensive")
            },
            "accuracy_by_category": {
                category: {
                    "correct": category_correct[category],
                    "total": category_totals[category],
                    "accuracy": (
                        category_correct[category] / category_totals[category]
                    ),
                }
                for category in sorted(category_totals)
            },
        },
        "misclassified": misclassified,
        "results": results,
    }
    output_path = write_results("benchmark_routing", output)

    print_header("Result")
    print(f"Machine-readable results: {output_path}")


if __name__ == "__main__":
    main()
