import json
import math
import platform
import statistics
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

from smartllm_gateway.core.config import settings
from smartllm_gateway.core.model_config import (
    CHEAP_MODEL,
    EXPENSIVE_MODEL,
)

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENTS_DIR / "data"
RESULTS_DIR = EXPERIMENTS_DIR / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records: list[dict[str, Any]] = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()

            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise TypeError(
                    f"Expected a JSON object in {path} at line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"Dataset contains no records: {path}")

    return records


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) != len(right):
        raise ValueError("Embeddings must have the same dimension")

    if not left:
        raise ValueError("Embeddings must not be empty")

    dot_product = sum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    )
    left_norm = math.sqrt(sum(left_value * left_value for left_value in left))
    right_norm = math.sqrt(sum(right_value * right_value for right_value in right))

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def classification_metrics(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
) -> dict[str, int | float | None]:
    if len(y_true) != len(y_pred):
        raise ValueError("Ground truth and predictions must have equal length")

    true_positive = sum(
        actual and predicted for actual, predicted in zip(y_true, y_pred, strict=True)
    )
    false_positive = sum(
        not actual and predicted
        for actual, predicted in zip(y_true, y_pred, strict=True)
    )
    true_negative = sum(
        not actual and not predicted
        for actual, predicted in zip(y_true, y_pred, strict=True)
    )
    false_negative = sum(
        actual and not predicted
        for actual, predicted in zip(y_true, y_pred, strict=True)
    )

    total = len(y_true)
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )

    return {
        "support": total,
        "actual_positive": true_positive + false_negative,
        "predicted_positive": true_positive + false_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "accuracy": _safe_divide(true_positive + true_negative, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def percentile(values: Sequence[float], percent: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile for an empty sequence")

    if not 0.0 <= percent <= 100.0:
        raise ValueError("Percentile must be between 0 and 100")

    ordered = sorted(values)
    rank = math.ceil(percent / 100.0 * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)

    return float(ordered[index])


def latency_stats(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot calculate latency stats for an empty sequence")

    return {
        "count": len(values),
        "mean_ms": float(statistics.fmean(values)),
        "median_ms": float(statistics.median(values)),
        "p95_ms": percentile(values, 95.0),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
    }


def environment_metadata() -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "configuration": {
            "embedding_model_name": settings.embedding_model_name,
            "embedding_dimension": settings.embedding_dimension,
            "cache_similarity_threshold": (settings.cache_similarity_threshold),
            "configured_qdrant_storage_path": str(settings.qdrant_storage_path),
            "configured_qdrant_collection_name": (settings.qdrant_collection_name),
            "cheap_model": {
                "name": CHEAP_MODEL.name,
                "approximate_input_cost": (CHEAP_MODEL.approximate_input_cost),
                "approximate_output_cost": (CHEAP_MODEL.approximate_output_cost),
            },
            "expensive_model": {
                "name": EXPENSIVE_MODEL.name,
                "approximate_input_cost": (EXPENSIVE_MODEL.approximate_input_cost),
                "approximate_output_cost": (EXPENSIVE_MODEL.approximate_output_cost),
            },
        },
    }


def write_results(
    name: str,
    payload: dict[str, Any],
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".json") else f"{name}.json"
    path = RESULTS_DIR / filename

    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return path


def print_header(title: str) -> None:
    print(f"\n{title}")
    print("=" * len(title))


def print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
) -> None:
    string_rows = [[str(value) for value in row] for row in rows]
    widths = [
        max(
            len(header),
            *(len(row[index]) for row in string_rows),
        )
        for index, header in enumerate(headers)
    ]

    print(
        "  ".join(
            header.ljust(width) for header, width in zip(headers, widths, strict=True)
        )
    )
    print("  ".join("-" * width for width in widths))

    for row in string_rows:
        print(
            "  ".join(
                value.ljust(width) for value, width in zip(row, widths, strict=True)
            )
        )


def print_environment(metadata: dict[str, Any]) -> None:
    configuration = metadata["configuration"]

    print_header("Environment")
    print(f"Generated at (UTC): {metadata['generated_at_utc']}")
    print(f"Python: {metadata['python_version']}")
    print(f"Platform: {metadata['platform']}")
    print(
        "Embedding model: "
        f"{configuration['embedding_model_name']} "
        f"({configuration['embedding_dimension']} dimensions)"
    )
    print(
        f"Cache similarity threshold: {configuration['cache_similarity_threshold']:.2f}"
    )
    print(
        "Approximate model prices per 1M tokens: "
        f"cheap input={configuration['cheap_model']['approximate_input_cost']}, "
        "cheap output="
        f"{configuration['cheap_model']['approximate_output_cost']}, "
        "expensive input="
        f"{configuration['expensive_model']['approximate_input_cost']}, "
        "expensive output="
        f"{configuration['expensive_model']['approximate_output_cost']}"
    )


def format_percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.3f}"


def format_ms(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.3f}"


def format_cost(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"${value:,.8f}"


def _safe_divide(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


@contextmanager
def isolated_qdrant(
    qdrant_path: Path,
    collection_name: str,
) -> Iterator[None]:
    production_path = Path(settings.qdrant_storage_path).resolve()
    candidate_path = qdrant_path.resolve()

    if candidate_path == production_path or candidate_path.is_relative_to(
        production_path
    ):
        raise ValueError(
            "Refusing to run a benchmark against the production Qdrant path"
        )

    with (
        patch.object(settings, "qdrant_storage_path", qdrant_path),
        patch.object(settings, "qdrant_collection_name", collection_name),
    ):
        yield
