import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from smartllm_gateway.core.config import settings

REQUEST_LOG_COLUMNS = (
    "request_id",
    "query",
    "status",
    "selected_model",
    "routing_reason",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "estimated_cost",
    "cache_similarity",
    "validation_reason",
    "created_at",
)

_EMPTY_DTYPES = {
    "request_id": "object",
    "query": "object",
    "status": "object",
    "selected_model": "object",
    "routing_reason": "object",
    "input_tokens": "Int64",
    "output_tokens": "Int64",
    "latency_ms": "float64",
    "estimated_cost": "float64",
    "cache_similarity": "float64",
    "validation_reason": "object",
    "created_at": "datetime64[ns, UTC]",
}


@dataclass(frozen=True)
class DashboardMetrics:
    total_requests: int
    cache_hits: int
    cache_hit_rate: float | None
    total_estimated_cost: float
    estimated_cost_records: int
    average_latency_ms: float | None
    latency_records: int


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            column: pd.Series(dtype=_EMPTY_DTYPES[column])
            for column in REQUEST_LOG_COLUMNS
        }
    )


def _start_of_day(value: date) -> str:
    return datetime.combine(
        value,
        time.min,
        tzinfo=UTC,
    ).isoformat()


def _end_of_day_exclusive(value: date) -> str:
    return datetime.combine(
        value + timedelta(days=1),
        time.min,
        tzinfo=UTC,
    ).isoformat()


def load_request_logs(
    database_path: Path | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    statuses: Collection[str] | None = None,
    models: Collection[str] | None = None,
) -> pd.DataFrame:
    path = Path(database_path or settings.telemetry_database_path)

    if not path.exists():
        return _empty_frame()

    filters: list[str] = []
    parameters: list[str] = []

    if start_date is not None:
        filters.append("created_at >= ?")
        parameters.append(_start_of_day(start_date))

    if end_date is not None:
        filters.append("created_at < ?")
        parameters.append(_end_of_day_exclusive(end_date))

    status_values = tuple(statuses) if statuses else ()
    if status_values:
        placeholders = ", ".join("?" for _ in status_values)
        filters.append(f"status IN ({placeholders})")
        parameters.extend(status_values)

    model_values = tuple(models) if models else ()
    if model_values:
        placeholders = ", ".join("?" for _ in model_values)
        filters.append(f"selected_model IN ({placeholders})")
        parameters.extend(model_values)

    query = f"SELECT {', '.join(REQUEST_LOG_COLUMNS)} FROM request_logs"

    if filters:
        query += " WHERE " + " AND ".join(filters)

    query += " ORDER BY created_at, rowid"

    try:
        with sqlite3.connect(path) as connection:
            connection.execute("PRAGMA query_only = ON")
            rows = connection.execute(query, parameters).fetchall()
    except sqlite3.OperationalError:
        return _empty_frame()

    if not rows:
        return _empty_frame()

    frame = pd.DataFrame(rows, columns=REQUEST_LOG_COLUMNS)
    frame["created_at"] = pd.to_datetime(
        frame["created_at"],
        utc=True,
        errors="coerce",
    )

    for column in ("input_tokens", "output_tokens"):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        ).astype("Int64")

    for column in ("latency_ms", "estimated_cost", "cache_similarity"):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        ).astype("float64")

    return frame.loc[:, list(REQUEST_LOG_COLUMNS)]


def calculate_metrics(frame: pd.DataFrame) -> DashboardMetrics:
    total_requests = len(frame)

    if total_requests == 0:
        return DashboardMetrics(
            total_requests=0,
            cache_hits=0,
            cache_hit_rate=None,
            total_estimated_cost=0.0,
            estimated_cost_records=0,
            average_latency_ms=None,
            latency_records=0,
        )

    statuses = frame["status"].fillna("")
    cache_hits = int((statuses == "cache_hit").sum())

    cost_values = pd.to_numeric(
        frame["estimated_cost"],
        errors="coerce",
    ).dropna()

    latency_values = pd.to_numeric(
        frame.loc[statuses != "cache_hit", "latency_ms"],
        errors="coerce",
    ).dropna()

    return DashboardMetrics(
        total_requests=total_requests,
        cache_hits=cache_hits,
        cache_hit_rate=cache_hits / total_requests,
        total_estimated_cost=(
            float(cost_values.sum()) if not cost_values.empty else 0.0
        ),
        estimated_cost_records=int(cost_values.size),
        average_latency_ms=(
            float(latency_values.mean()) if not latency_values.empty else None
        ),
        latency_records=int(latency_values.size),
    )
