from datetime import UTC, date, datetime

import pytest

from dashboard.data import (
    REQUEST_LOG_COLUMNS,
    calculate_metrics,
    load_request_logs,
)
from smartllm_gateway.database.telemetry import RequestLog
from smartllm_gateway.database.telemetry_repository import TelemetryRepository


def save_log(
    repository: TelemetryRepository,
    *,
    request_id: str,
    created_at: datetime,
    status: str,
    selected_model: str | None = None,
    latency_ms: float | None = None,
    estimated_cost: float | None = None,
    cache_similarity: float | None = None,
) -> None:
    repository.save(
        RequestLog(
            request_id=request_id,
            query=f"Query {request_id}",
            status=status,
            selected_model=selected_model,
            routing_reason=("general_query" if selected_model is not None else None),
            input_tokens=10 if selected_model is not None else None,
            output_tokens=20 if selected_model is not None else None,
            latency_ms=latency_ms,
            estimated_cost=estimated_cost,
            cache_similarity=cache_similarity,
            validation_reason=None,
            created_at=created_at,
        )
    )


@pytest.fixture
def seeded_database(tmp_path):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)

    save_log(
        repository,
        request_id="cache-hit",
        created_at=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
        status="cache_hit",
        cache_similarity=0.95,
    )
    save_log(
        repository,
        request_id="cheap-miss",
        created_at=datetime(2026, 1, 2, 11, 0, tzinfo=UTC),
        status="cache_miss",
        selected_model="cheap",
        latency_ms=100.0,
        estimated_cost=0.00001,
    )
    save_log(
        repository,
        request_id="expensive-miss",
        created_at=datetime(2026, 1, 3, 12, 0, tzinfo=UTC),
        status="cache_miss",
        selected_model="expensive",
        latency_ms=300.0,
        estimated_cost=0.0005,
    )
    save_log(
        repository,
        request_id="expensive-disabled",
        created_at=datetime(2026, 1, 4, 13, 0, tzinfo=UTC),
        status="cache_disabled",
        selected_model="expensive",
        latency_ms=200.0,
        estimated_cost=0.0002,
    )
    save_log(
        repository,
        request_id="cheap-disabled-zero-cost",
        created_at=datetime(2026, 1, 5, 14, 0, tzinfo=UTC),
        status="cache_disabled",
        selected_model="cheap",
        latency_ms=50.0,
        estimated_cost=0.0,
    )

    return database_path


def test_missing_database_returns_empty_frame_and_does_not_create_file(tmp_path):
    database_path = tmp_path / "missing.db"

    frame = load_request_logs(database_path)

    assert frame.empty
    assert list(frame.columns) == list(REQUEST_LOG_COLUMNS)
    assert not database_path.exists()

    metrics = calculate_metrics(frame)

    assert metrics.total_requests == 0
    assert metrics.cache_hits == 0
    assert metrics.cache_hit_rate is None
    assert metrics.total_estimated_cost == 0.0
    assert metrics.estimated_cost_records == 0
    assert metrics.average_latency_ms is None
    assert metrics.latency_records == 0


def test_empty_database_returns_empty_frame(tmp_path):
    database_path = tmp_path / "empty.db"
    TelemetryRepository(database_path)

    frame = load_request_logs(database_path)

    assert frame.empty
    assert list(frame.columns) == list(REQUEST_LOG_COLUMNS)


def test_loads_valid_telemetry_records(seeded_database):
    frame = load_request_logs(seeded_database)

    assert len(frame) == 5
    assert list(frame.columns) == list(REQUEST_LOG_COLUMNS)
    assert frame["created_at"].is_monotonic_increasing
    assert frame["request_id"].tolist() == [
        "cache-hit",
        "cheap-miss",
        "expensive-miss",
        "expensive-disabled",
        "cheap-disabled-zero-cost",
    ]


def test_filters_by_inclusive_date_range(seeded_database):
    frame = load_request_logs(
        seeded_database,
        start_date=date(2026, 1, 2),
        end_date=date(2026, 1, 3),
    )

    assert frame["request_id"].tolist() == [
        "cheap-miss",
        "expensive-miss",
    ]


def test_filters_by_status(seeded_database):
    frame = load_request_logs(
        seeded_database,
        statuses=["cache_miss"],
    )

    assert frame["request_id"].tolist() == [
        "cheap-miss",
        "expensive-miss",
    ]


def test_filters_by_model(seeded_database):
    frame = load_request_logs(
        seeded_database,
        models=["expensive"],
    )

    assert frame["request_id"].tolist() == [
        "expensive-miss",
        "expensive-disabled",
    ]


def test_calculates_kpi_metrics(seeded_database):
    frame = load_request_logs(seeded_database)

    metrics = calculate_metrics(frame)

    assert metrics.total_requests == 5
    assert metrics.cache_hits == 1
    assert metrics.cache_hit_rate == pytest.approx(0.2)
    assert metrics.total_estimated_cost == pytest.approx(0.00071)
    assert metrics.estimated_cost_records == 4
    assert metrics.average_latency_ms == pytest.approx(162.5)
    assert metrics.latency_records == 4


def test_metrics_distinguish_zero_cost_from_missing_cost(seeded_database):
    frame = load_request_logs(
        seeded_database,
        statuses=["cache_disabled"],
        models=["cheap"],
    )

    metrics = calculate_metrics(frame)

    assert metrics.total_requests == 1
    assert metrics.total_estimated_cost == 0.0
    assert metrics.estimated_cost_records == 1
