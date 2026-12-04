import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from smartllm_gateway.database import telemetry_repository
from smartllm_gateway.database.telemetry import RequestLog
from smartllm_gateway.database.telemetry_repository import TelemetryRepository


def make_log(request_id: str) -> RequestLog:
    return RequestLog(
        request_id=request_id,
        query="What is Python?",
        status="cache_miss",
        selected_model="cheap",
        routing_reason="general_query",
        input_tokens=10,
        output_tokens=20,
        latency_ms=150.5,
        estimated_cost=0.0000135,
        cache_similarity=None,
        validation_reason=None,
        created_at=datetime.now(UTC),
    )


def count_rows(database_path) -> int:
    with sqlite3.connect(database_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM request_logs"
        ).fetchone()[0]


def test_save_persists_request_log(tmp_path):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)

    repository.save(make_log("test-request-1"))

    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT query, status, selected_model FROM request_logs "
            "WHERE request_id = ?",
            ("test-request-1",),
        ).fetchone()

    assert row == ("What is Python?", "cache_miss", "cheap")


def test_repository_initialization_is_idempotent(tmp_path):
    database_path = tmp_path / "telemetry.db"

    TelemetryRepository(database_path)
    TelemetryRepository(database_path)

    with sqlite3.connect(database_path) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

    assert ("request_logs",) in tables


def test_initialization_enables_wal_mode_for_existing_database(tmp_path):
    database_path = tmp_path / "telemetry.db"

    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0] == "delete"

    TelemetryRepository(database_path)

    with sqlite3.connect(database_path) as connection:
        journal_mode = connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

    assert journal_mode == "wal"


def test_connections_configure_busy_timeout(tmp_path):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)

    connection = repository._connect()

    try:
        busy_timeout = connection.execute(
            "PRAGMA busy_timeout"
        ).fetchone()[0]
    finally:
        connection.close()

    assert busy_timeout == 5_000


def test_concurrent_saves_persist_all_records(tmp_path):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)
    total_records = 1_600

    def save_record(index: int) -> None:
        repository.save(make_log(f"request-{index}"))

    with ThreadPoolExecutor(max_workers=32) as executor:
        list(executor.map(save_record, range(total_records)))

    assert count_rows(database_path) == total_records


def test_lock_errors_are_retried(tmp_path, monkeypatch):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)
    original_save_once = repository._save_once
    attempts = []
    delays = []

    def flaky_save_once(log):
        attempts.append(log)

        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")

        original_save_once(log)

    monkeypatch.setattr(repository, "_save_once", flaky_save_once)
    monkeypatch.setattr(
        telemetry_repository.time,
        "sleep",
        lambda seconds: delays.append(seconds),
    )

    repository.save(make_log("retry-success"))

    assert len(attempts) == 2
    assert delays == [0.01]
    assert count_rows(database_path) == 1


def test_lock_retry_exhaustion_propagates_final_error(tmp_path, monkeypatch):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)
    attempts = []
    delays = []

    def always_locked(log):
        attempts.append(log)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(repository, "_save_once", always_locked)
    monkeypatch.setattr(
        telemetry_repository.time,
        "sleep",
        lambda seconds: delays.append(seconds),
    )

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        repository.save(make_log("retry-exhausted"))

    assert len(attempts) == 5
    assert delays == [0.01, 0.02, 0.04, 0.08]
    assert count_rows(database_path) == 0


def test_non_lock_operational_errors_are_not_retried(tmp_path, monkeypatch):
    database_path = tmp_path / "telemetry.db"
    repository = TelemetryRepository(database_path)
    attempts = []
    delays = []

    def disk_error(log):
        attempts.append(log)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(repository, "_save_once", disk_error)
    monkeypatch.setattr(
        telemetry_repository.time,
        "sleep",
        lambda seconds: delays.append(seconds),
    )

    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        repository.save(make_log("disk-error"))

    assert len(attempts) == 1
    assert delays == []
    assert count_rows(database_path) == 0
