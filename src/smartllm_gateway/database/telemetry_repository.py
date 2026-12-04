import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from smartllm_gateway.core.config import settings
from smartllm_gateway.database.telemetry import RequestLog

BUSY_TIMEOUT_MS = 5_000
SAVE_RETRY_ATTEMPTS = 5
SAVE_RETRY_INITIAL_DELAY_SECONDS = 0.01


class TelemetryRepository:
    def __init__(self, database_path: Path | None = None) -> None:
        self.database_path = database_path or settings.telemetry_database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=BUSY_TIMEOUT_MS / 1_000,
        )
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")

        return connection

    def _initialize_database(self) -> None:
        with closing(self._connect()) as connection:
            journal_mode = connection.execute(
                "PRAGMA journal_mode = WAL"
            ).fetchone()

            if journal_mode is None or journal_mode[0].lower() != "wal":
                raise RuntimeError(
                    "Failed to enable WAL mode for telemetry database."
                )

            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS request_logs (
                        request_id TEXT PRIMARY KEY,
                        query TEXT NOT NULL,
                        status TEXT NOT NULL,
                        selected_model TEXT,
                        routing_reason TEXT,
                        input_tokens INTEGER,
                        output_tokens INTEGER,
                        latency_ms REAL,
                        estimated_cost REAL,
                        cache_similarity REAL,
                        validation_reason TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def _save_once(self, log: RequestLog) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO request_logs (
                    request_id,
                    query,
                    status,
                    selected_model,
                    routing_reason,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    estimated_cost,
                    cache_similarity,
                    validation_reason,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.request_id,
                    log.query,
                    log.status,
                    log.selected_model,
                    log.routing_reason,
                    log.input_tokens,
                    log.output_tokens,
                    log.latency_ms,
                    log.estimated_cost,
                    log.cache_similarity,
                    log.validation_reason,
                    log.created_at.isoformat(),
                ),
            )

    @staticmethod
    def _is_lock_error(error: sqlite3.OperationalError) -> bool:
        message = str(error).lower()

        return "locked" in message or "busy" in message

    def save(self, log: RequestLog) -> None:
        for attempt in range(SAVE_RETRY_ATTEMPTS):
            try:
                with self._write_lock:
                    self._save_once(log)
                return
            except sqlite3.OperationalError as error:
                if (
                    attempt == SAVE_RETRY_ATTEMPTS - 1
                    or not self._is_lock_error(error)
                ):
                    raise

                time.sleep(
                    SAVE_RETRY_INITIAL_DELAY_SECONDS * (2**attempt)
                )
