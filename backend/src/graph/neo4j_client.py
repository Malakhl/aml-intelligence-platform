"""Neo4j driver wrapper with env-based credentials, healthcheck, and transaction helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from core.config import Settings, get_settings
from core.exceptions import AMLPlatformError
from core.logging import get_logger

logger = get_logger(__name__)


class Neo4jConnectionError(AMLPlatformError):
    """Raised when Neo4j connectivity or query execution fails."""


class Neo4jClient:
    """Thin managed wrapper over the official Neo4j Python Bolt driver."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        driver: Driver | None = None,
        connection_timeout: float = 5.0,
        max_transaction_retry_time: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.uri = uri or self.settings.neo4j_uri
        self.database = database or self.settings.neo4j_database

        if driver is not None:
            self._driver = driver
            self._owns_driver = False
        else:
            if user is not None and password is not None:
                auth_user, auth_password = user, password
            else:
                auth_user, auth_password = self.settings.require_neo4j_credentials()
            driver_kwargs: dict[str, Any] = {
                "auth": (auth_user, auth_password),
                "connection_timeout": connection_timeout,
            }
            if max_transaction_retry_time is not None:
                driver_kwargs["max_transaction_retry_time"] = max_transaction_retry_time
            self._driver = GraphDatabase.driver(self.uri, **driver_kwargs)
            self._owns_driver = True

    def __enter__(self) -> Neo4jClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying Neo4j driver if owned by this wrapper."""
        if self._owns_driver and self._driver is not None:
            self._driver.close()

    def verify_connectivity(self) -> dict[str, Any]:
        """Verify Bolt connectivity and return a basic health payload."""
        try:
            self._driver.verify_connectivity()
            rows = self.execute_read("RETURN 1 AS ok;")
            ok = bool(rows and rows[0].get("ok") == 1)
            return {"status": "healthy" if ok else "degraded", "uri": self.uri, "database": self.database}
        except (Neo4jError, DriverError, OSError) as exc:
            raise Neo4jConnectionError(f"Neo4j connectivity check failed for {self.uri}: {exc}") from exc

    def execute_ddl(self, statements: Sequence[str]) -> None:
        """Execute schema constraint and index statements sequentially."""
        try:
            with self._driver.session(database=self.database) as session:
                for stmt in statements:
                    cleaned = stmt.strip()
                    if cleaned:
                        session.run(cleaned).consume()
        except (Neo4jError, DriverError, OSError) as exc:
            raise Neo4jConnectionError(f"Neo4j DDL execution failed: {exc}") from exc

    def execute_read(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a read transaction and return list of record dictionaries."""
        params = parameters or {}
        try:
            with self._driver.session(database=self.database) as session:
                return session.execute_read(lambda tx: [dict(record) for record in tx.run(query, params)])
        except (Neo4jError, DriverError, OSError) as exc:
            raise Neo4jConnectionError(f"Neo4j read query failed: {exc}") from exc

    def execute_write(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a write transaction and return list of record dictionaries."""
        params = parameters or {}
        try:
            with self._driver.session(database=self.database) as session:
                return session.execute_write(lambda tx: [dict(record) for record in tx.run(query, params)])
        except (Neo4jError, DriverError, OSError) as exc:
            raise Neo4jConnectionError(f"Neo4j write query failed: {exc}") from exc
