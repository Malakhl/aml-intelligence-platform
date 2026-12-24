"""SQLite repositories enforcing strict evaluation-label isolation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator

from core.exceptions import DataLeakageError, StaleInvestigationError
from domain.contracts import EvaluationLabelAuditDTO, StrictBaseModel, validate_sha256_hex
from domain.enums import DataSplit, DatasetId, DispositionStatus, ExecutionMode, GraphOntology
from storage.sqlite_db import sqlite_session

_VALID_SPLITS: frozenset[str] = frozenset({s.value for s in DataSplit})
_VALID_GROUND_TRUTH: dict[DatasetId, frozenset[str]] = {
    DatasetId.PAYSIM: frozenset({"0", "1"}),
    DatasetId.ELLIPTIC: frozenset({"illicit", "licit", "unknown"}),
}


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted in ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def _batched(iterable: Iterable[tuple[str, str, str, str]], size: int) -> Iterator[list[tuple[str, str, str, str]]]:
    batch: list[tuple[str, str, str, str]] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


class DatasetRegistryRecord(StrictBaseModel):
    """Typed registry record summarizing dataset verification and split boundaries."""

    dataset_id: DatasetId
    graph_ontology: GraphOntology
    file_sha256: str
    file_checksums: dict[str, str]
    raw_record_count: int = Field(ge=0)
    train_cutoff: int = Field(ge=1)
    val_cutoff: int = Field(ge=1)
    proxy_caveat: str = Field(min_length=10)
    ingested_at: str | None = None

    @field_validator("file_sha256")
    @classmethod
    def check_file_sha256(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("file_checksums")
    @classmethod
    def check_file_checksums(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("file_checksums cannot be empty.")
        return {k: validate_sha256_hex(v) for k, v in value.items()}


class DatasetRegistryRepository:
    """Repository managing dataset provenance, checksums, and split metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def upsert_dataset(self, record: DatasetRegistryRecord) -> None:
        """Insert or update dataset metadata in `datasets_registry`."""
        ingested_at = record.ingested_at or utc_now_iso()
        checksums_json = json.dumps(record.file_checksums, sort_keys=True)
        with sqlite_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO datasets_registry (
                    dataset_id, graph_ontology, file_sha256, file_checksums_json,
                    raw_record_count, train_cutoff, val_cutoff, proxy_caveat, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    graph_ontology = excluded.graph_ontology,
                    file_sha256 = excluded.file_sha256,
                    file_checksums_json = excluded.file_checksums_json,
                    raw_record_count = excluded.raw_record_count,
                    train_cutoff = excluded.train_cutoff,
                    val_cutoff = excluded.val_cutoff,
                    proxy_caveat = excluded.proxy_caveat,
                    ingested_at = excluded.ingested_at;
                """,
                (
                    record.dataset_id.value,
                    record.graph_ontology.value,
                    record.file_sha256,
                    checksums_json,
                    record.raw_record_count,
                    record.train_cutoff,
                    record.val_cutoff,
                    record.proxy_caveat,
                    ingested_at,
                ),
            )

    def get_dataset(self, dataset_id: DatasetId) -> dict[str, Any] | None:
        """Fetch registered dataset metadata by identifier."""
        with sqlite_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM datasets_registry WHERE dataset_id = ?;",
                (dataset_id.value,),
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["file_checksums"] = json.loads(payload.pop("file_checksums_json"))
        return payload

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all registered datasets ordered by identifier."""
        with sqlite_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM datasets_registry ORDER BY dataset_id ASC;"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["file_checksums"] = json.loads(payload.pop("file_checksums_json"))
            results.append(payload)
        return results


class AuditLogRepository:
    """Append-only operational audit event repository."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def log_event(
        self,
        actor: str,
        action: str,
        details: dict[str, Any] | None = None,
        dataset_id: DatasetId | None = None,
        record_id: str | None = None,
        investigation_id: str | None = None,
    ) -> int:
        """Append an audit log entry and return its assigned event_id."""
        details_json = json.dumps(details or {}, sort_keys=True, default=str)
        created_at = utc_now_iso()
        with sqlite_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_logs (
                    actor, action, dataset_id, record_id, investigation_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    actor,
                    action,
                    dataset_id.value if dataset_id else None,
                    record_id,
                    investigation_id,
                    details_json,
                    created_at,
                ),
            )
            return int(cursor.lastrowid)

    def list_events(self, dataset_id: DatasetId | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve recent audit events ordered newest-first."""
        with sqlite_session(self.db_path) as conn:
            if dataset_id is None:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY event_id DESC LIMIT ?;",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE dataset_id = ? ORDER BY event_id DESC LIMIT ?;",
                    (dataset_id.value, limit),
                ).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json"))
            events.append(item)
        return events


class EvaluationLabelRepository:
    """Strictly isolated repository for proxy ground-truth evaluation labels.

    Must NEVER be imported or queried by feature engineering, scoring, XAI,
    LangGraph agents, or operational API case/alert endpoints.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def replace_dataset_labels(
        self,
        dataset_id: DatasetId,
        label_rows: Iterable[tuple[str, str, str, str]],
        batch_size: int = 50_000,
    ) -> int:
        """Atomically replace all isolated evaluation labels for `dataset_id`.

        Each element in `label_rows` is `(record_id, split, proxy_ground_truth, label_source)`.
        """
        allowed_truths = _VALID_GROUND_TRUTH[dataset_id]
        created_at = utc_now_iso()
        inserted = 0

        with sqlite_session(self.db_path) as conn:
            conn.execute(
                "DELETE FROM evaluation_labels WHERE dataset_id = ?;",
                (dataset_id.value,),
            )
            sql = """
                INSERT INTO evaluation_labels (
                    dataset_id, record_id, split, proxy_ground_truth, label_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
            """
            for batch in _batched(label_rows, batch_size):
                params: list[tuple[str, str, str, str, str, str]] = []
                for record_id, split, truth, label_source in batch:
                    if not record_id:
                        raise DataLeakageError("Evaluation label record_id cannot be empty.")
                    if split not in _VALID_SPLITS:
                        raise DataLeakageError(
                            f"Invalid evaluation label split '{split}' for {dataset_id.value}:{record_id}."
                        )
                    if truth not in allowed_truths:
                        raise DataLeakageError(
                            f"Invalid proxy_ground_truth '{truth}' for {dataset_id.value}; "
                            f"expected one of {sorted(allowed_truths)}."
                        )
                    params.append(
                        (
                            dataset_id.value,
                            record_id,
                            split,
                            truth,
                            label_source,
                            created_at,
                        )
                    )
                conn.executemany(sql, params)
                inserted += len(params)

        return inserted

    def get_label(self, dataset_id: DatasetId, record_id: str) -> EvaluationLabelAuditDTO | None:
        """Look up a single record's isolated proxy ground-truth label for research evaluation."""
        with sqlite_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT dataset_id, record_id, split, proxy_ground_truth, label_source
                FROM evaluation_labels
                WHERE dataset_id = ? AND record_id = ?;
                """,
                (dataset_id.value, record_id),
            ).fetchone()
        if row is None:
            return None
        return EvaluationLabelAuditDTO(
            dataset_id=DatasetId(row["dataset_id"]),
            record_id=row["record_id"],
            split=row["split"],
            proxy_ground_truth=row["proxy_ground_truth"],
            label_source=row["label_source"],
        )

    def get_labels_by_split(
        self,
        dataset_id: DatasetId,
        split: DataSplit | None = None,
    ) -> dict[str, str]:
        """Return `{record_id: proxy_ground_truth}` for evaluation/training only."""
        with sqlite_session(self.db_path) as conn:
            if split is None:
                rows = conn.execute(
                    """
                    SELECT record_id, proxy_ground_truth
                    FROM evaluation_labels
                    WHERE dataset_id = ?;
                    """,
                    (dataset_id.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT record_id, proxy_ground_truth
                    FROM evaluation_labels
                    WHERE dataset_id = ? AND split = ?;
                    """,
                    (dataset_id.value, split.value),
                ).fetchall()
        return {row["record_id"]: row["proxy_ground_truth"] for row in rows}

    def count_by_split_and_label(self, dataset_id: DatasetId) -> dict[str, dict[str, int]]:
        """Summarize evaluation-label counts grouped by `(split, proxy_ground_truth)`."""
        with sqlite_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT split, proxy_ground_truth, COUNT(*) AS cnt
                FROM evaluation_labels
                WHERE dataset_id = ?
                GROUP BY split, proxy_ground_truth
                ORDER BY split ASC, proxy_ground_truth ASC;
                """,
                (dataset_id.value,),
            ).fetchall()
        summary: dict[str, dict[str, int]] = {}
        for row in rows:
            summary.setdefault(row["split"], {})[row["proxy_ground_truth"]] = int(row["cnt"])
        return summary


_VALID_RISK_TIERS: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})


class ScoreRepository:
    """Operational repository managing model risk scores and top-k SHAP summaries.

    Strictly contains ZERO ground-truth labels (`isFraud`, `class`, `proxy_ground_truth`)
    and NEVER joins or queries isolated ground-truth label tables.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def upsert_scored_records(
        self,
        records: Iterable[dict[str, Any]],
        batch_size: int = 5000,
    ) -> int:
        """Upsert calibrated risk scores and top-k SHAP JSON into `scored_records`."""
        scored_at = utc_now_iso()
        upserted = 0
        sql = """
            INSERT INTO scored_records (
                dataset_id, record_id, split, temporal_index, entity_focus_label,
                model_run_id, feature_track, feature_source_track,
                raw_probability, calibrated_probability,
                risk_score, risk_tier, graph_contrib_ratio, shap_summary_json, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id, record_id, model_run_id) DO UPDATE SET
                split = excluded.split,
                temporal_index = excluded.temporal_index,
                entity_focus_label = excluded.entity_focus_label,
                feature_track = excluded.feature_track,
                feature_source_track = excluded.feature_source_track,
                raw_probability = excluded.raw_probability,
                calibrated_probability = excluded.calibrated_probability,
                risk_score = excluded.risk_score,
                risk_tier = excluded.risk_tier,
                graph_contrib_ratio = excluded.graph_contrib_ratio,
                shap_summary_json = excluded.shap_summary_json,
                scored_at = excluded.scored_at;
        """

        batch: list[tuple[Any, ...]] = []
        with sqlite_session(self.db_path) as conn:
            for item in records:
                for forbidden in ("proxy_ground_truth", "isFraud", "class", "raw_class"):
                    if forbidden in item:
                        raise DataLeakageError(
                            f"Forbidden ground-truth key '{forbidden}' passed to ScoreRepository."
                        )
                tier = str(item["risk_tier"])
                if tier not in _VALID_RISK_TIERS:
                    raise ValueError(f"Invalid risk_tier '{tier}'.")
                shap_json = item.get("shap_summary_json")
                if shap_json is None:
                    shap_json = json.dumps(item.get("top_attributions", []), default=str)
                batch.append(
                    (
                        str(item["dataset_id"]),
                        str(item["record_id"]),
                        str(item["split"]),
                        int(item["temporal_index"]),
                        str(item["entity_focus_label"]),
                        str(item["model_run_id"]),
                        str(item["feature_track"]),
                        (
                            str(item["feature_source_track"])
                            if item.get("feature_source_track") is not None
                            else None
                        ),
                        float(item["raw_probability"]),
                        float(item["calibrated_probability"]),
                        float(item["risk_score"]),
                        tier,
                        float(item["graph_contrib_ratio"]),
                        shap_json,
                        str(item.get("scored_at") or scored_at),
                    )
                )
                if len(batch) >= batch_size:
                    conn.executemany(sql, batch)
                    upserted += len(batch)
                    batch = []
            if batch:
                conn.executemany(sql, batch)
                upserted += len(batch)
        return upserted

    def get_scored_record(
        self,
        dataset_id: DatasetId,
        record_id: str,
        model_run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch latest or exact-run scored record without any evaluation labels."""
        with sqlite_session(self.db_path) as conn:
            if model_run_id is None:
                row = conn.execute(
                    """
                    SELECT * FROM scored_records
                    WHERE dataset_id = ? AND record_id = ?
                    ORDER BY scored_at DESC LIMIT 1;
                    """,
                    (dataset_id.value, record_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM scored_records
                    WHERE dataset_id = ? AND record_id = ? AND model_run_id = ?;
                    """,
                    (dataset_id.value, record_id, model_run_id),
                ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["top_attributions"] = json.loads(payload.pop("shap_summary_json"))
        # Provenance column is stored for audit only and is not part of the API contract.
        payload.pop("feature_source_track", None)
        return payload

    def list_alerts(
        self,
        dataset_id: DatasetId,
        *,
        split: str | None = None,
        risk_tier: str | None = None,
        min_score: float = 0.0,
        model_run_id: str | None = None,
        sort_by: str = "risk_score",
        sort_order: str = "desc",
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated sorted triage queue with zero ground truth."""
        allowed_sort = {
            "risk_score": "risk_score",
            "temporal_index": "temporal_index",
            "calibrated_probability": "calibrated_probability",
            "graph_contrib_ratio": "graph_contrib_ratio",
        }
        order_col = allowed_sort.get(sort_by)
        if order_col is None:
            raise ValueError(f"Unsupported sort_by '{sort_by}'. Allowed: {sorted(allowed_sort)}.")
        dir_sql = {"asc": "ASC", "desc": "DESC"}.get(sort_order.lower())
        if dir_sql is None:
            raise ValueError(f"Unsupported sort_order '{sort_order}'. Allowed: ['asc', 'desc'].")

        clauses = ["dataset_id = ?", "risk_score >= ?"]
        params: list[Any] = [dataset_id.value, float(min_score)]
        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if risk_tier is not None:
            clauses.append("risk_tier = ?")
            params.append(risk_tier)
        if model_run_id is not None:
            clauses.append("model_run_id = ?")
            params.append(model_run_id)

        where_sql = " AND ".join(clauses)
        offset = max(0, (max(1, page) - 1) * max(1, page_size))

        with sqlite_session(self.db_path) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM scored_records WHERE {where_sql};",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT * FROM scored_records
                WHERE {where_sql}
                ORDER BY {order_col} {dir_sql}, temporal_index DESC, record_id ASC
                LIMIT ? OFFSET ?;
                """,
                [*params, int(page_size), int(offset)],
            ).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["top_attributions"] = json.loads(item.pop("shap_summary_json"))
            item.pop("feature_source_track", None)
            items.append(item)
        return items, total

    def count_by_risk_tier(
        self,
        dataset_id: DatasetId,
        *,
        split: str | None = None,
        model_run_id: str | None = None,
    ) -> dict[str, int]:
        """Count scored alerts grouped by `risk_tier`."""
        clauses = ["dataset_id = ?"]
        params: list[Any] = [dataset_id.value]
        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if model_run_id is not None:
            clauses.append("model_run_id = ?")
            params.append(model_run_id)
        where_sql = " AND ".join(clauses)
        with sqlite_session(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT risk_tier, COUNT(*) AS cnt
                FROM scored_records
                WHERE {where_sql}
                GROUP BY risk_tier;
                """,
                params,
            ).fetchall()
        return {row["risk_tier"]: int(row["cnt"]) for row in rows}


_FORBIDDEN_AGENT_TRUTH_KEYS: frozenset[str] = frozenset(
    {"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class", "raw_class"}
)
_VALID_EXECUTION_MODES: frozenset[str] = frozenset({e.value for e in ExecutionMode})
_VALID_INVESTIGATION_STATUSES: frozenset[str] = frozenset(
    {"RUNNING", "COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"}
)
_VALID_DISPOSITIONS: frozenset[str] = frozenset({d.value for d in DispositionStatus})


def _assert_no_truth_keys(payload: Any, *, context: str) -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in _FORBIDDEN_AGENT_TRUTH_KEYS:
                raise DataLeakageError(f"Forbidden label key '{k}' found in {context}.")
            _assert_no_truth_keys(v, context=context)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_truth_keys(item, context=context)


class InvestigationRepository:
    """Operational repository persisting LangGraph investigations, agent traces, and audit events."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def save_investigation(
        self,
        *,
        investigation_id: str,
        dataset_id: DatasetId,
        record_id: str,
        model_run_id: str,
        execution_mode: str,
        status: str,
        grounding_verified: bool,
        grounding_warnings: list[str],
        recommended_action: str,
        final_report: dict[str, Any],
        traces: list[dict[str, Any]],
        pattern_agent_mode: str | None = None,
        pattern_analysis: dict[str, Any] | None = None,
        pattern_agent_fallback_reason: str | None = None,
        requested_provider: str | None = None,
        actual_provider: str | None = None,
        deterministic_fallback_used: bool | None = None,
        narrative: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist investigation record, ordered agent execution traces, and audit entry atomically."""
        if execution_mode not in _VALID_EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_mode '{execution_mode}'. Must be one of {sorted(_VALID_EXECUTION_MODES)}."
            )
        if status not in _VALID_INVESTIGATION_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Must be one of {sorted(_VALID_INVESTIGATION_STATUSES)}."
            )
        _assert_no_truth_keys(final_report, context="InvestigationRepository.final_report")
        _assert_no_truth_keys(traces, context="InvestigationRepository.traces")
        if pattern_analysis is not None:
            _assert_no_truth_keys(
                pattern_analysis, context="InvestigationRepository.pattern_analysis"
            )
        if narrative is not None:
            _assert_no_truth_keys(narrative, context="InvestigationRepository.narrative")

        now = utc_now_iso()
        with sqlite_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO investigations (
                    investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                    status, grounding_verified, grounding_warnings_json, recommended_action,
                    final_report_json, analyst_disposition, analyst_notes,
                    pattern_agent_mode, pattern_analysis_json, pattern_agent_fallback_reason,
                    requested_provider, actual_provider, deterministic_fallback_used,
                    narrative_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(investigation_id) DO UPDATE SET
                    execution_mode = excluded.execution_mode,
                    status = excluded.status,
                    grounding_verified = excluded.grounding_verified,
                    grounding_warnings_json = excluded.grounding_warnings_json,
                    recommended_action = excluded.recommended_action,
                    final_report_json = excluded.final_report_json,
                    pattern_agent_mode = excluded.pattern_agent_mode,
                    pattern_analysis_json = excluded.pattern_analysis_json,
                    pattern_agent_fallback_reason = excluded.pattern_agent_fallback_reason,
                    requested_provider = excluded.requested_provider,
                    actual_provider = excluded.actual_provider,
                    deterministic_fallback_used = excluded.deterministic_fallback_used,
                    narrative_json = excluded.narrative_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    investigation_id,
                    dataset_id.value,
                    record_id,
                    model_run_id,
                    execution_mode,
                    status,
                    1 if grounding_verified else 0,
                    json.dumps(grounding_warnings),
                    recommended_action,
                    json.dumps(final_report, default=str),
                    pattern_agent_mode,
                    json.dumps(pattern_analysis, default=str)
                    if pattern_analysis is not None
                    else None,
                    pattern_agent_fallback_reason,
                    requested_provider,
                    actual_provider,
                    None if deterministic_fallback_used is None else int(deterministic_fallback_used),
                    None if narrative is None else json.dumps(narrative, default=str),
                    now,
                    now,
                ),
            )
            conn.execute(
                "DELETE FROM agent_execution_traces WHERE investigation_id = ?;",
                (investigation_id,),
            )
            for idx, tr in enumerate(traces, start=1):
                trace_id = str(tr.get("trace_id") or f"tr_{investigation_id}_{idx}")
                conn.execute(
                    """
                    INSERT INTO agent_execution_traces (
                        trace_id, investigation_id, step_order, agent_name, iteration,
                        input_digest_json, output_payload_json, latency_ms, token_usage_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        trace_id,
                        investigation_id,
                        idx,
                        str(tr["agent_name"]),
                        int(tr.get("iteration", 1)),
                        json.dumps(tr.get("input_digest") or {}, default=str),
                        json.dumps(tr.get("output_payload") or {}, default=str),
                        float(tr.get("latency_ms", 0.0)),
                        json.dumps(tr["token_usage"], default=str) if tr.get("token_usage") is not None else None,
                        str(tr.get("created_at") or now),
                    ),
                )
            # Completion is a lifecycle event, not a save attempt: write it once per
            # investigation_id so repeated idempotent saves cannot duplicate it.
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor, action, dataset_id, record_id, investigation_id, details_json, created_at
                )
                SELECT ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM audit_logs
                    WHERE action = 'investigation_completed' AND investigation_id = ?
                );
                """,
                (
                    "system",
                    "investigation_completed",
                    dataset_id.value,
                    record_id,
                    investigation_id,
                    json.dumps(
                        {
                            "execution_mode": execution_mode,
                            "status": status,
                            "grounding_verified": bool(grounding_verified),
                            "recommended_action": recommended_action,
                            "trace_count": len(traces),
                        }
                    ),
                    now,
                    investigation_id,
                ),
            )
        loaded = self.get_investigation(investigation_id)
        assert loaded is not None
        return loaded

    def get_investigation(self, investigation_id: str) -> dict[str, Any] | None:
        """Fetch an investigation along with ordered `agent_execution_traces`."""
        with sqlite_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM investigations WHERE investigation_id = ?;",
                (investigation_id,),
            ).fetchone()
            if row is None:
                return None
            trace_rows = conn.execute(
                """
                SELECT * FROM agent_execution_traces
                WHERE investigation_id = ?
                ORDER BY step_order ASC;
                """,
                (investigation_id,),
            ).fetchall()

        inv = dict(row)
        inv["grounding_verified"] = bool(inv["grounding_verified"])
        inv["grounding_warnings"] = json.loads(inv.pop("grounding_warnings_json"))
        inv["final_report"] = json.loads(inv.pop("final_report_json"))
        raw_pattern_analysis = inv.pop("pattern_analysis_json", None)
        inv["pattern_analysis"] = (
            json.loads(raw_pattern_analysis) if raw_pattern_analysis else None
        )
        inv["pattern_agent_mode"] = inv.get("pattern_agent_mode")
        inv["pattern_agent_fallback_reason"] = inv.get("pattern_agent_fallback_reason")
        # NULL means the row predates this column; it must not be shown as "no fallback".
        raw_fallback = inv.get("deterministic_fallback_used")
        inv["deterministic_fallback_used"] = None if raw_fallback is None else bool(raw_fallback)
        raw_narrative = inv.pop("narrative_json", None)
        inv["narrative"] = json.loads(raw_narrative) if raw_narrative else None
        if inv["narrative"] is not None:
            # Rejected text stays in the database for audit and is never returned to a reader.
            inv["narrative"].pop("rejected_drafts", None)
        traces: list[dict[str, Any]] = []
        for tr in trace_rows:
            t = dict(tr)
            t["input_digest"] = json.loads(t.pop("input_digest_json"))
            t["output_payload"] = json.loads(t.pop("output_payload_json"))
            raw_tok = t.pop("token_usage_json")
            t["token_usage"] = json.loads(raw_tok) if raw_tok is not None else None
            traces.append(t)
        inv["traces"] = traces
        inv["reflection_trace"] = [
            tr["output_payload"]["reflection_entry"]
            for tr in traces
            if isinstance(tr.get("output_payload"), dict)
            and isinstance(tr["output_payload"].get("reflection_entry"), dict)
        ]
        return inv

    def list_investigations(
        self,
        *,
        dataset_id: DatasetId | None = None,
        record_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List recent investigations filtered optionally by dataset_id and record_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id.value)
        if record_id is not None:
            clauses.append("record_id = ?")
            params.append(record_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with sqlite_session(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                       status, grounding_verified, grounding_warnings_json, recommended_action,
                       analyst_disposition, analyst_notes, pattern_agent_mode,
                       created_at, updated_at
                FROM investigations
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                [*params, int(limit)],
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["grounding_verified"] = bool(item["grounding_verified"])
            item["grounding_warnings"] = json.loads(item.pop("grounding_warnings_json"))
            results.append(item)
        return results

    def list_investigations_paginated(
        self,
        *,
        dataset_id: DatasetId | None = None,
        record_id: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated investigation summaries and total matching count."""
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id.value)
        if record_id is not None:
            clauses.append("record_id = ?")
            params.append(record_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = max(0, (max(1, page) - 1) * max(1, page_size))
        with sqlite_session(self.db_path) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM investigations {where_sql};",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                       status, grounding_verified, grounding_warnings_json, recommended_action,
                       analyst_disposition, analyst_notes, pattern_agent_mode,
                       created_at, updated_at
                FROM investigations
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?;
                """,
                [*params, int(page_size), int(offset)],
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["grounding_verified"] = bool(item["grounding_verified"])
            item["grounding_warnings"] = json.loads(item.pop("grounding_warnings_json"))
            results.append(item)
        return results, total

    def update_analyst_disposition(
        self,
        investigation_id: str,
        *,
        disposition: str,
        notes: str = "",
        actor: str = "analyst",
        expected_updated_at: str | None = None,
    ) -> dict[str, Any] | None:
        """Record human-in-the-loop analyst disposition & append an audit log entry.

        With `expected_updated_at`, raise `StaleInvestigationError` if someone saved in between.
        """
        if disposition not in _VALID_DISPOSITIONS:
            raise ValueError(
                f"Invalid analyst disposition '{disposition}'. Must be one of {sorted(_VALID_DISPOSITIONS)}."
            )
        now = utc_now_iso()
        with sqlite_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT dataset_id, record_id, analyst_disposition, updated_at "
                "FROM investigations WHERE investigation_id = ?;",
                (investigation_id,),
            ).fetchone()
            if row is None:
                return None
            if expected_updated_at is not None and row["updated_at"] != expected_updated_at:
                raise StaleInvestigationError(
                    f"Investigation '{investigation_id}' was changed by someone else. "
                    "Reload it before saving the decision."
                )
            conn.execute(
                """
                UPDATE investigations
                SET analyst_disposition = ?, analyst_notes = ?, updated_at = ?
                WHERE investigation_id = ?;
                """,
                (disposition, notes, now, investigation_id),
            )
            conn.execute(
                """
                INSERT INTO audit_logs (
                    actor, action, dataset_id, record_id, investigation_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    actor,
                    "analyst_disposition_updated",
                    row["dataset_id"],
                    row["record_id"],
                    investigation_id,
                    json.dumps(
                        {
                            "disposition": disposition,
                            "previous_disposition": row["analyst_disposition"],
                            "notes": notes,
                        }
                    ),
                    now,
                ),
            )
        return self.get_investigation(investigation_id)


