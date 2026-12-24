"""Phase 06 integration tests for FastAPI backend endpoints, SSE streaming, gating, and RFC 7807."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import SecretStr

import run_batch_scoring
import run_ingestion
import run_training
from api.main import create_app
from core.config import Settings
from features.elliptic_features import build_elliptic_feature_matrices
from features.paysim_features import build_paysim_feature_matrices
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture


def _bootstrap_workspace(tmp_path: Path) -> Settings:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    db_path = tmp_path / "db" / "aml_ops.db"
    mlflow_db = tmp_path / "db" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{mlflow_db.as_posix()}"

    ps_csv = generate_paysim_fixture(raw_dir / "paysim", seed=42, num_rows=240)
    generate_elliptic_fixture(raw_dir / "elliptic", seed=42, num_nodes=130)

    assert run_ingestion.main(
        [
            "--dataset",
            "all",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--db-path",
            str(db_path),
            "--paysim-filename",
            ps_csv.name,
            "--skip-neo4j",
        ]
    ) == 0

    build_paysim_feature_matrices(proc_dir / "paysim")
    build_elliptic_feature_matrices(proc_dir / "elliptic")

    assert run_training.main(
        [
            "--dataset",
            "all",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(art_dir),
            "--tracking-uri",
            tracking_uri,
            "--n-estimators",
            "15",
        ]
    ) == 0

    assert run_batch_scoring.main(
        [
            "--dataset",
            "all",
            "--splits",
            "val",
            "test",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(art_dir),
            "--db-path",
            str(db_path),
        ]
    ) == 0

    return Settings(
        _env_file=None,
        project_root=Path(__file__).resolve().parents[2],
        data_raw_dir=raw_dir,
        data_processed_dir=proc_dir,
        data_artifacts_dir=art_dir,
        data_reports_dir=art_dir / "reports",
        sqlite_db_path=db_path,
        mlflow_tracking_uri=tracking_uri,
        paysim_raw_filename=ps_csv.name,
        neo4j_user=None,
        neo4j_password=None,
        enable_evaluation_label_endpoint=False,
    )


_FORBIDDEN_TRUTH_KEYS = frozenset({"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class"})


def _assert_no_truth_keys(payload: object, *, path: str = "$") -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            assert k not in _FORBIDDEN_TRUTH_KEYS, f"Forbidden ground-truth key {k!r} at {path}.{k}"
            _assert_no_truth_keys(v, path=f"{path}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            _assert_no_truth_keys(item, path=f"{path}[{idx}]")


def _assert_rfc7807(resp: Any, expected_status: int, *, expected_request_id: str | None = None) -> dict[str, Any]:
    assert resp.status_code == expected_status
    req_id = resp.headers.get("x-request-id")
    assert req_id, f"Missing X-Request-ID header on {expected_status} response"
    if expected_request_id is not None:
        assert req_id == expected_request_id
    assert resp.headers.get("content-type", "").startswith("application/problem+json")
    body = resp.json()
    assert set(body.keys()) == {"type", "title", "status", "detail", "request_id"}
    assert body["status"] == expected_status
    assert body["request_id"] == req_id
    return body


def _parse_sse_frames(raw_sse: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_sse.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.partition(":")[2].strip()
            elif line.startswith("data:"):
                data_lines.append(line.partition(":")[2].strip())
        assert event_name, f"SSE frame missing event line: {block!r}"
        assert data_lines, f"SSE frame missing data line: {block!r}"
        parsed = json.loads("\n".join(data_lines))
        frames.append((event_name, parsed))
    return frames


def test_api_endpoints_end_to_end_and_security_isolation(tmp_path: Path) -> None:
    settings = _bootstrap_workspace(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Health & X-Request-ID correlation header
        h_resp = client.get("/api/v1/health", headers={"X-Request-ID": "req-audit-001"})
        assert h_resp.status_code == 200
        assert h_resp.headers["X-Request-ID"] == "req-audit-001"
        h_data = h_resp.json()
        assert h_data["status"] == "ok"
        assert h_data["dependencies"]["sqlite"]["status"] == "healthy"
        assert h_data["llm_provider"] == "deterministic"

        # 2. Datasets inventory & async background dry-run ingest (202 Accepted)
        ds_resp = client.get("/api/v1/datasets")
        assert ds_resp.status_code == 200
        datasets_json = ds_resp.json()
        assert {d["dataset_id"] for d in datasets_json} == {"paysim", "elliptic"}
        assert all(d["ingested"] is True for d in datasets_json)

        ing_resp = client.post(
            "/api/v1/datasets/paysim/ingest",
            json={"dry_run": True, "skip_neo4j": True},
        )
        assert ing_resp.status_code == 202
        job_id = ing_resp.json()["job_id"]
        job_poll = client.get(f"/api/v1/datasets/jobs/{job_id}")
        assert job_poll.status_code == 200
        assert job_poll.json()["status"] in {"queued", "running", "completed"}

        # 2b. CORS preflight default Vite dev server origins
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            preflight = client.options(
                "/api/v1/alerts",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "X-API-Key,X-Request-ID",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == origin

        # 3. Models list & evaluation detail (+ 404 RFC 7807)
        m_resp = client.get("/api/v1/models")
        assert m_resp.status_code == 200
        assert m_resp.headers.get("x-request-id")
        models_list = m_resp.json()
        assert len(models_list) >= 13
        xgb_ps_run = next(
            m for m in models_list if m["dataset_id"] == "paysim" and m["feature_track"] == "paysim_pre_tx_causal" and m["model_family"] == "xgboost"
        )
        ev_resp = client.get(f"/api/v1/models/{xgb_ps_run['run_id']}/evaluation")
        assert ev_resp.status_code == 200
        assert ev_resp.json()["global_shap"]["max_additivity_error"] < 1e-4

        missing_ev = client.get("/api/v1/models/nonexistent_run_123/evaluation", headers={"X-Request-ID": "req-404-ev"})
        _assert_rfc7807(missing_ev, 404, expected_request_id="req-404-ev")

        # 4. Alerts triage queue (zero ground-truth fields + strict pagination bounds & distinct slices)
        ps_alerts_resp = client.get("/api/v1/alerts?dataset_id=paysim&split=test&page=1&page_size=2")
        assert ps_alerts_resp.status_code == 200
        assert ps_alerts_resp.headers.get("x-request-id")
        ps_page1_json = ps_alerts_resp.json()
        _assert_no_truth_keys(ps_page1_json)
        ps_alerts = ps_page1_json["items"]
        assert len(ps_alerts) == 2
        ps_rid = ps_alerts[0]["record_id"]

        ps_page2_resp = client.get("/api/v1/alerts?dataset_id=paysim&split=test&page=2&page_size=2")
        assert ps_page2_resp.status_code == 200
        ps_page2 = ps_page2_resp.json()["items"]
        assert len(ps_page2) > 0
        assert {item["record_id"] for item in ps_alerts}.isdisjoint({item["record_id"] for item in ps_page2})

        for bad_alert_qs in ("page=0&page_size=10", "page=1&page_size=201"):
            _assert_rfc7807(client.get(f"/api/v1/alerts?{bad_alert_qs}"), 422)

        el_alerts_resp = client.get("/api/v1/alerts?dataset_id=elliptic&split=test&sort_by=temporal_index&sort_order=desc")
        assert el_alerts_resp.status_code == 200
        el_alerts_json = el_alerts_resp.json()
        _assert_no_truth_keys(el_alerts_json)
        el_alerts = el_alerts_json["items"]
        assert len(el_alerts) > 0
        el_rid = el_alerts[0]["record_id"]

        # 5. Strictly gated /evaluation/labels must return 403 RFC 7807 by default
        gate_resp = client.get(f"/api/v1/evaluation/labels/paysim/{ps_rid}", headers={"X-Request-ID": "req-403-gate"})
        _assert_rfc7807(gate_resp, 403, expected_request_id="req-403-gate")

        # 6. POST /analyze & GET /graph & GET /patterns (+ 400 ConfigurationError & 422 validation RFC 7807)
        ana_resp = client.post("/api/v1/analyze", json={"dataset_id": "elliptic", "record_id": el_rid})
        assert ana_resp.status_code == 200
        ana_json = ana_resp.json()
        _assert_no_truth_keys(ana_json)
        assert ana_json["graph_ontology"] == "transaction_dependency_graph"

        bad_track_resp = client.post(
            "/api/v1/analyze",
            json={"dataset_id": "paysim", "record_id": ps_rid, "feature_track": "bad_track"},
            headers={"X-Request-ID": "req-400-track"},
        )
        _assert_rfc7807(bad_track_resp, 400, expected_request_id="req-400-track")

        graph_resp = client.get(f"/api/v1/graph/paysim/{ps_rid}?hops=2&max_nodes=120")
        assert graph_resp.status_code == 200
        graph_json = graph_resp.json()
        _assert_no_truth_keys(graph_json)
        assert graph_json["graph_ontology"] == "account_transfer_network"

        bad_hops = client.get(f"/api/v1/graph/paysim/{ps_rid}?hops=9")
        _assert_rfc7807(bad_hops, 422)

        pat_resp = client.get(f"/api/v1/patterns/paysim/{ps_rid}")
        assert pat_resp.status_code == 200
        pat_json = pat_resp.json()
        _assert_no_truth_keys(pat_json)
        assert "pattern_counts" in pat_json

        # 7. Run investigations -> SSE stream -> 404 unknown stream -> disposition PATCH -> Case Detail -> pagination
        run_inv_resp = client.post(
            f"/api/v1/investigations/elliptic/{el_rid}/run",
            json={"mode": "deterministic"},
        )
        assert run_inv_resp.status_code == 200
        inv_json = run_inv_resp.json()
        _assert_no_truth_keys(inv_json)
        inv_id = inv_json["investigation_id"]
        assert inv_json["grounding_verified"] is True
        assert inv_json["execution_mode"] == "deterministic"
        assert len(inv_json["traces"]) == 4
        # Deterministic pattern mode is recorded as such and persists no agent payload.
        assert inv_json["pattern_agent_mode"] == "deterministic"
        assert inv_json["pattern_analysis"] is None
        assert inv_json["pattern_agent_fallback_reason"] is None

        run_ps_inv = client.post(
            f"/api/v1/investigations/paysim/{ps_rid}/run",
            json={"mode": "deterministic"},
        )
        assert run_ps_inv.status_code == 200
        _assert_no_truth_keys(run_ps_inv.json())

        list_inv_p1 = client.get("/api/v1/investigations?page=1&page_size=1")
        list_inv_p2 = client.get("/api/v1/investigations?page=2&page_size=1")
        assert list_inv_p1.status_code == 200
        assert list_inv_p2.status_code == 200
        assert list_inv_p1.json()["total"] == 2
        assert list_inv_p1.json()["items"][0]["investigation_id"] != list_inv_p2.json()["items"][0]["investigation_id"]
        _assert_no_truth_keys(list_inv_p1.json())
        for bad_inv_qs in ("page=0&page_size=10", "page=1&page_size=201"):
            _assert_rfc7807(client.get(f"/api/v1/investigations?{bad_inv_qs}"), 422)

        missing_stream = client.get("/api/v1/investigations/inv_missing_999/stream", headers={"X-Request-ID": "req-404-sse"})
        _assert_rfc7807(missing_stream, 404, expected_request_id="req-404-sse")

        with client.stream("GET", f"/api/v1/investigations/{inv_id}/stream") as sse_resp:
            assert sse_resp.status_code == 200
            assert sse_resp.headers.get("x-request-id")
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            sse_body = "".join(sse_resp.iter_text())
        sse_frames = _parse_sse_frames(sse_body)
        sse_event_names = [evt for evt, _ in sse_frames]
        assert "agent_started" in sse_event_names
        assert "agent_completed" in sse_event_names
        assert sse_event_names[-1] == "done"
        assert sse_frames[-1][1]["investigation_id"] == inv_id
        assert sse_frames[-1][1]["grounding_verified"] is True

        patch_resp = client.patch(
            f"/api/v1/investigations/{inv_id}/disposition",
            json={"disposition": "ESCALATED", "notes": "Verified hub flow for SAR review.", "actor": "qa_analyst"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["analyst_disposition"] == "ESCALATED"

        case_resp = client.get(f"/api/v1/cases/elliptic/{el_rid}")
        assert case_resp.status_code == 200
        case_data = case_resp.json()
        _assert_no_truth_keys(case_data)
        assert case_data["latest_investigation"]["investigation_id"] == inv_id
        assert len(case_data["latest_investigation"]["reflection_trace"]) == 1
        assert case_data["latest_investigation"]["reflection_trace"][0]["version"] == "V1"
        assert case_data["latest_investigation"]["reflection_trace"][0]["verifier_passed"] is True
        assert case_data["assessment"]["subgraph"]["networkx_metrics"]["node_count"] >= 1

        # 7b. Dynamic Pydantic v2 Planner + Bounded Tool Use Copilot (POST /investigations/plan-query)
        plan_resp = client.post(
            "/api/v1/investigations/plan-query",
            json={
                "question": "Explain SHAP risk drivers, inspect subgraph NetworkX centrality, and detect AML patterns.",
                "dataset_id": "elliptic",
                "record_id": el_rid,
                "max_turns": 2,
                "mode": "deterministic",
            },
        )
        assert plan_resp.status_code == 200
        plan_json = plan_resp.json()
        _assert_no_truth_keys(plan_json)
        assert plan_json["max_turns"] == 2
        assert plan_json["turns_executed"] == 2
        assert plan_json["halted_by_max_turns"] is True
        assert len(plan_json["step_traces"]) >= 2
        assert plan_json["step_traces"][0]["status"] == "success"
        assert "get_shap_explanation" in plan_json["tool_outputs"]
        assert "Grounded AML Copilot Analysis" in plan_json["grounded_answer"]

        # 8. SAR report listing/pagination, JSON preview, JSON/HTML/PDF download & traversal/format validation
        reps_p1 = client.get("/api/v1/reports?page=1&page_size=1")
        reps_p2 = client.get("/api/v1/reports?page=2&page_size=1")
        assert reps_p1.status_code == 200
        assert reps_p2.status_code == 200
        assert reps_p1.json()["total"] == 2
        assert reps_p1.json()["items"][0]["report_id"] != reps_p2.json()["items"][0]["report_id"]
        _assert_no_truth_keys(reps_p1.json())
        for bad_rep_qs in ("page=0&page_size=10", "page=1&page_size=201"):
            _assert_rfc7807(client.get(f"/api/v1/reports?{bad_rep_qs}"), 422)

        rep_preview = client.get(f"/api/v1/reports/{inv_id}")
        assert rep_preview.status_code == 200
        rep_preview_json = rep_preview.json()
        _assert_no_truth_keys(rep_preview_json)
        assert rep_preview_json["analyst_review"]["analyst_disposition"] == "ESCALATED"
        assert rep_preview_json["analyst_review"]["review_complete"] is True
        assert rep_preview_json["quality_rubric"]["rubric_score"] == 6
        assert rep_preview_json["quality_rubric"]["verifier_grounding_passed"] == 1

        exp_json = client.get(f"/api/v1/reports/{inv_id}/export?format=json")
        assert exp_json.status_code == 200
        assert exp_json.headers["content-type"] == "application/json"
        assert exp_json.headers["content-disposition"] == f'attachment; filename="sar_{inv_id}.json"'
        _assert_no_truth_keys(exp_json.json())

        exp_html = client.get(f"/api/v1/reports/{inv_id}/export?format=html")
        assert exp_html.status_code == 200
        assert exp_html.headers["content-type"].startswith("text/html")
        assert exp_html.headers["content-disposition"] == f'attachment; filename="sar_{inv_id}.html"'
        assert el_rid in exp_html.text

        exp_pdf = client.get(f"/api/v1/reports/{inv_id}/export?format=pdf")
        assert exp_pdf.status_code == 200
        assert exp_pdf.headers["content-type"] == "application/pdf"
        assert exp_pdf.headers["content-disposition"] == f'attachment; filename="sar_{inv_id}.pdf"'
        assert exp_pdf.content.startswith(b"%PDF-")

        bad_fmt = client.get(f"/api/v1/reports/{inv_id}/export?format=xml")
        _assert_rfc7807(bad_fmt, 422)

        traversal_resp = client.get("/api/v1/reports/..%2Fsecret/export?format=json")
        assert traversal_resp.status_code in {404, 422}
        _assert_rfc7807(traversal_resp, traversal_resp.status_code)

        for unsafe_id in ("inv_bad%3Bheader", "inv_bad..id", "inv_bad$id"):
            unsafe_resp = client.get(f"/api/v1/reports/{unsafe_id}/export?format=json")
            _assert_rfc7807(unsafe_resp, 422)

    # 9. Verify gated /evaluation/labels works ONLY when explicitly enabled and optional X-API-Key guard works
    enabled_settings = settings.model_copy(
        update={"enable_evaluation_label_endpoint": True, "api_auth_key": SecretStr("test-api-secret-key")}
    )
    with TestClient(create_app(enabled_settings)) as gated_client:
        health_open = gated_client.get("/api/v1/health", headers={"X-Request-ID": "req-health-open"})
        assert health_open.status_code == 200
        assert health_open.headers["X-Request-ID"] == "req-health-open"

        unauth_missing = gated_client.get("/api/v1/alerts?dataset_id=paysim", headers={"X-Request-ID": "req-401-miss"})
        _assert_rfc7807(unauth_missing, 401, expected_request_id="req-401-miss")

        unauth_wrong = gated_client.get(
            "/api/v1/alerts?dataset_id=paysim",
            headers={"X-API-Key": "wrong-key", "X-Request-ID": "req-401-bad"},
        )
        _assert_rfc7807(unauth_wrong, 401, expected_request_id="req-401-bad")

        auth_ok = gated_client.get(
            f"/api/v1/evaluation/labels/paysim/{ps_rid}",
            headers={"X-API-Key": "test-api-secret-key"},
        )
        assert auth_ok.status_code == 200
        assert auth_ok.json()["proxy_ground_truth"] in {"0", "1"}


def test_openapi_schema_valid_and_complete() -> None:
    app = create_app(Settings(_env_file=None, neo4j_user=None, neo4j_password=None))
    schema = app.openapi()
    serialized = json.dumps(schema)
    assert len(serialized) > 10000
    assert str(schema.get("openapi", "")).startswith("3.")
    expected_paths = {
        "/api/v1/health",
        "/api/v1/datasets",
        "/api/v1/datasets/{dataset_id}/ingest",
        "/api/v1/datasets/jobs/{job_id}",
        "/api/v1/models",
        "/api/v1/models/{run_id}/evaluation",
        "/api/v1/alerts",
        "/api/v1/analyze",
        "/api/v1/cases/{dataset_id}/{record_id}",
        "/api/v1/graph/{dataset_id}/{record_id}",
        "/api/v1/patterns/{dataset_id}/{record_id}",
        "/api/v1/investigations",
        "/api/v1/investigations/plan-query",
        "/api/v1/investigations/{dataset_id}/{record_id}/run",
        "/api/v1/investigations/{investigation_id}/stream",
        "/api/v1/investigations/{investigation_id}/disposition",
        "/api/v1/reports",
        "/api/v1/reports/{investigation_id}",
        "/api/v1/reports/{investigation_id}/export",
        "/api/v1/evaluation/labels/{dataset_id}/{record_id}",
    }
    assert set(schema["paths"].keys()) == expected_paths


def test_static_ast_guard_forbids_evaluation_labels_in_operational_routers_and_reporting() -> None:
    backend_src = Path(__file__).resolve().parents[2] / "backend" / "src"
    files_to_check = [
        backend_src / "api" / "main.py",
        backend_src / "api" / "dependencies.py",
        backend_src / "api" / "schemas.py",
        *list((backend_src / "api" / "routers").rglob("*.py")),
        *list((backend_src / "reporting").rglob("*.py")),
    ]
    for py_file in files_to_check:
        if py_file.name == "evaluation.py":
            continue
        source = py_file.read_text(encoding="utf-8")
        assert "EvaluationLabelRepository" not in source, f"Forbidden import in {py_file}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "repositories" in node.module:
                imported = {alias.name for alias in node.names}
                assert "EvaluationLabelRepository" not in imported
