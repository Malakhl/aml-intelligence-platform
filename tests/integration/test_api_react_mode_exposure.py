"""API integration coverage for SAR ReAct mode exposure decision."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings


def test_api_rejects_react_mode_until_architecturally_approved() -> None:
    app = create_app(Settings(_env_file=None, neo4j_user=None, neo4j_password=None))
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/investigations/paysim/ps_a/run",
            json={"mode": "react"},
        )
    assert resp.status_code == 422
    body = resp.json()
    assert "detail" in body
