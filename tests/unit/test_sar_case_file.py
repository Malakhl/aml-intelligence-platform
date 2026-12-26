"""The SAR must explain the case, check itself again, and say what is missing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from agents.graph import run_investigation
from core.config import Settings
from domain.contracts import CanonicalRiskAssessment
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import (
    StructuredSarReport,
    build_structured_sar_report,
    render_sar_html,
    render_sar_json,
    render_sar_pdf,
)
from tests.unit.test_sar_exporter import _elliptic_case, _paysim_case

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Settings(_env_file=None, project_root=ROOT)
RULES = SETTINGS.load_yaml_config("typologies.yaml")
_SAVED = json.loads((ROOT / "tests/fixtures/narrative_cases.json").read_text(encoding="utf-8"))
CASES = {
    **{
        name: CanonicalRiskAssessment.model_validate(_SAVED[name]["assessment"])
        for name in ("CRITICAL", "LOW")
    },
    "PAYSIM": _paysim_case(),
    "ELLIPTIC": _elliptic_case(),
}


def _investigate(name: str) -> dict[str, Any]:
    return run_investigation(CASES[name], settings=SETTINGS, persist=False)


def _sar(name: str, investigation: dict[str, Any]) -> StructuredSarReport:
    case = CASES[name]
    return build_structured_sar_report(
        investigation=investigation,
        assessment=case,
        pattern_report=detect_graph_patterns(
            case.subgraph, settings=SETTINGS, typologies_cfg=RULES
        ),
        typology_rules=RULES,
        risk_tiers=SETTINGS.load_yaml_config("models.yaml")["risk_tiers"],
    )


def _pdf_text(sar: StructuredSarReport) -> str:
    with pymupdf.open(stream=render_sar_pdf(sar), filetype="pdf") as doc:
        return " ".join(" ".join(page.get_text() for page in doc).split())


@pytest.mark.parametrize("name", list(CASES))
def test_sar_explains_the_case_in_every_format(name: str) -> None:
    sar = _sar(name, _investigate(name))
    case_file = sar.case_file
    assert case_file is not None
    assert case_file.export_check.passed, case_file.export_check.issues
    assert sar.verified_grounded_claims.grounding_verified is True
    assert sar.quality_rubric is not None and sar.quality_rubric.rubric_score == 6
    assert case_file.explanation.source == "stored_investigation"
    assert len(case_file.explanation.paragraphs) == 5
    assert case_file.explanation.evidence
    assert all(item.source_paths for item in case_file.explanation.evidence)

    html, pdf = render_sar_html(sar), _pdf_text(sar)
    for text in (html, pdf):
        for paragraph in case_file.explanation.paragraphs:
            assert paragraph.title in text
        for title in ("Agent steps", "Analyst checklist", "Report quality (6 of 6)"):
            assert title in text
        assert all(table.title in text for table in case_file.key_tables)
    assert StructuredSarReport.model_validate_json(render_sar_json(sar)) == sar


def test_key_tables_start_with_the_focal_record() -> None:
    for name in CASES:
        case_file = _sar(name, _investigate(name)).case_file
        assert case_file is not None
        focal = [t for t in case_file.key_tables if "Role" in t.columns]
        assert focal and all(table.rows[0][-1] == "Focal" for table in focal)
        assert all(len(t.rows) == min(t.total_rows, 12) for t in case_file.key_tables)


def test_changed_report_is_not_shown_as_verified() -> None:
    investigation = _investigate("CRITICAL")
    changed = copy.deepcopy(investigation)
    changed["final_report"]["benign_alternatives"] = ["The customer confirmed it by phone."]
    changed["recommended_action"] = "DISMISS_LOW_RISK"
    sar = _sar("CRITICAL", changed)
    assert sar.case_file is not None
    assert sar.verified_grounded_claims.grounding_verified is False
    assert sar.quality_rubric is not None
    assert sar.quality_rubric.verifier_grounding_passed == 0
    # The explanation is written from evidence computed again, and says so.
    assert sar.case_file.explanation.source == "recomputed"
    for text in (render_sar_html(sar), _pdf_text(sar)):
        assert "ACTION_MISMATCH" in text and "UNSUPPORTED_FREE_TEXT" in text
        assert "VERIFIED GROUNDED" not in text


def test_missing_traces_give_a_recomputed_explanation() -> None:
    sar = _sar("CRITICAL", {**_investigate("CRITICAL"), "traces": []})
    assert sar.case_file is not None
    assert sar.case_file.export_check.passed
    assert sar.case_file.explanation.source == "recomputed"
    assert len(sar.case_file.explanation.paragraphs) == 5


def test_export_check_cannot_verify_what_was_stored_as_unverified() -> None:
    sar = _sar("CRITICAL", {**_investigate("CRITICAL"), "grounding_verified": False})
    assert sar.case_file is not None and sar.case_file.export_check.passed
    assert sar.verified_grounded_claims.grounding_verified is False


def test_packets_saved_before_the_case_file_existed_still_render() -> None:
    sar = _sar("CRITICAL", _investigate("CRITICAL")).model_copy(update={"case_file": None})
    assert "Case Explanation" not in render_sar_html(sar)
    assert "Case Explanation" not in _pdf_text(sar)
