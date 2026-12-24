"""Evidence provenance checks for PaySim and Elliptic source records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.exceptions import ProvenanceMismatchError


def _value(row: Any, key: str) -> Any:
    if row is None:
        return None
    if isinstance(row, dict):
        return row.get(key)
    if hasattr(row, key):
        return getattr(row, key)
    try:
        return row[key]
    except Exception:  # noqa: BLE001
        return None


def _as_mapping(row: Any) -> dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "to_dict"):
        try:
            return dict(row.to_dict())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(row, "__dict__"):
        return dict(row.__dict__)
    try:
        return dict(row)
    except Exception:  # noqa: BLE001
        return {}


def read_paysim_manifest(processed_dir: Path) -> dict[str, Any] | None:
    """Read the PaySim ingest manifest when it is available."""
    manifest_path = Path(processed_dir) / "ingest_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ProvenanceMismatchError("PaySim ingest manifest is unreadable.") from exc
    if not isinstance(data, dict):
        raise ProvenanceMismatchError("PaySim ingest manifest is not a JSON object.")
    return data


def verify_paysim_provenance(
    *,
    record_id: str | None = None,
    feature_row: Any = None,
    split_row: Any = None,
    focal_edge: Any = None,
    processed_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> None:
    """Verify PaySim feature, split, and focal-edge source identity.

    PaySim uses its existing record_id, source_row_index, file_sha256, and step.
    Elliptic does not have an equivalent row-level source hash.
    """
    rows = [("feature row", feature_row), ("split row", split_row)]
    values: dict[str, dict[str, Any]] = {}
    for label, row in rows:
        if row is not None:
            values[label] = _as_mapping(row)

    if record_id is not None:
        for label, row_map in values.items():
            if "record_id" in row_map and str(row_map["record_id"]) != str(record_id):
                raise ProvenanceMismatchError(
                    f"PaySim {label} record_id does not match requested record_id."
                )
        if focal_edge is not None and _value(focal_edge, "record_id") is not None:
            if str(_value(focal_edge, "record_id")) != str(record_id):
                raise ProvenanceMismatchError("PaySim focal edge record_id does not match requested record_id.")

    keys = ("source_row_index", "file_sha256", "step")
    present_maps = [row_map for row_map in values.values()]
    for key in keys:
        found = [row_map.get(key) for row_map in present_maps if key in row_map]
        if len(found) > 1 and any(str(item) != str(found[0]) for item in found[1:]):
            raise ProvenanceMismatchError(f"PaySim {key} differs between feature and split rows.")

    if focal_edge is not None:
        edge_map = {"record_id": _value(focal_edge, "record_id")}
        for key in ("source_row_index", "file_sha256", "step"):
            edge_map[key] = _value(focal_edge, key)
        for source_label, row_map in values.items():
            for key in ("source_row_index", "file_sha256", "step", "record_id"):
                if key in row_map and key in edge_map and edge_map[key] is not None:
                    if str(row_map[key]) != str(edge_map[key]):
                        raise ProvenanceMismatchError(
                            f"PaySim focal edge {key} does not match the {source_label}."
                        )

    active_manifest = manifest
    if active_manifest is None and processed_dir is not None:
        active_manifest = read_paysim_manifest(processed_dir)
    if processed_dir is not None:
        if active_manifest is None:
            raise ProvenanceMismatchError("PaySim ingest manifest is missing.")
        expected_hash = active_manifest.get("file_sha256")
        if expected_hash is None:
            raise ProvenanceMismatchError("PaySim ingest manifest has no file_sha256.")
        for row_map in values.values():
            if "file_sha256" in row_map:
                if str(row_map["file_sha256"]).lower() != str(expected_hash).lower():
                    raise ProvenanceMismatchError(
                        "PaySim file_sha256 does not match the ingest manifest."
                    )
        if focal_edge is not None and _value(focal_edge, "file_sha256") is not None:
            if str(_value(focal_edge, "file_sha256")).lower() != str(expected_hash).lower():
                raise ProvenanceMismatchError(
                    "PaySim focal edge file_sha256 does not match the ingest manifest."
                )
    elif active_manifest is not None:
        expected_hash = active_manifest.get("file_sha256")
        if expected_hash is not None:
            for row_map in values.values():
                if "file_sha256" in row_map:
                    if str(row_map["file_sha256"]).lower() != str(expected_hash).lower():
                        raise ProvenanceMismatchError(
                            "PaySim file_sha256 does not match the ingest manifest."
                        )
            if focal_edge is not None and _value(focal_edge, "file_sha256") is not None:
                if str(_value(focal_edge, "file_sha256")).lower() != str(expected_hash).lower():
                    raise ProvenanceMismatchError(
                        "PaySim focal edge file_sha256 does not match the ingest manifest."
                    )


def verify_elliptic_identity(
    tx_id: str,
    time_step: int,
    *,
    split_row: Any = None,
    focal_node: Any = None,
    expected_split: str | None = None,
) -> None:
    """Verify Elliptic focal identity and split membership.

    Elliptic has no PaySim-equivalent row-level source hash. Verification is limited
    to txId, time_step, and the split in which the transaction was resolved.
    """
    split_map = _as_mapping(split_row)
    if not split_map and focal_node is None:
        raise ProvenanceMismatchError("Elliptic transaction is absent from split membership.")
    if split_map:
        if "txId" in split_map and str(split_map["txId"]) != str(tx_id):
            raise ProvenanceMismatchError("Elliptic split row txId does not match requested transaction.")
        if "time_step" in split_map and int(split_map["time_step"]) != int(time_step):
            raise ProvenanceMismatchError("Elliptic split row time_step does not match resolved time step.")
    if focal_node is not None:
        if _value(focal_node, "tx_id") is not None and str(_value(focal_node, "tx_id")) != str(tx_id):
            raise ProvenanceMismatchError("Elliptic focal node tx_id does not match requested transaction.")
        if _value(focal_node, "time_step") is not None and int(_value(focal_node, "time_step")) != int(time_step):
            raise ProvenanceMismatchError("Elliptic focal node time_step does not match resolved time step.")
    if expected_split is not None and split_map.get("split") is not None:
        if str(split_map["split"]) != str(expected_split):
            raise ProvenanceMismatchError("Elliptic transaction does not belong to the expected split.")
