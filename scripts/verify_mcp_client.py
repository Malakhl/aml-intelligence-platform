"""Phase 09 Chapter 4: Live MCP stdio client verification harness (JSON-RPC 2.0)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from core.config import Settings
from domain.enums import DatasetId
from storage.repositories import ScoreRepository


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify backend/src/mcp_server.py over stdio JSON-RPC 2.0 using the official MCP client SDK."
    )
    parser.add_argument("--dataset-id", choices=["paysim", "elliptic"], default=None)
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--paysim-filename", default=None)
    return parser.parse_args(argv)


def _pick_target_case(
    *,
    settings: Settings,
    db_path: Path,
    dataset_id: str | None,
    record_id: str | None,
) -> tuple[str, str]:
    del settings
    if dataset_id and record_id:
        return dataset_id, record_id

    repo = ScoreRepository(db_path)
    candidates = [DatasetId(dataset_id)] if dataset_id else [DatasetId.ELLIPTIC, DatasetId.PAYSIM]
    for ds in candidates:
        rows, _ = repo.list_alerts(ds, split="test", page=1, page_size=1)
        if not rows:
            rows, _ = repo.list_alerts(ds, page=1, page_size=1)
        if rows:
            return ds.value, str(rows[0]["record_id"])
    raise RuntimeError(
        f"No scored test records found in {db_path}. Pass --dataset-id and --record-id explicitly."
    )


async def run_verification_async(
    *,
    dataset_id: str,
    record_id: str,
    hops: int = 2,
    settings: Settings | None = None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Connect to `backend/src/mcp_server.py` over stdio, inspect primitives, and run live tool/resource/prompt calls."""
    active_settings = settings or Settings()
    child_env = get_default_environment()

    forward_keys = (
        "PROJECT_ROOT",
        "DATA_RAW_DIR",
        "DATA_PROCESSED_DIR",
        "DATA_ARTIFACTS_DIR",
        "DATA_REPORTS_DIR",
        "SQLITE_DB_PATH",
        "PAYSIM_RAW_FILENAME",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "NEO4J_DATABASE",
        "LLM_PROVIDER",
        "PYTHONPATH",
    )
    for key in forward_keys:
        if key in os.environ and os.environ[key] != "":
            child_env[key] = os.environ[key]

    child_env["PROJECT_ROOT"] = str(active_settings.project_root)
    child_env["PYTHONPATH"] = str(BACKEND_SRC)
    child_env["DATA_RAW_DIR"] = str(active_settings.data_raw_dir)
    child_env["DATA_PROCESSED_DIR"] = str(active_settings.data_processed_dir)
    child_env["DATA_ARTIFACTS_DIR"] = str(active_settings.data_artifacts_dir)
    child_env["SQLITE_DB_PATH"] = str(active_settings.sqlite_db_path)
    if active_settings.paysim_raw_filename:
        child_env["PAYSIM_RAW_FILENAME"] = str(active_settings.paysim_raw_filename)
    if active_settings.neo4j_user:
        child_env["NEO4J_USER"] = str(active_settings.neo4j_user)
    if active_settings.neo4j_password:
        child_env["NEO4J_PASSWORD"] = active_settings.neo4j_password.get_secret_value()
    if env_overrides:
        child_env.update(env_overrides)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(BACKEND_SRC / "mcp_server.py"), "--transport", "stdio"],
        env=child_env,
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            tools_res = await session.list_tools()
            resources_res = await session.list_resources()
            templates_res = await session.list_resource_templates()
            prompts_res = await session.list_prompts()

            def _get(obj: Any, snake: str, camel: str, default: Any = None) -> Any:
                if hasattr(obj, snake):
                    return getattr(obj, snake)
                if hasattr(obj, camel):
                    return getattr(obj, camel)
                return default

            tool_names = [t.name for t in tools_res.tools]
            resource_uris = [str(r.uri) for r in resources_res.resources]
            templates_list = _get(templates_res, "resource_templates", "resourceTemplates", []) or []
            template_uris = [_get(t, "uri_template", "uriTemplate", "") for t in templates_list]
            prompt_names = [p.name for p in prompts_res.prompts]

            typologies_read = await session.read_resource("aml://typologies")
            typologies_text = typologies_read.contents[0].text if typologies_read.contents else ""

            case_uri = f"aml://case/{dataset_id}/{record_id}"
            case_read = await session.read_resource(case_uri)
            case_text = case_read.contents[0].text if case_read.contents else "{}"
            case_json = json.loads(case_text)

            prompt_res = await session.get_prompt(
                "sar_compliance_review",
                arguments={"dataset_id": dataset_id, "record_id": record_id},
            )
            prompt_preview = (
                str(prompt_res.messages[0].content.text)
                if prompt_res.messages and hasattr(prompt_res.messages[0].content, "text")
                else ""
            )

            call_res = await session.call_tool(
                "get_case_subgraph",
                arguments={"dataset_id": dataset_id, "record_id": record_id, "hops": hops},
            )
            raw_tool_text = ""
            if call_res.content and hasattr(call_res.content[0], "text"):
                raw_tool_text = str(call_res.content[0].text)
            tool_payload = json.loads(raw_tool_text) if raw_tool_text else {}

            server_info = _get(init_res, "server_info", "serverInfo")
            return {
                "mcp_protocol_version": str(_get(init_res, "protocol_version", "protocolVersion", "")),
                "server_name": str(getattr(server_info, "name", "") if server_info else ""),
                "target_case": {"dataset_id": dataset_id, "record_id": record_id, "hops": hops},
                "tools": [
                    {
                        "name": t.name,
                        "required": list((_get(t, "input_schema", "inputSchema", {}) or {}).get("required") or []),
                        "properties": sorted(
                            list(((_get(t, "input_schema", "inputSchema", {}) or {}).get("properties") or {}).keys())
                        ),
                    }
                    for t in tools_res.tools
                ],
                "tool_names": tool_names,
                "resources": resource_uris,
                "resource_templates": template_uris,
                "prompts": prompt_names,
                "typologies_yaml_bytes": len(typologies_text.encode("utf-8")),
                "case_resource_summary": {
                    "dataset_id": case_json.get("dataset_id"),
                    "risk_score": case_json.get("risk_score"),
                    "risk_tier": case_json.get("risk_tier"),
                    "ground_truth_policy": case_json.get("ground_truth_policy"),
                },
                "prompt_preview_chars": len(prompt_preview),
                "call_tool_is_error": bool(_get(call_res, "is_error", "isError", False)),
                "call_tool_subgraph_summary": {
                    "graph_ontology": tool_payload.get("graph_ontology"),
                    "graph_source": tool_payload.get("graph_source"),
                    "focal_record_id": tool_payload.get("focal_record_id"),
                    "networkx_metrics": {
                        "node_count": (tool_payload.get("networkx_metrics") or {}).get("node_count"),
                        "edge_count": (tool_payload.get("networkx_metrics") or {}).get("edge_count"),
                        "density": (tool_payload.get("networkx_metrics") or {}).get("density"),
                        "weakly_connected_components": (tool_payload.get("networkx_metrics") or {}).get(
                            "weakly_connected_components"
                        ),
                    },
                },
            }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_settings = Settings()
    updates: dict[str, Any] = {}
    if args.db_path is not None:
        updates["sqlite_db_path"] = args.db_path
    if args.processed_dir is not None:
        updates["data_processed_dir"] = args.processed_dir
    if args.artifacts_dir is not None:
        updates["data_artifacts_dir"] = args.artifacts_dir
    if args.raw_dir is not None:
        updates["data_raw_dir"] = args.raw_dir
    if args.paysim_filename is not None:
        updates["paysim_raw_filename"] = args.paysim_filename
    active_settings = base_settings.model_copy(update=updates) if updates else base_settings

    resolved_db = active_settings.resolve_path(active_settings.sqlite_db_path)
    ds_id, rec_id = _pick_target_case(
        settings=active_settings,
        db_path=resolved_db,
        dataset_id=args.dataset_id,
        record_id=args.record_id,
    )
    report = asyncio.run(
        run_verification_async(
            dataset_id=ds_id,
            record_id=rec_id,
            hops=args.hops,
            settings=active_settings,
        )
    )
    print(json.dumps(report, indent=2))
    if report.get("call_tool_is_error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
