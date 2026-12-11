"""Phase 09 Chapter 4: Official Model Context Protocol (MCP) server exposing AML Tools, Resources & Prompts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure `backend/src` is importable even when spawned directly over stdio without PYTHONPATH
_THIS_SRC_DIR = Path(__file__).resolve().parent
if str(_THIS_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_SRC_DIR))

try:
    from mcp.server.fastmcp import FastMCP  # MCP v1.x
except ImportError:  # MCP v2.x renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore[no-redef]

from agents.aml_tools import (
    detect_aml_patterns as _impl_detect_aml_patterns,
    get_case_subgraph as _impl_get_case_subgraph,
    get_sanitized_case_resource as _impl_get_sanitized_case_resource,
    get_shap_explanation as _impl_get_shap_explanation,
    read_typologies_yaml_text as _impl_read_typologies_yaml_text,
    render_sar_compliance_prompt as _impl_render_sar_compliance_prompt,
    run_sar_investigation as _impl_run_sar_investigation,
)
from core.config import Settings
from core.logging import configure_logging


def create_mcp_server(*, settings: Settings | None = None) -> FastMCP:
    """Create a configured FastMCP / MCPServer instance bound to AML platform tools, resources, and prompts."""
    mcp = FastMCP(
        name="aml-detection-platform",
        instructions=(
            "Model Context Protocol server for dual-ontology AML analytics across PaySim "
            "(account_transfer_network) and Elliptic Bitcoin (transaction_dependency_graph). "
            "Strictly operational: zero evaluation ground-truth labels (isFraud, class) are exposed."
        ),
    )

    def _active_settings() -> Settings | None:
        return settings

    @mcp.tool()
    def get_case_subgraph(dataset_id: str, record_id: str, hops: int = 2) -> dict[str, Any]:
        """Query bounded k-hop Neo4j or causal Parquet subgraph plus NetworkX ego-network stats.

        Ontology separation is strictly enforced:
        - PaySim returns `account_transfer_network` (PaySimAccount nodes + PAYSIM_TRANSFER edges, prior window).
        - Elliptic returns `transaction_dependency_graph` (EllipticTx nodes + UTXO flow edges, step <= t).
        Zero ground-truth labels (`isFraud`, `class`) are ever returned.

        Args:
            dataset_id: Target dataset identifier ("paysim" or "elliptic").
            record_id: PaySim SHA256 record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").
            hops: Bounded neighborhood hop radius (integer 1..3, default 2).
        """
        return _impl_get_case_subgraph(
            dataset_id=dataset_id,
            record_id=record_id,
            hops=hops,
            settings=_active_settings(),
        )

    @mcp.tool()
    def detect_aml_patterns(dataset_id: str, record_id: str) -> dict[str, Any]:
        """Run the deterministic 6-pattern AML graph detector on the bounded case subgraph.

        Evaluates LAYERING, SMURFING_STRUCTURING, CIRCULAR_TRANSACTIONS, FAN_IN, FAN_OUT,
        and RAPID_TRANSFERS respecting configured complexity limits and non-proof disclaimers.

        Args:
            dataset_id: Target dataset identifier ("paysim" or "elliptic").
            record_id: PaySim SHA256 record_id or Elliptic txId string.
        """
        return _impl_detect_aml_patterns(
            dataset_id=dataset_id,
            record_id=record_id,
            settings=_active_settings(),
        )

    @mcp.tool()
    def get_shap_explanation(dataset_id: str, record_id: str) -> dict[str, Any]:
        """Retrieve calibrated ML risk score and TreeSHAP attributions (graph vs tabular share).

        Preserves honest labeling for Elliptic anonymized features `feat_2..feat_166`.

        Args:
            dataset_id: Target dataset identifier ("paysim" or "elliptic").
            record_id: PaySim SHA256 record_id or Elliptic txId string.
        """
        return _impl_get_shap_explanation(
            dataset_id=dataset_id,
            record_id=record_id,
            settings=_active_settings(),
        )

    @mcp.tool()
    def run_sar_investigation(dataset_id: str, record_id: str, mode: str = "auto") -> dict[str, Any]:
        """Execute the verified 4-agent LangGraph SAR workflow (Triage, XAI, Compliance, Supervisor/Verifier).

        Records explicit V1 -> External Verifier Critique -> V2 reflection trace, computes the Binary 0/1
        SAR Quality Rubric score (0..6), and persists operational outputs to SQLite.

        Args:
            dataset_id: Target dataset identifier ("paysim" or "elliptic").
            record_id: PaySim SHA256 record_id or Elliptic txId string.
            mode: Execution provider mode ("auto" to respect .env LLM_PROVIDER, or "deterministic" offline).
        """
        return _impl_run_sar_investigation(
            dataset_id=dataset_id,
            record_id=record_id,
            mode=mode,
            settings=_active_settings(),
        )

    @mcp.resource(
        "aml://typologies",
        name="aml_typologies_config",
        title="AML Typologies & Disposition Rules",
        description="Read-only YAML rules and thresholds from config/typologies.yaml.",
        mime_type="text/yaml",
    )
    def get_typologies_resource() -> str:
        """Return read-only YAML content of `config/typologies.yaml`."""
        return _impl_read_typologies_yaml_text(settings=_active_settings())

    @mcp.resource(
        "aml://case/{dataset_id}/{record_id}",
        name="sanitized_aml_case",
        title="Sanitized Operational AML Case Packet",
        description="Read-only operational risk, SHAP, NetworkX centrality, and pattern summary (zero ground truth).",
        mime_type="application/json",
    )
    def get_case_resource(dataset_id: str, record_id: str) -> str:
        """Return read-only sanitized JSON case summary without evaluation ground truth."""
        payload = _impl_get_sanitized_case_resource(
            dataset_id=dataset_id,
            record_id=record_id,
            settings=_active_settings(),
        )
        return json.dumps(payload, indent=2)

    @mcp.prompt(
        name="sar_compliance_review",
        title="SAR Compliance Analyst Review Template",
        description="Reusable prompt template guiding structured SAR review across PaySim or Elliptic cases.",
    )
    def sar_compliance_review(dataset_id: str, record_id: str) -> str:
        """Generate a reusable analyst SAR compliance review prompt referencing case resources and tools."""
        return _impl_render_sar_compliance_prompt(dataset_id=dataset_id, record_id=record_id)

    return mcp


mcp = create_mcp_server()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AML Detection Platform MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP JSON-RPC 2.0 transport ('stdio' default for local clients, 'streamable-http' for remote HTTP/SSE).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host when using streamable-http transport.")
    parser.add_argument("--port", type=int, default=8001, help="Bind port when using streamable-http transport.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    args = parse_args(argv)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
